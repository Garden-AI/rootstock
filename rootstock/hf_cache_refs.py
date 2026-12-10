"""Keep previously fetched Hugging Face files visible to offline loads.

An offline ``hf_hub_download(repo, file)`` (workers run with
``HF_HUB_OFFLINE=1``) resolves the branch it asks for through the cache's
``refs/<branch>`` file to one commit and returns
``snapshots/<commit>/<file>``, or raises ``LocalEntryNotFoundError``. It
never looks in another snapshot. An *online* download of any file from the
same repo moves ``refs/main`` to the repo's current head and links only that
file into the head's snapshot. Every file fetched under the previous head
stays in ``blobs/`` but drops out of the offline view. Concretely: with
``uma-s-1p1`` cached, fetching ``uma-s-1p2p1`` from ``facebook/UMA`` after
upstream committed it leaves ``uma-s-1p1`` unloadable by every worker.

The download wrapper therefore brackets ``setup()``: :func:`begin` records
every ref of every HF hub cache under the cache roots, and :func:`finish`
finds refs that moved (``old`` -> ``new``) and, for each file the ``old``
snapshot had and the ``new`` one lacks, runs an online
``hf_hub_download(..., revision=new)``. That is the hub's own answer to
"what is this file at the new head": when the blob is unchanged it is a HEAD
request plus a symlink (no transfer); when the file changed upstream it is
the new content, exactly what an online load would get. A file deleted
upstream at ``new`` keeps its old blob linked into the ``new`` snapshot, so
the offline view stays what it was before the fetch (an online lookup of a
deleted file 404s before it consults the cache, so the link cannot mask
anything there). The file is never assumed unchanged without asking the
hub: once a snapshot links a file, online downloads return that link without
checking the etag, so a guessed link would hide upstream updates.

Hub caches are found by layout, not by asking the libraries: fairchem, for
one, passes its own ``cache_dir`` (``~/.cache/fairchem`` under the redirected
HOME) rather than using ``HF_HUB_CACHE``. Any directory holding
``models--*``/``datasets--*``/``spaces--*`` repo folders within a few levels
of a root counts.

Like ``prewarm.py`` and ``weights_capture.py`` this module is staged next to
the wrapper by ``spawn_in_env`` and runs inside the *target env's* Python:
stdlib-only at import, with ``huggingface_hub`` imported from the env only
when a ref actually moved. Requested via ``spec["hf_cache_refs"] = {"roots"[,
"result_path"]}``; without that key both entry points are no-ops. Best-effort
by design: a failed repair is reported in the result file and on stderr,
and never fails the download that triggered it.
"""

from __future__ import annotations

import json
import os
import sys

_REPO_PREFIXES = {"models--": "model", "datasets--": "dataset", "spaces--": "space"}

# Hub caches sit near the top of the trees we scan (cache/huggingface/hub,
# home/.cache/fairchem); bounding the walk keeps it to directory listings of
# the first few levels, even when the tree beneath holds other libraries'
# large caches.
_MAX_DEPTH = 4

_before: dict[tuple[str, str], str] | None = None


def _repo_kind(name: str) -> tuple[str, str] | None:
    """``models--facebook--UMA`` -> ``("model", "facebook/UMA")``."""
    for prefix, repo_type in _REPO_PREFIXES.items():
        if name.startswith(prefix) and len(name) > len(prefix):
            return repo_type, name[len(prefix) :].replace("--", "/")
    return None


def find_repo_dirs(roots: list[str], max_depth: int = _MAX_DEPTH) -> list[str]:
    """Repo folders (``<hub cache>/models--org--name``) under ``roots``.

    A repo folder is recognized by name plus a ``snapshots`` subdirectory and
    is not descended into; neither are symlinked directories (a cache tree
    that links elsewhere must not drag the walk off the cache filesystem).
    """
    found: list[str] = []
    seen: set[str] = set()

    def walk(path: str, depth: int) -> None:
        try:
            entries = list(os.scandir(path))
        except OSError:
            return
        for entry in entries:
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if _repo_kind(entry.name) is not None:
                if os.path.isdir(os.path.join(entry.path, "snapshots")):
                    real = os.path.realpath(entry.path)
                    if real not in seen:
                        seen.add(real)
                        found.append(entry.path)
                continue
            if depth < max_depth:
                walk(entry.path, depth + 1)

    for root in roots:
        walk(root, 1)
    return sorted(found)


def read_refs(roots: list[str]) -> dict[tuple[str, str], str]:
    """``{(repo_dir, ref_name): commit}`` for every ref under ``roots``.

    ``ref_name`` is the path below ``refs/`` (``main``, ``pr/1``); in-flight
    ``*.tmp`` files from an atomic ref write are ignored.
    """
    refs: dict[tuple[str, str], str] = {}
    for repo_dir in find_repo_dirs(roots):
        refs_dir = os.path.join(repo_dir, "refs")
        for dirpath, _dirnames, filenames in os.walk(refs_dir):
            for filename in filenames:
                if filename.endswith(".tmp"):
                    continue
                path = os.path.join(dirpath, filename)
                try:
                    with open(path) as f:
                        commit = f.read().strip()
                except OSError:
                    continue
                if commit:
                    ref = os.path.relpath(path, refs_dir).replace(os.sep, "/")
                    refs[(repo_dir, ref)] = commit
    return refs


def _snapshot_files(snapshot_dir: str) -> list[str]:
    """Posix-style relative paths of the files a snapshot links."""
    files = []
    for dirpath, _dirnames, filenames in os.walk(snapshot_dir):
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            files.append(os.path.relpath(path, snapshot_dir).replace(os.sep, "/"))
    return sorted(files)


def _hub_errors():
    """(LocalEntryNotFoundError, EntryNotFoundError) across hub versions.

    Older releases make LocalEntryNotFoundError ("not cached and can't
    reach the hub") a subclass of EntryNotFoundError, so callers must test
    for the local one first: it means "couldn't ask", not "deleted".
    """
    try:
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    except ImportError:  # huggingface_hub < 0.24
        from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
    return LocalEntryNotFoundError, EntryNotFoundError


def _keep_old_link(old_pointer: str, new_pointer: str) -> None:
    """Link ``new_pointer`` to the blob ``old_pointer`` links, relatively,
    the way huggingface_hub lays out snapshots."""
    if not os.path.islink(old_pointer):
        raise OSError("cached file is not a blob symlink; cannot relink it")
    blob = os.path.realpath(old_pointer)
    os.makedirs(os.path.dirname(new_pointer), exist_ok=True)
    os.symlink(os.path.relpath(blob, os.path.dirname(new_pointer)), new_pointer)


def repair_moved_refs(
    before: dict[tuple[str, str], str],
    after: dict[tuple[str, str], str],
    download=None,
) -> list[dict]:
    """Backfill each moved ref's new snapshot with the files its old one had.

    ``download`` defaults to ``huggingface_hub.hf_hub_download`` (imported
    only when a ref moved); tests inject their own. Returns one record per
    moved ref: ``relinked`` (same blob, now in the new snapshot),
    ``refetched`` (the file changed upstream; the new content was
    downloaded), ``kept`` (deleted upstream; old blob linked so offline loads
    still see it) and ``failed`` (``{"path", "error"}``: still invisible
    offline).
    """
    moved = [
        (repo_dir, ref, old, after[(repo_dir, ref)])
        for (repo_dir, ref), old in sorted(before.items())
        if (repo_dir, ref) in after and after[(repo_dir, ref)] != old
    ]
    records: list[dict] = []
    pending: list[tuple[dict, str, str, str]] = []  # (record, rel, old_pointer, new_pointer)
    for repo_dir, ref, old, new in moved:
        kind = _repo_kind(os.path.basename(repo_dir))
        assert kind is not None  # find_repo_dirs only yields repo folders
        repo_type, repo_id = kind
        old_snap = os.path.join(repo_dir, "snapshots", old)
        new_snap = os.path.join(repo_dir, "snapshots", new)
        record: dict = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "cache_dir": os.path.dirname(repo_dir),
            "ref": ref,
            "old": old,
            "new": new,
            "relinked": [],
            "refetched": [],
            "kept": [],
            "failed": [],
        }
        records.append(record)
        for rel in _snapshot_files(old_snap):
            new_pointer = os.path.join(new_snap, *rel.split("/"))
            if not os.path.lexists(new_pointer):
                pending.append((record, rel, os.path.join(old_snap, *rel.split("/")), new_pointer))
    if not pending:
        return records

    try:
        local_not_found, remote_not_found = _hub_errors()
        if download is None:
            from huggingface_hub import hf_hub_download as download
    except ImportError as e:
        for record, rel, _, _ in pending:
            record["failed"].append({"path": rel, "error": f"huggingface_hub not importable: {e}"})
        return records

    for record, rel, old_pointer, new_pointer in pending:
        try:
            download(
                repo_id=record["repo_id"],
                filename=rel,
                repo_type=record["repo_type"],
                revision=record["new"],
                cache_dir=record["cache_dir"],
            )
        except local_not_found as e:
            # Checked before remote_not_found, its base class in old releases.
            record["failed"].append({"path": rel, "error": _describe(e)})
            continue
        except remote_not_found:
            try:
                _keep_old_link(old_pointer, new_pointer)
            except OSError as e:
                record["failed"].append({"path": rel, "error": _describe(e)})
            else:
                record["kept"].append(rel)
            continue
        except Exception as e:
            record["failed"].append({"path": rel, "error": _describe(e)})
            continue
        if os.path.realpath(new_pointer) == os.path.realpath(old_pointer):
            record["relinked"].append(rel)
        else:
            record["refetched"].append(rel)
    return records


def _describe(e: BaseException) -> str:
    text = str(e).strip().splitlines()
    return f"{type(e).__name__}: {text[0] if text else ''}"[:300]


def begin(spec: dict) -> None:
    """Record the refs of every hub cache under the spec's roots."""
    global _before
    config = spec.get("hf_cache_refs")
    if not config:
        return
    try:
        _before = read_refs(list(config["roots"]))
    except Exception as e:
        _before = None
        _log(f"could not read refs before setup(): {_describe(e)}")


def finish(spec: dict) -> None:
    """Repair refs that moved since :func:`begin` and write the result file.

    Runs after a successful ``setup()``. Never raises.
    """
    config = spec.get("hf_cache_refs")
    if not config or _before is None:
        return
    try:
        records = repair_moved_refs(_before, read_refs(list(config["roots"])))
        for record in records:
            fixed = len(record["relinked"]) + len(record["refetched"]) + len(record["kept"])
            if fixed or record["failed"]:
                _log(
                    f"{record['repo_id']} {record['ref']} moved "
                    f"{record['old'][:10]} -> {record['new'][:10]}: "
                    f"{fixed} earlier files re-linked, {len(record['failed'])} failed"
                )
        if config.get("result_path"):
            with open(config["result_path"], "w") as f:
                json.dump({"moved": records}, f)
    except Exception as e:
        _log(f"repair failed: {_describe(e)}")


def _log(message: str) -> None:
    try:
        print(f"[hf-cache-refs] {message}", file=sys.stderr, flush=True)
    except Exception:
        pass
