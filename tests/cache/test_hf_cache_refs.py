"""Earlier Hugging Face fetches stay visible to offline workers.

Offline ``hf_hub_download`` resolves ``refs/main`` to one commit and looks
only in that commit's snapshot. An online fetch of a *new* file from the
same repo moves ``refs/main`` to the repo's current head, whose snapshot
links only the new file, so every checkpoint fetched under the previous
head becomes unloadable offline (seen on Frontier: fetching uma-s-1p2p1
from facebook/UMA broke uma-s-1p1 and uma-m-1p1). The download wrapper
repairs this (rootstock/hf_cache_refs.py).

The end-to-end tests run the real ``fetch_checkpoint`` -> DOWNLOAD_WRAPPER
-> env ``setup()`` -> real ``huggingface_hub`` path against a local fake
hub, with a setup() that reaches the hub the way fairchem does: indirectly,
through its own ``cache_dir`` under the redirected HOME. "Offline load" is
the same setup() run with ``HF_HUB_OFFLINE=1``, which is how workers and
verify load weights.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
from fake_hf_hub import FakeHub
from huggingface_hub.errors import LocalEntryNotFoundError

from rootstock import hf_cache_refs, operations
from rootstock.operations import fetch_checkpoint, report_hf_refs_result
from rootstock.spawn import DOWNLOAD_WRAPPER, spawn_in_env

OLD = b"uma-s-1p1 weights " * 1000
NEW = b"uma-s-1p2p1 weights " * 1000

_UMA_ENV_SOURCE = """\
CHECKPOINTS = {
    "uma-s-1p1": "checkpoints/uma-s-1p1.pt",
    "uma-s-1p2p1": "checkpoints/uma-s-1p2p1.pt",
}


def setup(checkpoint, device="cpu", **kwargs):
    # Like fairchem's pretrained_checkpoint_path_from_name: the library
    # calls hf_hub_download itself, with its own cache_dir under ~.
    import hashlib, os
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="facebook/UMA",
        filename=CHECKPOINTS[checkpoint],
        cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "fairchem"),
    )
    with open(path, "rb") as f:
        print("LOADED", hashlib.sha256(f.read()).hexdigest(), flush=True)
    return object()
"""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def hub(monkeypatch):
    hub = FakeHub().start()
    monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("HF_HUB_ETAG_TIMEOUT", "5")
    for var in ("HF_TOKEN", "HF_USER_ACCESS_TOKEN", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(var, raising=False)
    yield hub
    hub.stop()


@pytest.fixture
def uma_root(tmp_path: Path, monkeypatch) -> Path:
    """An install root with a built 'uma' env whose Python is this test
    venv's (so huggingface_hub imports), plus a manifest."""
    root = tmp_path / "root"
    env_dir = root / "envs" / "uma"
    (env_dir / "bin").mkdir(parents=True)
    python = env_dir / "bin" / "python"
    # A symlink to sys.executable would drop the venv (and huggingface_hub)
    # once resolved; exec'ing it keeps the venv.
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    (env_dir / "env_source.py").write_text(_UMA_ENV_SOURCE)

    from rootstock.config import UserConfig
    from rootstock.manifest import create_manifest, save_manifest

    save_manifest(create_manifest(root, ["test"], UserConfig(name="t", email="t@t.t")), root)
    monkeypatch.setattr(operations, "update_and_push_manifest", lambda *a, **kw: True)
    monkeypatch.setenv("ROOTSTOCK_USER_CACHE_DIR", str(tmp_path / "user-cache"))
    return root


def _load_offline(root: Path, checkpoint: str) -> subprocess.CompletedProcess:
    payload = {"checkpoint": checkpoint, "device": "cpu", "setup_kwargs": {}}
    with spawn_in_env(root, "uma", DOWNLOAD_WRAPPER, payload, offline=True) as spec:
        return subprocess.run(spec.cmd, env=spec.env, cwd=spec.cwd, capture_output=True, text=True)


def _loaded(proc: subprocess.CompletedProcess) -> str | None:
    for line in proc.stdout.splitlines():
        if line.startswith("LOADED "):
            return line.split()[1]
    return None


def _fetch(root: Path, checkpoint: str) -> list[str]:
    said: list[str] = []
    fetch_checkpoint(root, checkpoint, progress=said.append)
    return said


# ---- end to end: fetch_checkpoint against a fake hub -------------------------


def test_fetching_new_checkpoint_keeps_earlier_one_loadable_offline(hub, uma_root):
    """The Frontier 2026-12-10 sequence. Fails without the repair:
    the offline uma-s-1p1 load raises LocalEntryNotFoundError."""
    hub.push("facebook/UMA", {"checkpoints/uma-s-1p1.pt": OLD})
    _fetch(uma_root, "uma-s-1p1")
    assert _loaded(_load_offline(uma_root, "uma-s-1p1")) == _sha(OLD)

    # Upstream releases uma-s-1p2p1; the old file is unchanged at the new head.
    hub.push(
        "facebook/UMA",
        {"checkpoints/uma-s-1p1.pt": OLD, "checkpoints/uma-s-1p2p1.pt": NEW},
    )
    n_before = len(hub.requests)
    said = _fetch(uma_root, "uma-s-1p2p1")

    new_ckpt = _load_offline(uma_root, "uma-s-1p2p1")
    assert _loaded(new_ckpt) == _sha(NEW), new_ckpt.stderr
    old_ckpt = _load_offline(uma_root, "uma-s-1p1")
    assert "LocalEntryNotFoundError" not in old_ckpt.stderr
    assert _loaded(old_ckpt) == _sha(OLD), old_ckpt.stderr

    # Keeping uma-s-1p1 visible cost a HEAD, not a re-download of its weights.
    old_gets = [
        path
        for method, path in hub.requests[n_before:]
        if method == "GET" and path.endswith("uma-s-1p1.pt")
    ]
    assert old_gets == []
    assert any("kept 1 earlier files visible offline" in line for line in said), said


def test_file_changed_upstream_is_redownloaded_not_relinked(hub, uma_root):
    """If the new head has different bytes under the old file's name, the
    repair must not claim the old blob is current: once a snapshot links a
    file, online downloads stop checking its etag. Offline then serves what
    an online load would get."""
    changed = b"uma-s-1p1 weights, re-uploaded " * 1000
    hub.push("facebook/UMA", {"checkpoints/uma-s-1p1.pt": OLD})
    _fetch(uma_root, "uma-s-1p1")
    hub.push(
        "facebook/UMA",
        {"checkpoints/uma-s-1p1.pt": changed, "checkpoints/uma-s-1p2p1.pt": NEW},
    )
    said = _fetch(uma_root, "uma-s-1p2p1")

    assert _loaded(_load_offline(uma_root, "uma-s-1p1")) == _sha(changed)
    assert any("1 changed upstream and were re-downloaded" in line for line in said), said


def test_file_deleted_upstream_keeps_its_old_blob_offline(hub, uma_root):
    """A file the new head no longer has stays loadable offline, as it was
    before the fetch."""
    hub.push("facebook/UMA", {"checkpoints/uma-s-1p1.pt": OLD})
    _fetch(uma_root, "uma-s-1p1")
    hub.push("facebook/UMA", {"checkpoints/uma-s-1p2p1.pt": NEW})
    _fetch(uma_root, "uma-s-1p2p1")

    assert _loaded(_load_offline(uma_root, "uma-s-1p1")) == _sha(OLD)


def test_fetch_with_unmoved_ref_makes_no_extra_requests(hub, uma_root):
    hub.push(
        "facebook/UMA",
        {"checkpoints/uma-s-1p1.pt": OLD, "checkpoints/uma-s-1p2p1.pt": NEW},
    )
    _fetch(uma_root, "uma-s-1p1")
    n_before = len(hub.requests)
    said = _fetch(uma_root, "uma-s-1p2p1")

    touched = {path.rsplit("/", 1)[-1] for _, path in hub.requests[n_before:]}
    assert touched == {"uma-s-1p2p1.pt"}
    assert not any("moved" in line for line in said)


# ---- repair_moved_refs on a hand-built cache ---------------------------------


def _hub_cache(tmp_path: Path) -> tuple[Path, Path]:
    """A fairchem-style hub cache where refs/main moved from commit a to b
    and b's snapshot lacks old.pt. Returns (roots base, repo dir)."""
    base = tmp_path / "shared"
    repo = base / "home" / ".cache" / "fairchem" / "models--facebook--UMA"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "e1").write_bytes(OLD)
    (repo / "blobs" / "e2").write_bytes(NEW)
    for commit, name, blob in (("a" * 40, "old.pt", "e1"), ("b" * 40, "new.pt", "e2")):
        snap = repo / "snapshots" / commit / "checkpoints"
        snap.mkdir(parents=True)
        (snap / name).symlink_to(Path("..", "..", "..", "blobs", blob))
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("b" * 40)
    return base, repo


def _roots(base: Path) -> list[str]:
    return [str(base / "cache"), str(base / "home")]


def test_read_refs_finds_hub_caches_under_both_roots(tmp_path):
    base, repo = _hub_cache(tmp_path)
    hf = base / "cache" / "huggingface" / "hub" / "models--org--thing"
    (hf / "snapshots").mkdir(parents=True)
    (hf / "refs").mkdir()
    (hf / "refs" / "main").write_text("c" * 40)
    (hf / "refs" / "main.1234abcd.tmp").write_text("d" * 40)  # in-flight write
    too_deep = base / "cache" / "a" / "b" / "c" / "d" / "models--x--y"
    (too_deep / "snapshots").mkdir(parents=True)

    refs = hf_cache_refs.read_refs(_roots(base))
    assert refs == {(str(repo), "main"): "b" * 40, (str(hf), "main"): "c" * 40}


def test_unmoved_refs_never_call_the_hub(tmp_path):
    base, _ = _hub_cache(tmp_path)
    refs = hf_cache_refs.read_refs(_roots(base))

    def download(**kw):
        raise AssertionError("no ref moved; nothing to ask the hub")

    assert hf_cache_refs.repair_moved_refs(refs, refs, download=download) == []


def test_relinks_with_the_new_commit_and_the_library_cache_dir(tmp_path):
    base, repo = _hub_cache(tmp_path)
    after = hf_cache_refs.read_refs(_roots(base))
    before = {key: "a" * 40 for key in after}
    calls = []

    def download(**kw):
        calls.append(kw)
        target = repo / "snapshots" / ("b" * 40) / "checkpoints" / "old.pt"
        target.symlink_to(Path("..", "..", "..", "blobs", "e1"))
        return str(target)

    [record] = hf_cache_refs.repair_moved_refs(before, after, download=download)
    assert calls == [
        {
            "repo_id": "facebook/UMA",
            "filename": "checkpoints/old.pt",
            "repo_type": "model",
            "revision": "b" * 40,  # pinned: a ref that moves again mid-repair can't cascade
            "cache_dir": str(repo.parent),
        }
    ]
    assert record["relinked"] == ["checkpoints/old.pt"]
    assert record["failed"] == []


def test_unreachable_hub_is_a_failure_not_a_deletion(tmp_path):
    """LocalEntryNotFoundError ("can't reach the hub") subclasses
    EntryNotFoundError in older huggingface_hub releases; it must not be
    read as "deleted upstream" and paper over the gap with the old blob."""
    base, repo = _hub_cache(tmp_path)
    after = hf_cache_refs.read_refs(_roots(base))
    before = {key: "a" * 40 for key in after}

    def download(**kw):
        raise LocalEntryNotFoundError("Connection error, and cannot find the file in the cache")

    [record] = hf_cache_refs.repair_moved_refs(before, after, download=download)
    assert record["kept"] == []
    assert [f["path"] for f in record["failed"]] == ["checkpoints/old.pt"]
    assert "LocalEntryNotFoundError" in record["failed"][0]["error"]
    assert not (repo / "snapshots" / ("b" * 40) / "checkpoints" / "old.pt").exists()


def test_finish_never_raises(tmp_path, monkeypatch):
    base, _ = _hub_cache(tmp_path)
    spec = {
        "hf_cache_refs": {
            "roots": _roots(base),
            "result_path": str(tmp_path / "no" / "such" / "dir" / "out.json"),
        }
    }
    monkeypatch.setattr(hf_cache_refs, "_before", {})
    monkeypatch.setattr(
        hf_cache_refs, "repair_moved_refs", lambda *a, **kw: 1 / 0
    )  # any internal error
    hf_cache_refs.finish(spec)  # does not raise


def test_spec_without_key_is_a_no_op(monkeypatch):
    monkeypatch.setattr(hf_cache_refs, "_before", None)
    hf_cache_refs.begin({})
    assert hf_cache_refs._before is None
    hf_cache_refs.finish({})


# ---- reporting ------------------------------------------------------------------


def test_report_names_files_still_invisible_offline():
    said: list[str] = []
    report_hf_refs_result(
        [
            {
                "repo_id": "facebook/UMA",
                "ref": "main",
                "old": "a" * 40,
                "new": "b" * 40,
                "relinked": ["checkpoints/uma-m-1p1.pt"],
                "refetched": [],
                "kept": [],
                "failed": [{"path": "checkpoints/uma-s-1p1.pt", "error": "HTTPError: 503"}],
            },
            {"garbage": True},
        ],
        label="uma/uma-s-1p2p1",
        progress=said.append,
    )
    assert len(said) == 2
    assert "kept 1 earlier files visible offline" in said[0]
    assert "WARNING: checkpoints/uma-s-1p1.pt is no longer visible offline" in said[1]
    assert "rootstock add <id> --force" in said[1]
