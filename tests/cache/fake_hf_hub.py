"""A minimal local stand-in for the Hugging Face Hub file-resolve endpoint.

Enough of the protocol for ``huggingface_hub.hf_hub_download`` to run
online against it (set ``HF_ENDPOINT``): ``HEAD``/``GET
/<repo_id>/resolve/<revision>/<path>`` answer with the ``X-Repo-Commit`` and
``ETag`` headers the client caches by, and a missing file answers 404 with
``X-Error-Code: EntryNotFound``. A repo is a list of commits, each a full
``{path: bytes}`` tree; ``main`` is the newest. ``push()`` adds a commit, the
way an upstream release moves a repo's head.
"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


class FakeHub:
    def __init__(self) -> None:
        self.repos: dict[str, list[tuple[str, dict[str, bytes]]]] = {}
        self.requests: list[tuple[str, str]] = []  # (method, path)
        self._server: ThreadingHTTPServer | None = None

    def push(self, repo_id: str, files: dict[str, bytes]) -> str:
        """Add a commit whose tree is ``files``; returns its 40-hex hash."""
        commits = self.repos.setdefault(repo_id, [])
        commit = hashlib.sha1(f"{repo_id}:{len(commits)}".encode()).hexdigest()
        commits.append((commit, dict(files)))
        return commit

    @property
    def endpoint(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def _resolve(self, repo_id: str, revision: str) -> tuple[str, dict[str, bytes]] | None:
        commits = self.repos.get(repo_id)
        if not commits:
            return None
        if revision == "main":
            return commits[-1]
        for commit, tree in commits:
            if commit == revision:
                return commit, tree
        return None

    def start(self) -> FakeHub:
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _answer(self, with_body: bool) -> None:
                hub.requests.append((self.command, self.path))
                path = unquote(self.path.split("?", 1)[0])
                # /<org>/<name>/resolve/<revision>/<file path...>
                parts = path.lstrip("/").split("/")
                if len(parts) < 5 or parts[2] != "resolve":
                    self.send_response(404)
                    self.send_header("X-Error-Code", "RepoNotFound")
                    self.end_headers()
                    return
                repo_id, revision, filename = "/".join(parts[:2]), parts[3], "/".join(parts[4:])
                resolved = hub._resolve(repo_id, revision)
                if resolved is None:
                    self.send_response(404)
                    self.send_header("X-Error-Code", "RevisionNotFound")
                    self.end_headers()
                    return
                commit, tree = resolved
                if filename not in tree:
                    self.send_response(404)
                    self.send_header("X-Error-Code", "EntryNotFound")
                    self.send_header("X-Repo-Commit", commit)
                    self.end_headers()
                    return
                body = tree[filename]
                self.send_response(200)
                self.send_header("X-Repo-Commit", commit)
                self.send_header("ETag", f'"{hashlib.sha256(body).hexdigest()}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if with_body:
                    self.wfile.write(body)

            def do_HEAD(self) -> None:
                self._answer(with_body=False)

            def do_GET(self) -> None:
                self._answer(with_body=True)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
