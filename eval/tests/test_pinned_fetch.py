"""Mirror files at a pinned commit; a local file is checked against its pin before any network call."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from d3eval.fetch import ensure_pinned_file, fetch_pinned_hf_file, hf_list_tree, hf_resolve_url, make_session
from d3eval.pins import FilePin, PinMismatch

CONTENT = b"pinned weights, a few bytes long\n" * 50
SHA = hashlib.sha256(CONTENT).hexdigest()
PIN_COMMIT = "c" * 40
REPO = "s3prl/converted_ckpts"
FILE = "weights.pt"
PIN = FilePin(sha256=SHA, size=len(CONTENT), commit=PIN_COMMIT)


def _tree(sha, size):
    entry = {"type": "file", "path": FILE, "size": size, "oid": "e" * 40, "lfs": {"oid": sha, "size": size}}
    return json.dumps([entry]).encode("utf-8")


def _tree_path(commit):
    return f"/api/models/{REPO}/tree/{commit}"


def _resolve_path(commit):
    return f"/{REPO}/resolve/{commit}/{FILE}"


@pytest.fixture()
def mirror():
    """A local stand-in for the mirror: routes maps a path (no query) to (status, body); seen logs requests."""
    routes: dict = {}
    seen: list = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            seen.append(self.path)
            status, body = routes.get(self.path.split("?")[0], (404, b"not here"))
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", routes, seen
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_resolve_url_uses_the_revision_and_main_stays_the_default():
    assert hf_resolve_url("https://m.example", "model", REPO, FILE, revision=PIN_COMMIT) == (
        f"https://m.example/{REPO}/resolve/{PIN_COMMIT}/{FILE}")
    assert hf_resolve_url("https://m.example", "model", REPO, FILE) == f"https://m.example/{REPO}/resolve/main/{FILE}"


def test_tree_listing_asks_for_the_pinned_revision(mirror):
    endpoint, routes, seen = mirror
    routes[_tree_path(PIN_COMMIT)] = (200, _tree(SHA, len(CONTENT)))
    entries = hf_list_tree(endpoint, "model", REPO, make_session(), revision=PIN_COMMIT)
    assert entries[0]["path"] == FILE
    assert any(_tree_path(PIN_COMMIT) in path for path in seen)
    assert not any("/main" in path for path in seen)


def test_a_matching_local_file_is_verified_without_any_request(tmp_path, mirror):
    endpoint, _routes, seen = mirror
    dst = tmp_path / FILE
    dst.write_bytes(CONTENT)
    assert ensure_pinned_file(f"{endpoint}{_resolve_path(PIN_COMMIT)}", dst, PIN) == "verified"
    assert seen == []


def test_a_local_file_that_does_not_match_is_left_alone_and_nothing_is_requested(tmp_path, mirror):
    endpoint, routes, seen = mirror
    routes[_tree_path(PIN_COMMIT)] = (200, _tree(SHA, len(CONTENT)))
    dst = tmp_path / FILE
    dst.write_bytes(b"something else")
    with pytest.raises(PinMismatch):
        fetch_pinned_hf_file(endpoint, "model", REPO, FILE, dst, PIN)
    assert dst.read_bytes() == b"something else"
    assert seen == []


def test_a_missing_file_is_fetched_at_the_pinned_commit_and_checked(tmp_path, mirror):
    endpoint, routes, seen = mirror
    routes[_tree_path(PIN_COMMIT)] = (200, _tree(SHA, len(CONTENT)))
    routes[_resolve_path(PIN_COMMIT)] = (200, CONTENT)
    dst = tmp_path / "out" / FILE
    assert fetch_pinned_hf_file(endpoint, "model", REPO, FILE, dst, PIN) == "downloaded"
    assert dst.read_bytes() == CONTENT
    assert any(_resolve_path(PIN_COMMIT) in path for path in seen)
    assert not any("/main" in path for path in seen)


def test_a_mirror_tree_with_another_digest_fails_before_any_download(tmp_path, mirror):
    endpoint, routes, seen = mirror
    routes[_tree_path(PIN_COMMIT)] = (200, _tree("9" * 64, len(CONTENT)))
    routes[_resolve_path(PIN_COMMIT)] = (200, CONTENT)
    dst = tmp_path / FILE
    with pytest.raises(PinMismatch):
        fetch_pinned_hf_file(endpoint, "model", REPO, FILE, dst, PIN)
    assert not dst.exists()
    assert not any(_resolve_path(PIN_COMMIT) in path for path in seen)


def test_downloaded_content_that_does_not_match_the_pin_is_removed(tmp_path, mirror):
    endpoint, routes, _seen = mirror
    routes[_tree_path(PIN_COMMIT)] = (200, _tree(SHA, len(CONTENT)))  # the tree promises the pinned bytes...
    routes[_resolve_path(PIN_COMMIT)] = (200, b"x" * len(CONTENT))  # ...the file is different
    dst = tmp_path / FILE
    with pytest.raises(PinMismatch):
        fetch_pinned_hf_file(endpoint, "model", REPO, FILE, dst, PIN)
    assert not dst.exists()
    assert not dst.with_name(dst.name + ".part").exists()
