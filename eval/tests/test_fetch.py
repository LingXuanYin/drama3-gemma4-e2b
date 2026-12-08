import hashlib
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from d3eval.fetch import (
    UnsafeArchive,
    curl_download,
    download_resumable,
    hf_list_tree,
    hf_resolve_url,
    make_session,
    pypi_sdist,
    safe_extract,
    strip_proxy_env,
    validate_members,
    verify_entry,
)

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB, so a 1000-byte head is a real partial download


class _Handler(BaseHTTPRequestHandler):
    truncate_at = None  # set by a test to simulate a connection that dies mid-body
    seen_ranges: list = []
    hits: list = []

    def log_message(self, *args):
        pass

    def _send_json(self, payload, headers=()):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.hits.append(self.path)
        if self.path.startswith("/api/"):
            if "page=2" in self.path:
                return self._send_json([{"type": "file", "path": "b.wav", "size": 1, "oid": "0" * 40}])
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            link = f'<{base}/api/datasets/x/y/tree/main?recursive=true&page=2>; rel="next"'
            first = [{"type": "file", "path": "a.wav", "size": 1, "oid": "1" * 40}]
            return self._send_json(first, [("Link", link)])
        if self.path.endswith("/missing"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        range_header = self.headers.get("Range")
        self.seen_ranges.append(range_header)
        start, status = 0, 200
        if range_header and range_header.startswith("bytes="):
            start = int(range_header[len("bytes="):].rstrip("-"))
            status = 206
        body = PAYLOAD[start:]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.truncate_at is not None:
            self.wfile.write(body[: self.truncate_at])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


@pytest.fixture()
def server():
    _Handler.seen_ranges = []
    _Handler.truncate_at = None
    _Handler.hits = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/payload.bin", _Handler
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_download_writes_whole_file_and_leaves_no_part(tmp_path, server):
    url, _ = server
    dst = tmp_path / "payload.bin"
    download_resumable(url, dst)
    assert dst.read_bytes() == PAYLOAD
    assert not (tmp_path / "payload.bin.part").exists()


def test_leftover_part_is_resumed_with_a_range_request(tmp_path, server):
    url, handler = server
    dst = tmp_path / "payload.bin"
    (tmp_path / "payload.bin.part").write_bytes(PAYLOAD[:1000])
    download_resumable(url, dst)
    assert dst.read_bytes() == PAYLOAD
    assert "bytes=1000-" in handler.seen_ranges


def test_truncated_transfer_is_never_renamed_into_place(tmp_path, server):
    url, handler = server
    handler.truncate_at = 5000
    dst = tmp_path / "payload.bin"
    with pytest.raises(IOError):
        download_resumable(url, dst, attempts=1)
    assert not dst.exists()


def test_permanent_404_fails_once_without_retrying(tmp_path, server):
    url, handler = server
    missing = url.replace("payload.bin", "missing")
    with pytest.raises(requests.HTTPError):
        download_resumable(missing, tmp_path / "x.bin", attempts=3)
    assert [h for h in handler.hits if h.endswith("/missing")] == ["/missing"]
    assert not (tmp_path / "x.bin").exists()


def test_tree_listing_follows_link_header_to_the_last_page(server):
    url, _ = server
    endpoint = url.rsplit("/", 1)[0]
    entries = hf_list_tree(endpoint, "dataset", "x/y", make_session())
    assert [e["path"] for e in entries] == ["a.wav", "b.wav"]


def test_safe_extract_refuses_parent_directory_members(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "x")
    dest = tmp_path / "out"
    with pytest.raises(UnsafeArchive):
        safe_extract(evil, dest)
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.parametrize("name", ["/etc/passwd", "C:\\Windows\\x.txt", "zh/../../up.txt"])
def test_validate_members_rejects_escaping_names(name):
    with pytest.raises(UnsafeArchive):
        validate_members([name])


def test_safe_extract_unpacks_a_normal_zip_into_a_fresh_dir(tmp_path):
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("zh/meta.lst", "utt|text\n")
    dest = tmp_path / "out"
    names = safe_extract(archive, dest)
    assert names == ["zh/meta.lst"]
    assert (dest / "zh" / "meta.lst").read_text(encoding="utf-8") == "utt|text\n"
    with pytest.raises(FileExistsError):
        safe_extract(archive, dest)


def test_strip_proxy_env_removes_every_spelling_and_keeps_the_rest():
    env = {"HTTP_PROXY": "a", "https_proxy": "b", "All_Proxy": "c", "NO_PROXY": "d", "PATH": "p"}
    removed = strip_proxy_env(env)
    assert sorted(removed) == ["All_Proxy", "HTTP_PROXY", "https_proxy"]
    assert env == {"NO_PROXY": "d", "PATH": "p"}


def test_sessions_ignore_environment_proxies():
    assert make_session().trust_env is False


def test_verify_entry_checks_lfs_sha256_and_small_file_git_blob_sha1(tmp_path):
    body = b"hello\n"
    small = tmp_path / "small.txt"
    small.write_bytes(body)
    blob = hashlib.sha1(b"blob 6\0" + body).hexdigest()
    assert verify_entry(small, {"type": "file", "size": 6, "oid": blob, "path": "small.txt"})
    assert not verify_entry(small, {"type": "file", "size": 6, "oid": "0" * 40, "path": "small.txt"})

    big = tmp_path / "big.bin"
    big.write_bytes(PAYLOAD)
    lfs = {"type": "file", "size": len(PAYLOAD), "oid": "x",
           "lfs": {"size": len(PAYLOAD), "oid": hashlib.sha256(PAYLOAD).hexdigest()}}
    assert verify_entry(big, lfs)
    assert not verify_entry(tmp_path / "missing.bin", lfs)


def test_hf_resolve_url_uses_datasets_prefix_and_quotes_the_path():
    url = hf_resolve_url("https://hf-mirror.com", "dataset", "zhaochenyang20/seed-tts-eval", "zh/a b.wav")
    assert url == "https://hf-mirror.com/datasets/zhaochenyang20/seed-tts-eval/resolve/main/zh/a%20b.wav"
    model_url = hf_resolve_url("https://hf-mirror.com", "model", "balacoon/utmos", "utmos.jit")
    assert model_url == "https://hf-mirror.com/balacoon/utmos/resolve/main/utmos.jit"


class _FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class _FakeSession:
    def __init__(self, text):
        self.text = text

    def get(self, url, timeout=None):
        return _FakeResponse(self.text)


def test_pypi_sdist_reads_url_and_sha256_from_the_simple_index():
    index = (
        '<a href="../../packages/aa/bb/s3prl-0.4.17.tar.gz#sha256=' + "1" * 64 + '">s3prl-0.4.17.tar.gz</a>'
        '<a href="../../packages/cc/dd/s3prl-0.4.18.tar.gz#sha256=' + "b" * 64 + '">s3prl-0.4.18.tar.gz</a>'
    )
    url, sha = pypi_sdist("https://pypi.example/simple", "s3prl", "0.4.18", _FakeSession(index))
    assert url == "https://pypi.example/packages/cc/dd/s3prl-0.4.18.tar.gz"
    assert sha == "b" * 64


def test_pypi_sdist_fails_loudly_when_version_is_missing():
    with pytest.raises(RuntimeError):
        pypi_sdist("https://pypi.example/simple", "s3prl", "9.9.9", _FakeSession(""))


def test_curl_download_fetches_whole_file_and_leaves_no_part(tmp_path, server):
    url, _ = server
    dst = tmp_path / "payload.bin"
    curl_download(url, dst)
    assert dst.read_bytes() == PAYLOAD
    assert not (tmp_path / "payload.bin.part").exists()


def test_curl_download_resumes_a_leftover_part_with_a_range_request(tmp_path, server):
    url, handler = server
    dst = tmp_path / "payload.bin"
    (tmp_path / "payload.bin.part").write_bytes(PAYLOAD[:1000])
    curl_download(url, dst)
    assert dst.read_bytes() == PAYLOAD
    assert "bytes=1000-" in handler.seen_ranges


def test_curl_download_404_fails_once_without_retrying(tmp_path, server):
    url, handler = server
    missing = url.replace("payload.bin", "missing")
    with pytest.raises(IOError):
        curl_download(missing, tmp_path / "x.bin")
    assert [h for h in handler.hits if h.endswith("/missing")] == ["/missing"]
    assert not (tmp_path / "x.bin").exists()
