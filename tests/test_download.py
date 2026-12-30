"""Downloads: complete files, gzip-encoded files, truncated files (local HTTP server)."""

import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from asteroid_colmap import __version__
from asteroid_colmap.download import _fetch, make_session

BODY = b"PDS_VERSION_ID = PDS3\r\n" * 400  # a text file that compresses well
GZ = gzip.compress(BODY)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (http.server API)
        if self.path == "/plain":
            data, headers = BODY, {}
        elif self.path == "/gzip":
            data, headers = GZ, {"Content-Encoding": "gzip"}
        elif self.path == "/short":  # announces more bytes than it sends
            self.send_response(200)
            self.send_header("Content-Length", str(len(BODY) + 100))
            self.end_headers()
            self.wfile.write(BODY)
            self.wfile.flush()
            self.close_connection = True
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_fetch_plain_and_gzip(server, tmp_path):
    session = requests.Session()
    for name in ("plain", "gzip"):
        dest = tmp_path / f"{name}.lbl"
        assert _fetch(session, f"{server}/{name}", dest)
        assert dest.read_bytes() == BODY  # gzip is decoded, and not taken for a truncation
        assert not dest.with_name(dest.name + ".part").exists()
        assert not _fetch(session, f"{server}/{name}", dest)  # already there


def test_fetch_truncated(server, tmp_path):
    dest = tmp_path / "short.lbl"
    with pytest.raises((OSError, requests.exceptions.RequestException)):
        _fetch(requests.Session(), f"{server}/short", dest)
    assert not dest.exists()


def test_user_agent_names_this_package():
    ua = make_session().headers["User-Agent"]
    assert ua.startswith(f"asteroid-colmap/{__version__}")
    assert "colmap/colmap" not in ua
