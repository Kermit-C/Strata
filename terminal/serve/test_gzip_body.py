"""Request-body Content-Encoding: gzip decoding (responses stay uncompressed).

    python -m unittest serve.test_gzip_body -v
"""
import gzip
import json
import socket
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
import serve.server as server

ROOT = Path(__file__).resolve().parent.parent
CRLF = b"\r\n"


def chunked(data: bytes, size: int = 11) -> bytes:
    out = b""
    for i in range(0, len(data), size):
        piece = data[i:i + size]
        out += b"%x" % len(piece) + CRLF + piece + CRLF
    return out + b"0" + CRLF + CRLF


class GzipRequestBody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello there", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def send(self, path: str, extra: bytes, body: bytes):
        """-> (status, lowercased headers dict, parsed JSON or raw bytes)."""
        head = (f"POST {path} HTTP/1.1".encode() + CRLF
                + b"Host: 127.0.0.1" + CRLF
                + b"Content-Type: application/json" + CRLF
                + extra
                + b"Connection: close" + CRLF + CRLF)
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as s:
            s.sendall(head + body)
            s.shutdown(socket.SHUT_WR)
            data = b""
            while True:
                piece = s.recv(65536)
                if not piece:
                    break
                data += piece
        raw_head, payload = data.split(CRLF + CRLF, 1)
        lines = raw_head.decode("latin-1").split("\r\n")
        status = int(lines[0].split(" ", 2)[1])
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        parsed = json.loads(payload) if payload.strip().startswith(b"{") else payload
        return status, headers, parsed

    def test_gzip_chat_request_is_decoded_and_response_stays_uncompressed(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        gz = gzip.compress(req)
        status, headers, body = self.send(
            "/v1/chat/completions",
            b"Content-Encoding: gzip" + CRLF
            + b"Accept-Encoding: gzip, deflate, br" + CRLF
            + b"Content-Length: %d" % len(gz) + CRLF,
            gz,
        )
        self.assertEqual(status, 200, body)
        self.assertNotIn("content-encoding", headers)
        self.assertIn("choices", body)

    def test_x_gzip_uppercase_and_identity_work(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        for header_val, payload in (
            ("x-gzip", gzip.compress(req)),
            ("GZIP", gzip.compress(req)),
            ("identity", req),
            ("identity, gzip", gzip.compress(req)),
        ):
            with self.subTest(content_encoding=header_val):
                status, headers, body = self.send(
                    "/v1/chat/completions",
                    f"Content-Encoding: {header_val}\r\nContent-Length: {len(payload)}\r\n".encode(),
                    payload,
                )
                self.assertEqual(status, 200, body)
                self.assertNotIn("content-encoding", headers)
                self.assertIn("choices", body)

    def test_plain_request_without_content_encoding_is_unchanged(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, headers, body = self.send(
            "/v1/chat/completions",
            b"Content-Length: %d" % len(req) + CRLF,
            req,
        )
        self.assertEqual(status, 200, body)
        self.assertNotIn("content-encoding", headers)
        self.assertIn("choices", body)

    def test_chunked_plus_gzip_works_on_chat_messages_and_settings(self):
        chat_req = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}).encode()
        status, headers, body = self.send(
            "/v1/chat/completions",
            b"Transfer-Encoding: chunked" + CRLF + b"Content-Encoding: gzip" + CRLF,
            chunked(gzip.compress(chat_req)),
        )
        self.assertEqual(status, 200, body)
        self.assertNotIn("content-encoding", headers)

        msg_req = json.dumps({"model": "test", "max_tokens": 20,
                              "messages": [{"role": "user", "content": "hi"}]}).encode()
        status, headers, body = self.send(
            "/v1/messages",
            b"Transfer-Encoding: chunked" + CRLF + b"Content-Encoding: gzip" + CRLF,
            chunked(gzip.compress(msg_req)),
        )
        self.assertEqual(status, 200, body)
        self.assertNotIn("content-encoding", headers)
        self.assertEqual(body.get("type"), "message")

        previous = dict(self.svc.shared)
        self.addCleanup(self.svc.set_shared, previous)
        settings_req = json.dumps({"defaults": {"temperature": 0.4}}).encode()
        status, _, body = self.send(
            "/settings",
            b"Transfer-Encoding: chunked" + CRLF + b"Content-Encoding: gzip" + CRLF,
            chunked(gzip.compress(settings_req)),
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(self.svc.shared, {"temperature": 0.4})

    def test_multi_member_gzip_is_decoded(self):
        req = json.dumps({"messages": [{"role": "user", "content": "hello world"}], "max_tokens": 20}).encode()
        mid = len(req) // 2
        multi = gzip.compress(req[:mid]) + gzip.compress(req[mid:])
        status, _, body = self.send(
            "/v1/chat/completions",
            b"Content-Encoding: gzip" + CRLF + b"Content-Length: %d" % len(multi) + CRLF,
            multi,
        )
        self.assertEqual(status, 200, body)
        self.assertIn("choices", body)

    def test_malformed_or_truncated_gzip_is_400(self):
        valid = gzip.compress(b'{"messages":[{"role":"user","content":"hi"}]}')
        for label, bad in (
            ("not-gzip", b'{"messages":[{"role":"user","content":"hi"}]}'),
            ("truncated", valid[:-4]),
            ("trailing-garbage", valid + b"garbage"),
        ):
            with self.subTest(case=label):
                status, _, body = self.send(
                    "/v1/chat/completions",
                    b"Content-Encoding: gzip" + CRLF + b"Content-Length: %d" % len(bad) + CRLF,
                    bad,
                )
                self.assertEqual(status, 400, body)
                self.assertIn("gzip", body["error"]["message"].lower())

        # Anthropic error envelope on /v1/messages
        status, _, body = self.send(
            "/v1/messages",
            b"Content-Encoding: gzip" + CRLF + b"Content-Length: %d" % len(valid[:-4]) + CRLF,
            valid[:-4],
        )
        self.assertEqual(status, 400, body)
        self.assertEqual(body.get("type"), "error")
        self.assertEqual(body["error"]["type"], "invalid_request_error")

    def test_gzip_bomb_past_limit_is_413_and_exact_limit_passes(self):
        old = server.CHUNKED_BODY_MAX
        server.CHUNKED_BODY_MAX = 1000
        try:
            # Small compressed payload (< 200 bytes) expanding far past 1000 bytes
            bomb = gzip.compress(b'{"messages":[{"role":"user","content":"' + b"a" * 20000 + b'"}]}')
            self.assertLess(len(bomb), 1000)
            status, _, body = self.send(
                "/v1/chat/completions",
                b"Content-Encoding: gzip" + CRLF + b"Content-Length: %d" % len(bomb) + CRLF,
                bomb,
            )
            self.assertEqual(status, 413, body)

            # Exact 1000-byte decompressed payload succeeds
            prefix = b'{"messages":[{"role":"user","content":"'
            suffix = b'"}],"max_tokens":5}'
            exact_json = prefix + b"a" * (1000 - len(prefix) - len(suffix)) + suffix
            self.assertEqual(len(exact_json), 1000)
            gz_exact = gzip.compress(exact_json)
            status, _, body = self.send(
                "/v1/chat/completions",
                b"Content-Encoding: gzip" + CRLF + b"Content-Length: %d" % len(gz_exact) + CRLF,
                gz_exact,
            )
            self.assertEqual(status, 200, body)
        finally:
            server.CHUNKED_BODY_MAX = old

    def test_unsupported_content_encoding_is_415_with_accept_encoding(self):
        raw = b'{"messages":[{"role":"user","content":"hi"}]}'
        for enc in ("br", "deflate", "zstd", "gzip, br", "gzip, gzip"):
            with self.subTest(encoding=enc):
                status, headers, body = self.send(
                    "/v1/chat/completions",
                    f"Content-Encoding: {enc}\r\nContent-Length: {len(raw)}\r\n".encode(),
                    raw,
                )
                self.assertEqual(status, 415, body)
                self.assertEqual(headers.get("accept-encoding"), "gzip")
                self.assertIn("Content-Encoding", body["error"]["message"])


if __name__ == "__main__":
    unittest.main()
