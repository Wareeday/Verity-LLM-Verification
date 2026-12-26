import collections
import io
import json
import os
import runpy
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import ANY, Mock, call, patch

import server


class StartupTests(unittest.TestCase):
    def test_invalid_port_reports_one_clear_line(self):
        value = "not-a-port\nexample"
        with TemporaryDirectory() as folder:
            env = dict(os.environ, PORT=value, VERITY_MODEL=str(Path(folder) / "missing"))
            for entrypoint in ("server.py", "app.py"):
                with self.subTest(entrypoint=entrypoint):
                    script = Path(server.__file__).with_name(entrypoint)
                    result = subprocess.run(
                        [sys.executable, "-B", str(script)],
                        env=env, capture_output=True, encoding="utf-8", timeout=10,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)
                    self.assertIn("PORT", result.stderr)
                    self.assertIn(repr(value), result.stderr)
                    self.assertIn("integer", result.stderr)

    def test_valid_port_reaches_waitress_after_warmup(self):
        for entrypoint in ("server", "app"):
            for value in ("8081", "0"):
                calls = Mock()
                with (
                    self.subTest(entrypoint=entrypoint, port=value),
                    patch.dict(os.environ, PORT=value),
                    patch.dict(sys.modules),
                    patch("app.infer", calls.infer),
                    patch("waitress.serve", calls.serve),
                ):
                    sys.modules.pop("server", None)
                    runpy.run_module(entrypoint, run_name="__main__")
                    self.assertEqual(
                        calls.mock_calls,
                        [
                            call.infer("The sky is blue.", "The sky is blue."),
                            call.serve(
                                ANY, host="127.0.0.1", port=int(value), threads=6,
                                connection_limit=32, max_request_body_size=120000,
                                max_request_header_size=8192, channel_timeout=180,
                            ),
                        ],
                    )
                    self.assertIsInstance(calls.serve.call_args.kwargs["port"], int)

    def test_invalid_port_on_import_still_raises_value_error(self):
        with patch.dict(os.environ, PORT="not-a-port"):
            with self.assertRaises(ValueError):
                runpy.run_module("server", run_name="imported_server")


class HandlerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(server, "recent", collections.deque()))
        self.enterContext(patch.object(server, "slots", threading.BoundedSemaphore(2)))
        self.audit = self.enterContext(patch.object(server.app, "audit"))
        self.audit.return_value = {"answer": "example"}

    def request(self, path, status, method="GET", **headers):
        env = {
            "PATH_INFO": path,
            "REQUEST_METHOD": method,
            "HTTP_HOST": f"localhost:{server.port}",
            "CONTENT_TYPE": "application/json",
            "wsgi.input": io.BytesIO(b'{"source": "example"}'),
            **headers,
        }
        start = Mock()
        body = b"".join(server.handle(env, start))
        start.assert_called_once()
        actual, response_headers = start.call_args.args
        self.assertEqual(actual.split()[0], str(status))
        self.assertEqual(dict(response_headers)["Content-Type"], "application/json")
        data = json.loads(body)
        if status >= 400:
            self.assertIsInstance(data["error"], str)
        return data

    def test_health_and_unknown_route(self):
        self.assertEqual(self.request("/health", 200), {"verifier": "ready"})
        self.request("/missing", 404)
        self.audit.assert_not_called()

    @patch("server.urllib.request.urlopen")
    def test_readiness(self, urlopen):
        tags = {"models": [{"name": server.app.LLM}]}
        urlopen.return_value = io.BytesIO(json.dumps(tags).encode())
        self.assertEqual(self.request("/ready", 200), {"model": server.app.LLM})
        urlopen.return_value = io.BytesIO(b'{"models":[]}')
        self.request("/ready", 503)
        urlopen.side_effect = OSError
        self.request("/ready", 503)

    def test_rejected_requests_do_not_reach_audit(self):
        self.request("/audit", 415, "POST", CONTENT_TYPE="text/plain")
        self.request("/audit", 403, "POST", HTTP_HOST="example.org")
        self.request("/audit", 403, "POST", HTTP_ORIGIN="https://example.org")
        self.audit.assert_not_called()

    @patch("server.time.monotonic", return_value=100)
    def test_request_window(self, clock):
        server.recent.extend([41] * 60)
        self.request("/audit", 429, "POST")
        self.audit.assert_not_called()
        clock.return_value = 101
        result = self.request("/audit", 200, "POST")
        self.audit.assert_called_once_with({"source": "example"})
        self.assertEqual(result, self.audit.return_value)

    def test_busy_and_recovery(self):
        with server.slots, server.slots:
            result = self.request("/audit", 503, "POST")
            self.assertIn("Busy", result["error"])
            self.audit.assert_not_called()
        self.request("/audit", 200, "POST")
        self.audit.assert_called_once()
