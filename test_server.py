import collections
import io
import json
import threading
import unittest
from unittest.mock import Mock, patch

import server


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
