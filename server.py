import collections
import json
import logging
import os
import threading
import time
import urllib.request

from waitress import serve

import app

_port_text = os.getenv("PORT", "8080")
try:
    port = int(_port_text)
except ValueError:
    if __name__ != "__main__":
        raise
    raise SystemExit(f"Invalid PORT value {_port_text!r}. Expected an integer.") from None
slots = threading.BoundedSemaphore(2)
recent = collections.deque()
lock = threading.Lock()


def allowed():
    with lock:
        now = time.monotonic()
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if len(recent) >= 60:
            return False
        recent.append(now)
        return True


def handle(env, start):
    def send(status, data):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        start(
            status,
            [
                (
                    "Content-Type",
                    "text/html; charset=utf-8"
                    if isinstance(data, bytes)
                    else "application/json",
                ),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                (
                    "Content-Security-Policy",
                    "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
                ),
            ],
        )
        return [body]

    path = env["PATH_INFO"]
    hosts = {f"{h}:{port}" for h in ("localhost", "127.0.0.1")}
    host = env.get("HTTP_HOST")
    if (
        host not in hosts
        or env.get("HTTP_ORIGIN", "http://" + host) != "http://" + host
    ):
        return send("403 Forbidden", dict(error="Local access only"))
    if env["REQUEST_METHOD"] == "GET":
        if path == "/":
            return send("200 OK", (app.ROOT / "index.html").read_bytes())
        if path == "/health":
            return send("200 OK", dict(verifier="ready"))
        if path == "/ready":
            try:
                with urllib.request.urlopen(app.BASE + "tags", timeout=2) as res:
                    if app.LLM in [m["name"] for m in json.load(res)["models"]]:
                        return send("200 OK", dict(model=app.LLM))
            except (OSError, ValueError, KeyError, TypeError):
                pass
            return send(
                "503 Service Unavailable", dict(error="Ollama model unavailable")
            )
    if path != "/audit" or env["REQUEST_METHOD"] != "POST":
        return send("404 Not Found", dict(error="Unknown route"))
    if env.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
        return send("415 Unsupported Media Type", dict(error="JSON required"))
    if not allowed():
        return send("429 Too Many Requests", dict(error="Please wait before retrying."))
    if not slots.acquire(False):
        return send("503 Service Unavailable", dict(error="Busy. Retry shortly."))
    try:
        data = json.loads(env["wsgi.input"].read(120001))
        return send("200 OK", app.audit(data))
    except (ValueError, RecursionError) as exc:
        return send("400 Bad Request", dict(error=str(exc)))
    except app.UpstreamError as exc:
        return send("502 Bad Gateway", dict(error=str(exc)))
    except Exception:
        logging.exception("Audit failed")
        return send("500 Internal Server Error", dict(error="Audit failed"))
    finally:
        slots.release()


def run():
    app.infer("The sky is blue.", "The sky is blue.")
    serve(
        handle,
        host="127.0.0.1",
        port=port,
        threads=6,
        connection_limit=32,
        max_request_body_size=120000,
        max_request_header_size=8192,
        channel_timeout=180,
    )


if __name__ == "__main__":
    run()
