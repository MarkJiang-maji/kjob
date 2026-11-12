"""fair-scheduler admission webhook: standard library only, so it starts on a plain python image.

POST /mutate   PyTorchJob CREATE -> queue GPU jobs while the scheduler is alive
POST /validate PyTorchJob UPDATE -> only the scheduler may release a queued job
GET  /healthz
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import os
import signal
import ssl
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rules
from tls_reload import ReloadingTLSContext

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fair-scheduler-webhook")

STATE_NAMESPACE = os.getenv("STATE_NAMESPACE", "fair-scheduler")
STATE_CONFIGMAP = os.getenv("STATE_CONFIGMAP", "fair-scheduler-state")
SCHEDULER_USER = os.getenv("SCHEDULER_USER", f"system:serviceaccount:{STATE_NAMESPACE}:fair-scheduler")
HEARTBEAT_MAX_AGE = float(os.getenv("HEARTBEAT_MAX_AGE_SECONDS", "120"))
CACHE_SECONDS = 10.0
SA_DIR = "/var/run/secrets/kubernetes.io/serviceaccount"


class Heartbeat:
    """Is the scheduler alive? Any error reading it counts as 'not alive' (fail open: jobs are not queued)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._checked = 0.0
        self._alive = False

    def _read(self) -> float:
        host = os.environ["KUBERNETES_SERVICE_HOST"]
        port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        url = f"https://{host}:{port}/api/v1/namespaces/{STATE_NAMESPACE}/configmaps/{STATE_CONFIGMAP}"
        with open(f"{SA_DIR}/token") as f:
            token = f.read().strip()
        ctx = ssl.create_default_context(cafile=f"{SA_DIR}/ca.crt")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=2, context=ctx) as resp:
            return float((json.load(resp).get("data") or {}).get("heartbeat", "0"))

    def alive(self) -> bool:
        with self._lock:
            now = time.time()
            if now - self._checked >= CACHE_SECONDS:
                try:
                    self._alive = now - self._read() <= HEARTBEAT_MAX_AGE
                except Exception as exc:  # noqa: BLE001 -- any failure means: do not queue
                    log.warning("cannot read scheduler heartbeat, admitting jobs without queueing: %s", exc)
                    self._alive = False
                self._checked = now
            return self._alive


HEARTBEAT = Heartbeat()


def review_response(uid: str, allowed: bool = True, message: str = "", patch: list | None = None,
                    warning: str | None = None) -> dict:
    resp: dict = {"uid": uid, "allowed": allowed}
    if not allowed:
        resp["status"] = {"code": 403, "message": message}
    if patch:
        resp["patchType"] = "JSONPatch"
        resp["patch"] = base64.b64encode(json.dumps(patch).encode()).decode()
    if warning:
        resp["warnings"] = [warning]
    return {"apiVersion": "admission.k8s.io/v1", "kind": "AdmissionReview", "response": resp}


def request_path(raw: str) -> str:
    return raw.split("?", 1)[0]


def handle(path: str, review: dict) -> dict:
    req = review.get("request") or {}
    uid = req.get("uid", "")
    kind = req.get("kind") or {}
    if kind.get("group") != "kubeflow.org" or kind.get("kind") != "PyTorchJob":
        return review_response(uid)
    obj = req.get("object") or {}
    name = f"{req.get('namespace')}/{(obj.get('metadata') or {}).get('name')}"
    if path == "/mutate" and req.get("operation") == "CREATE":
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        patch, warning = rules.mutate(obj, HEARTBEAT.alive(), now)
        if patch:
            log.info("%s %s", name, "queued" if any(p["path"].startswith("/spec") for p in patch) else "bypassed")
        return review_response(uid, patch=patch, warning=warning)
    if path == "/validate" and req.get("operation") == "UPDATE":
        user = (req.get("userInfo") or {}).get("username", "")
        allowed, message = rules.validate_update(req.get("oldObject") or {}, obj, user, SCHEDULER_USER)
        if not allowed:
            log.info("denied %s for %s: %s", name, user, message)
        return review_response(uid, allowed, message)
    return review_response(uid)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if request_path(self.path) == "/healthz":
            self._send(200, b"ok\n", "text/plain")
        else:
            self._send(404, b"")

    def do_POST(self):  # noqa: N802
        try:
            review = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            # the API server calls e.g. /mutate?timeout=3s
            self._send(200, json.dumps(handle(request_path(self.path), review)).encode())
        except Exception:  # noqa: BLE001 -- a 500 makes the API server apply failurePolicy: Ignore
            log.exception("admission request failed")
            self._send(500, b"")

    def log_message(self, fmt, *args):  # quiet access log; decisions are logged in handle()
        pass


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))    # PID 1: exit promptly on pod deletion
    cert_dir = os.getenv("TLS_DIR", "/tls")
    tls = ReloadingTLSContext(f"{cert_dir}/tls.crt", f"{cert_dir}/tls.key")
    server = ThreadingHTTPServer(("0.0.0.0", int(os.getenv("PORT", "8443"))), Handler)
    server.socket = tls.context.wrap_socket(server.socket, server_side=True)
    log.info("listening on %s, scheduler user %s", server.server_address, SCHEDULER_USER)
    server.serve_forever()


if __name__ == "__main__":
    main()
