#!/usr/bin/env python3
"""
Lightweight HTTP bridge for n8n -> TimesFM monitor.py & intraday_engine.py.
Listens on the Docker bridge IP (172.16.0.1:8787) so n8n can trigger host scripts.
"""

import hmac
import json
import os
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
BASE_DIR = Path(__file__).resolve().parent
PYTHON_BIN = str(BASE_DIR / ".venv" / "bin" / "python")
MONITOR_SCRIPT = str(BASE_DIR / "monitor.py")
INTRADAY_SCRIPT = str(BASE_DIR / "intraday_engine.py")
EOD_SCRIPT = str(BASE_DIR / "alpha_pipeline" / "eod_scorecard.py")
PAPER_DB = BASE_DIR / "intraday_paper.sqlite"
BRIDGE_AUTH_CONF = Path("/root/config/bridge_auth.conf")
SCRIPT_LOCK = threading.Lock()


def _load_timesfm_token() -> str:
    tok = os.environ.get("TIMESFM_API_TOKEN", "").strip()
    if tok:
        return tok
    if BRIDGE_AUTH_CONF.exists():
        try:
            for line in BRIDGE_AUTH_CONF.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("TIMESFM_API_TOKEN="):
                    return line.split("=", 1)[1].strip().strip("'\"")
        except Exception:
            pass
    return ""


class Handler(BaseHTTPRequestHandler):
    def _is_authorized(self) -> bool:
        expected = _load_timesfm_token()
        auth_hdr = self.headers.get("Authorization", "")
        if not expected or not auth_hdr.startswith("Bearer "):
            return False
        provided = auth_hdr[7:].strip()
        return hmac.compare_digest(expected, provided)

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if not self._is_authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path == "/report":
            self._run_script(MONITOR_SCRIPT, ["--report"])
            return
        if self.path == "/run-monitor":
            self._run_script(MONITOR_SCRIPT, [])
            return
        if self.path == "/intraday-report":
            self._run_script(INTRADAY_SCRIPT, ["report"])
            return
        if self.path == "/intraday-scan":
            self._run_script(INTRADAY_SCRIPT, ["scan"])
            return
        if self.path == "/intraday-squareoff":
            self._run_script(INTRADAY_SCRIPT, ["squareoff"])
            return
        if self.path == "/intraday-ta-sync":
            self._run_script(INTRADAY_SCRIPT, ["ta-sync"])
            return
        if self.path == "/intraday-check-exits":
            self._run_script(INTRADAY_SCRIPT, ["check-exits"])
            return
        if self.path == "/intraday-playbook":
            self._run_script(INTRADAY_SCRIPT, ["playbook"])
            return
        if self.path == "/eod-scorecard":
            self._run_script(EOD_SCRIPT, [])
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._is_authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path == "/run-monitor":
            self._run_script(MONITOR_SCRIPT, [])
            return
        if self.path == "/intraday-scan":
            self._run_script(INTRADAY_SCRIPT, ["scan"])
            return
        if self.path == "/intraday-squareoff":
            self._run_script(INTRADAY_SCRIPT, ["squareoff"])
            return
        if self.path == "/intraday-ta-sync":
            self._run_script(INTRADAY_SCRIPT, ["ta-sync"])
            return
        if self.path == "/intraday-check-exits":
            self._run_script(INTRADAY_SCRIPT, ["check-exits"])
            return
        if self.path == "/intraday-playbook":
            self._run_script(INTRADAY_SCRIPT, ["playbook"])
            return
        if self.path == "/eod-scorecard":
            self._run_script(EOD_SCRIPT, [])
            return
        self._send_json(404, {"error": "Not found"})

    def _run_script(self, script: str, extra_args: list[str]) -> None:
        try:
            with SCRIPT_LOCK:
                proc = subprocess.run(
                    [PYTHON_BIN, script, *extra_args],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
            ok = proc.returncode == 0
            self._send_json(
                200 if ok else 500,
                {
                    "ok": ok,
                    "returncode": proc.returncode,
                    "output": proc.stdout.strip(),
                    "stderr": proc.stderr.strip(),
                },
            )
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, format: str, *args: object) -> None:
        pass


def _exit_monitor_loop() -> None:
    """Poll open TimesFM paper trades every 60s during market hours for fast SL/trail exits."""
    while True:
        time.sleep(60)
        try:
            now_ist = datetime.now(IST)
            hhmm = now_ist.strftime("%H:%M")
            if now_ist.weekday() >= 5 or not ("09:15" <= hhmm <= "15:10"):
                continue
            if not PAPER_DB.exists():
                continue
            conn = sqlite3.connect(PAPER_DB, timeout=10)
            try:
                open_cnt = conn.execute(
                    "SELECT COUNT(*) FROM intraday_trades WHERE status = 'OPEN'"
                ).fetchone()[0]
            finally:
                conn.close()
            if open_cnt <= 0:
                continue
            with SCRIPT_LOCK:
                proc = subprocess.run(
                    [PYTHON_BIN, INTRADAY_SCRIPT, "check-exits"],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if data.get("closed"):
                    print(f"[timesfm-exit-monitor] Closed: {data['closed']}", flush=True)
        except Exception as exc:
            print(f"[timesfm-exit-monitor] Error: {exc}", flush=True)


if __name__ == "__main__":
    threading.Thread(target=_exit_monitor_loop, daemon=True).start()
    server = ThreadingHTTPServer(("172.16.0.1", 8787), Handler)
    print("TimesFM n8n bridge listening on http://172.16.0.1:8787", flush=True)
    server.serve_forever()
