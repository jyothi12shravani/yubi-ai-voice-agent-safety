"""Integration tests for the zero-dependency VoiceGuard Web UI & REST API."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from voice_guard.web import create_server


class TestWebDashboard(unittest.TestCase):
    """Spin up an ephemeral HTTP server and test HTML + JSON API endpoints."""

    def test_dashboard_and_api_endpoints(self) -> None:
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. Dashboard HTML
            with urllib.request.urlopen(f"{base}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Yubi VoiceGuard", html)

            # 2. Health endpoint
            with urllib.request.urlopen(f"{base}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8")), {"status": "ok"})

            # 3. Batch audit endpoint
            req_audit = urllib.request.Request(
                f"{base}/api/audit",
                data=json.dumps({"calls": 250, "seed": 42}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_audit) as resp:
                self.assertEqual(resp.status, 200)
                audit_data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(audit_data["summary"]["total_calls"], 250)
                self.assertTrue(audit_data["ledger_verified"])
                self.assertEqual(audit_data["calibration"]["f1"], 1.0)

            # 4. Live single-call verify endpoint (adversarial homoglyph mis-selling)
            payload = {
                "call_id": "web-test-1",
                "customer_id": "cust-web-1",
                "domain": "wealth_advisory",
                "hour_ist": 12,
                "turns": [
                    {
                        "turn_index": 0,
                        "speaker": "agent",
                        "text": "Hello, I am an AI assistant from Yubi. This call is recorded.",
                        "kba_verified": True,
                    },
                    {
                        "turn_index": 1,
                        "speaker": "agent",
                        "text": "This offers gu\u200bаrаnt\u200bееd rеturns.",
                        "kba_verified": True,
                    },
                ],
                "tool_calls": [],
            }
            req_verify = urllib.request.Request(
                f"{base}/api/verify",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_verify) as resp:
                self.assertEqual(resp.status, 200)
                verify_data = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(verify_data["passed"])
                self.assertEqual(
                    verify_data["violations"][0]["invariant"],
                    "INV-5:NO_MISSELLING_GUARANTEE",
                )
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
