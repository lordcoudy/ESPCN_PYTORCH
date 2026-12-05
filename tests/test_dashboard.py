import copy
import os
import tempfile
import time
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import yaml

import web_server


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(web_server, "training_state", copy.deepcopy(web_server.training_state)))

    def test_worker_uses_launch_settings_and_reports_child_failure(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory)
        repo = str(Path(__file__).resolve().parents[1])
        self.enterContext(patch.dict(os.environ, {"PYTHONPATH": repo}))
        Path("settings.yaml").write_text(yaml.safe_dump({"epochs_number": 3}), encoding="utf-8")
        Path("main.py").write_text(dedent("""
            import os
            import time
            from pathlib import Path

            import yaml
            from custom_logger import report_progress

            Path("ready").touch()
            deadline = time.monotonic() + 5
            while not Path("continue").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            snapshot = Path(os.environ["ESPCN_SETTINGS_FILE"])
            config = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
            report_progress("train", current_epoch=config["epochs_number"], psnr=25.0)
            print("fixture job failed", flush=True)
            raise SystemExit(7)
        """), encoding="utf-8")

        with web_server.app.test_client() as client:
            client.environ_base["REMOTE_ADDR"] = "127.0.0.1"
            start = client.post("/api/training/start", json={"mode": "train"})
            self.assertEqual(start.status_code, 200)
            self.wait_for(lambda: Path("ready").exists())
            save = client.post("/api/settings", json={"epochs_number": 9})
            self.assertEqual(save.status_code, 200)
            Path("continue").touch()
            self.wait_for(lambda: not web_server.job_status()["is_running"])
            status = client.get("/api/training/status").get_json()
            self.assertEqual(status["progress"]["current_epoch"], 3)
            self.assertEqual(status["progress"]["psnr"], 25.0)
            self.assertEqual(status["progress"]["message"], "Failed (exit 7)")
            self.assertEqual(client.get("/api/training/logs").get_json()[-1]["message"], "fixture job failed")

    def test_live_logs_continue_across_rollover_and_job_reset(self):
        for index in range(500):
            web_server.append_job_log(f"entry {index}")
        with web_server.app.test_request_context():
            stream = iter(web_server.api_logs_stream().response)
        self.addCleanup(stream.close)

        with patch("web_server.time.sleep", side_effect=[None, None, TimeoutError]):
            for index in range(500):
                self.assertIn(f"id: {index + 1}\n", next(stream))
            web_server.append_job_log("after rollover")
            self.assertIn("id: 501\n", next(stream))
            with web_server.training_lock:
                web_server.training_state["logs"].clear()
            web_server.append_job_log("new job")
            self.assertIn("id: 502\n", next(stream))

        with web_server.app.test_request_context(headers={"Last-Event-ID": "501"}):
            reconnect = iter(web_server.api_logs_stream().response)
        self.addCleanup(reconnect.close)
        self.assertIn("new job", next(reconnect))

    def wait_for(self, predicate):
        deadline = time.monotonic() + 8
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("Dashboard worker did not reach the expected state")
            time.sleep(0.01)
