import copy
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from threading import Event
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

    def test_concurrent_save_survives_job_launch(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = directory / "settings.yaml"
        path.write_text("epochs_number: 3\n", encoding="utf-8")
        launch_read, continue_launch = Event(), Event()
        save_entered, save_finished = Event(), Event()
        read_settings = web_server.load_settings
        save_settings = web_server.save_settings

        def pause_after_read():
            settings = read_settings()
            launch_read.set()
            self.assertTrue(continue_launch.wait(5))
            return settings

        def observe_save(settings):
            if settings["epochs_number"] == 9:
                save_entered.set()
                result = save_settings(settings)
                save_finished.set()
                return result
            return save_settings(settings)

        def post(route, payload):
            with web_server.app.test_client() as client:
                client.environ_base["REMOTE_ADDR"] = "127.0.0.1"
                return client.post(route, json=payload).status_code

        with patch.multiple(web_server, SETTINGS_FILE=path,
                            load_settings=pause_after_read, save_settings=observe_save), patch(
            "web_server.run_training_process"
        ), ThreadPoolExecutor(max_workers=2) as threads:
            launch = threads.submit(post, "/api/training/start", {"mode": "train"})
            try:
                self.assertTrue(launch_read.wait(3))
                save = threads.submit(post, "/api/settings", {"epochs_number": 9})
                self.assertTrue(save_entered.wait(3))
                self.assertFalse(save_finished.wait(0.2))
            finally:
                continue_launch.set()
            self.assertEqual(launch.result(timeout=3), 200)
            self.assertEqual(save.result(timeout=3), 200)
        self.assertEqual(yaml.safe_load(path.read_text())["epochs_number"], 9)

    def test_model_listing_includes_older_weights_and_excludes_torchscript(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        run = root / "run"
        run.mkdir()
        for name, modified in (("run_ckp1.pth", 100), ("run_ckp2.pth", 200), ("run_TRACED_ckp2.pth", 300)):
            path = run / name
            path.touch()
            os.utime(path, (modified, modified))
        with patch.object(web_server, "MODELS_DIR", root), web_server.app.test_client() as client:
            client.environ_base["REMOTE_ADDR"] = "127.0.0.1"
            models = client.get("/api/models").get_json()
        self.assertEqual([checkpoint["name"] for checkpoint in models[0]["checkpoints"]],
                         ["run_ckp2.pth", "run_ckp1.pth"])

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
