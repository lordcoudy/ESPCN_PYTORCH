import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

import demo
import training
from settings import Settings
from tuning import tune
from utils import BEST_CHECKPOINT_FILE, checkpoint, export_model, record_best_checkpoint, train_step


class TrainingWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        defaults = Path(__file__).resolve().parents[1] / "settings.yaml"
        with defaults.open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)
        self.config.update(
            cuda=False, mps=False, optimized=False, channels_last=False, use_bn=False,
            epochs_number=4, epoch=4, trials=1, threads=0, batch_size=1,
            test_batch_size=2, optimizer="sgd", gradient_accumulation_steps=2,
            checkpoint_frequency=2, cache_dataset=False, show_progress_bar=False,
            early_stopping=False, pruning=False, scheduler=True,
        )
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory)
        self.fixture = TensorDataset(torch.rand(3, 1, 8, 8), torch.rand(3, 1, 16, 16))
        self.enterContext(patch("settings.get_training_set", return_value=self.fixture))
        self.enterContext(patch("settings.get_validation_set", return_value=self.fixture))

    def settings(self, **overrides):
        path = Path("settings.yaml")
        path.write_text(yaml.safe_dump(self.config | overrides), encoding="utf-8")
        return Settings()

    def test_selects_on_validation_and_finishes_partial_accumulation(self):
        settings = self.settings()
        self.assertIsInstance(settings.optimizer, torch.optim.SGD)
        updates = []
        settings.optimizer.register_step_post_hook(lambda *args: updates.append(1))
        validation_scores = iter((28, 27, 26, 25))
        evaluate = training.evaluate
        held_out_models = []

        def scores(runtime, loader, model=None, bar=None, label="Evaluating"):
            if loader is runtime.validation_data_loader:
                return 0.1, next(validation_scores), 0.8
            held_out_models.append(model)
            return evaluate(runtime, loader, model, bar, label)

        def load_test_images(_):
            self.assertEqual(len(updates), 8)
            return self.fixture

        with patch("training.evaluate", side_effect=scores), patch(
            "settings.get_test_set", side_effect=load_test_images
        ) as test_dataset:
            self.assertEqual(training.train_model(settings), 0)
            test_dataset.assert_called_once()
        self.assertEqual(len(held_out_models), 1)
        self.assertEqual(settings.scheduler.last_epoch, settings.scheduler.total_steps)
        self.assertEqual(settings.scheduler.total_steps, 8)

        run = Path(settings.model_dir)
        expected = f"{settings.name}_ckp1.pth"
        self.assertEqual((run / BEST_CHECKPOINT_FILE).read_text().strip(), expected)
        self.assertTrue((run / f"{settings.name}_ckp2.pth").is_file())
        self.assertTrue((run / f"{settings.name}_ckp4.pth").is_file())
        model = demo.load_model(self.settings(mode="demo"))
        torch.testing.assert_close(
            model.state_dict(), torch.load(run / expected, weights_only=True)
        )
        torch.testing.assert_close(model.state_dict(), held_out_models[0].state_dict())

    def test_tuned_run_applies_winners_and_can_be_discovered(self):
        settings = self.settings()
        previous_name = settings.name
        best = tune(settings)
        self.assertNotEqual(settings.name, previous_name)
        self.assertEqual(settings.training_data_loader.batch_size, best["batch_size"])
        self.assertEqual(settings.model.dropout_rate, best["dropout_rate"])
        self.assertEqual(type(settings.optimizer).__name__, best["optimizer"])
        self.assertEqual(settings.scheduler.total_steps, settings.epochs_number)

        recorded = checkpoint(settings, settings.model, 1)
        record_best_checkpoint(recorded)
        with patch("settings.get_training_set") as dataset:
            model = demo.load_model(self.settings(mode="demo"))
            dataset.assert_not_called()
        torch.testing.assert_close(
            model.state_dict(), torch.load(recorded, weights_only=True)
        )

    def test_compiled_model_exports_reusable_torchscript(self):
        settings = self.settings(separable=True, use_bn=True)
        model = torch.compile(settings.model.eval(), backend="eager")
        path = export_model(settings, model, 1)
        restored = torch.jit.load(path, map_location="cpu")
        data = torch.rand(1, 1, 12, 12)
        with torch.inference_mode():
            torch.testing.assert_close(restored(data), model(data))

    def test_object_aware_checkpoint_reloads_without_pretrained_download(self):
        resnet18 = models.resnet18

        def local_resnet18(*, weights):
            self.assertIsNone(weights)
            return resnet18(weights=weights)

        architecture = {"optimized": True, "num_classes": 2}
        path = Path("object_aware.pth")
        with patch("model_ench.models.resnet18", side_effect=local_resnet18):
            template = self.settings(mode="demo", **architecture).create_model(pretrained_classifier=False)
            torch.save(template.state_dict(), path)
            preload = dict(architecture, preload=True, preload_path=str(path))
            demo_model = demo.load_model(self.settings(mode="demo", **preload))
            resumed = self.settings(mode="train", tuning=True, **preload)
            torch.testing.assert_close(template.state_dict(), resumed.model.state_dict())
            tune(resumed)
        torch.testing.assert_close(template.state_dict(), demo_model.state_dict())
        torch.testing.assert_close(template.state_dict(), resumed.model.state_dict())

    def test_uneven_accumulation_matches_a_single_batch(self):
        settings = SimpleNamespace(
            device=torch.device("cpu"), criterion=torch.nn.MSELoss(), scaler=None,
            gradient_accumulation_steps=2,
        )
        data = torch.ones(3, 1, 1, 1)
        targets = torch.tensor([0.1, 0.1, 0.7]).reshape_as(data)
        parameters = []
        for batch_size in (2, 3):
            model = torch.nn.Conv2d(1, 1, 1, bias=False)
            with torch.no_grad():
                model.weight.zero_()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            loader = DataLoader(TensorDataset(data, targets), batch_size=batch_size)
            for iteration, (batch, target) in enumerate(loader, 1):
                train_step(settings, batch, target, model, optimizer, iteration, loader)
            parameters.append(model.weight.detach())
        torch.testing.assert_close(*parameters)

    def test_psnr_average_is_independent_of_batch_size(self):
        inputs = torch.zeros(2, 1, 16, 16)
        targets = torch.stack([torch.full((1, 16, 16), error) for error in (0.1, 0.5)])
        settings = SimpleNamespace(
            device=torch.device("cpu"), channels_last=False, model=torch.nn.Identity(),
        )
        data = TensorDataset(inputs, targets)
        first = training.evaluate(settings, DataLoader(data, batch_size=1))
        second = training.evaluate(settings, DataLoader(data, batch_size=2))
        self.assertAlmostEqual(first[1], 13.0103, places=4)
        for a, b in zip(first, second):
            self.assertAlmostEqual(a, b, places=5)
