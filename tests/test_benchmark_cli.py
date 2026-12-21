"""CUDA integration regressions for the benchmark CLI; no dataset download needed."""

import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(torch.cuda.is_available(), "Benchmark evaluation requires CUDA")
class BenchmarkCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from basicsr.models.archs.RetinexFormer_arch import RetinexFormer

        cls.temp = tempfile.TemporaryDirectory(prefix="retinexformer-cli-test-")
        cls.folder = Path(cls.temp.name)
        cls.weights = cls.folder / "weights.pth"
        torch.manual_seed(0)
        model = RetinexFormer(n_feat=40, stage=1, num_blocks=[1, 2, 2])
        torch.save({"params": model.state_dict()}, cls.weights)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.folder = self.__class__.folder / self._testMethodName
        self.input = self.folder / "input"
        self.target = self.folder / "target"
        self.input.mkdir(parents=True)
        self.target.mkdir()
        self.output = self.folder / "output"

    def evaluate(self, *flags, custom_output=True):
        config = yaml.safe_load((ROOT / "Options/RetinexFormer_LOL_v1.yml").read_text())
        config["datasets"]["val"]["dataroot_lq"] = str(self.input)
        config["datasets"]["val"]["dataroot_gt"] = str(self.target)
        path = self.folder / "config.yml"
        path.write_text(yaml.safe_dump(config))
        command = [
            sys.executable, str(ROOT / "Enhancement/test_from_dataset.py"),
            "--opt", str(path), "--weights", str(self.weights), "--dataset", "LOL_v1",
            "--gpus", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "--result_dir", str(self.folder / "results"), *flags,
        ]
        if custom_output:
            command.extend(["--output_dir", str(self.output)])
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90, check=False)

    def test_missing_images_fail_instead_of_nan_success(self):
        result = self.evaluate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No input images found", result.stderr)
        self.assertNotIn("PSNR: nan", result.stdout)

    def test_mismatched_pairs_are_not_silently_truncated(self):
        for name in ["one.png", "two.png"]:
            Image.new("RGB", (32, 32), (25, 25, 25)).save(self.input / name)
        Image.new("RGB", (32, 32), (80, 80, 80)).save(self.target / "one.png")
        result = self.evaluate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("matching input/target counts", result.stderr)

    def test_equal_counts_with_different_image_ids_fail_before_inference(self):
        for folder, names in [(self.input, ["111.png", "146.png"]),
                              (self.target, ["111.png", "179.png"])]:
            for name in names:
                Image.new("RGB", (32, 32)).save(folder / name)
        result = self.evaluate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing targets for ['146']", result.stderr)
        self.assertIn("unexpected targets ['179']", result.stderr)
        self.assertNotIn("PSNR:", result.stdout)
        self.assertFalse(list(self.output.glob("*.png")))

    def test_duplicate_image_ids_are_ambiguous(self):
        for folder in [self.input, self.target]:
            for name in ["one.png", "one.jpg"]:
                Image.new("RGB", (32, 32)).save(folder / name)
        result = self.evaluate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate image ID 'one'", result.stderr)
        self.assertFalse(list(self.output.glob("*.png")))

    def test_pairs_by_id_when_extensions_change_sort_order(self):
        # Natural sorting orders both JPGs first, but they have different IDs and sizes.
        pairs = [("1.jpg", "1.png", (32, 32)), ("01.png", "01.jpg", (40, 32))]
        for src, gt, size in pairs:
            Image.new("RGB", size, (25, 25, 25)).save(self.input / src)
            Image.new("RGB", size, (80, 80, 80)).save(self.target / gt)
        result = self.evaluate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for src, _, size in pairs:
            with Image.open(self.output / Path(src).with_suffix(".png")) as image:
                self.assertEqual(image.size, size)

    def test_evaluation_modes_preserve_previous_results(self):
        Image.new("RGB", (32, 32), (25, 25, 25)).save(self.input / "one.png")
        Image.new("RGB", (32, 32), (80, 80, 80)).save(self.target / "one.png")
        modes = [
            ((), ""),
            (("--GT_mean",), "GT_mean"),
            (("--self_ensemble",), "self_ensemble"),
            (("--self_ensemble", "--GT_mean"), "GT_mean_self_ensemble"),
        ]
        saved = {}
        for flags, directory in modes:
            with self.subTest(flags=flags):
                result = self.evaluate(*flags, custom_output=False)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                path = self.folder / "results" / directory / "LOL_v1/config/weights/one.png"
                saved[path] = path.read_bytes()
                for previous, content in saved.items():
                    self.assertEqual(previous.read_bytes(), content)

    def test_odd_width_high_resolution_keeps_dimensions(self):
        size = (65, 3001)
        Image.new("RGB", size, (25, 25, 25)).save(self.input / "odd.png")
        Image.new("RGB", size, (80, 80, 80)).save(self.target / "odd.png")
        for flags, folder in [((), self.output), (("--self_ensemble",), self.output / "self_ensemble")]:
            with self.subTest(flags=flags):
                result = self.evaluate(*flags)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with Image.open(folder / "odd.png") as image:
                    self.assertEqual(image.size, size)
                metrics = re.findall(r"(?:PSNR|SSIM):\s*(\S+)", result.stdout)
                self.assertEqual(len(metrics), 2)
                self.assertTrue(all(math.isfinite(float(value)) for value in metrics))


if __name__ == "__main__":
    unittest.main()
