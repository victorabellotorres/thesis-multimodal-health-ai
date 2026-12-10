"""Unit tests of the package, on small synthetic data: no dataset, no pretrained weights and no account.

The classes that build a model are skipped without the training extra, and the AI Hub client is simulated.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import tempfile
import urllib.error
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from nutrition5k.clear import clear_preparation
from nutrition5k.cli import main
from PIL import Image

from nutrition5k.dataset import DishRecord, load_dataset, split_validation
from nutrition5k.download import download_overhead
from nutrition5k.errors import Nutrition5kError
from nutrition5k.evaluation import evaluate_predictions, summarize_seeds
from nutrition5k.fetch import fetch_dataset_index
from nutrition5k.models import AverageBaseline
from nutrition5k.preprocess import MANUAL_EXCLUSIONS, label_errors, scan_groups, write_preprocess


def _metadata_row(dish_id: str, value: int) -> str:
    return ",".join(
        (
            dish_id,
            str(100 + value),
            str(200 + value),
            "10.0",
            "20.0",
            "30.0",
            "1",
            "ingr_0000000001",
            "test ingredient",
            "200.0",
            "100.0",
            "10.0",
            "20.0",
            "30.0",
        )
    )


def _make_dataset(root: Path, train_count: int = 40, test_count: int = 12) -> None:
    metadata_dir = root / "metadata"
    split_dir = root / "dish_ids" / "splits"
    metadata_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    train_ids = [f"dish_{index:010d}" for index in range(train_count)]
    test_ids = [f"dish_{1000 + index:010d}" for index in range(test_count)]
    all_ids = train_ids + test_ids
    midpoint = len(all_ids) // 2
    cafe1_rows = (
        _metadata_row(dish_id, index)
        for index, dish_id in enumerate(all_ids[:midpoint])
    )
    (metadata_dir / "dish_metadata_cafe1.csv").write_text(
        "\n".join(cafe1_rows) + "\n",
        encoding="utf-8",
    )
    (metadata_dir / "dish_metadata_cafe2.csv").write_text(
        "\n".join(
            _metadata_row(dish_id, midpoint + index)
            for index, dish_id in enumerate(all_ids[midpoint:])
        )
        + "\n",
        encoding="utf-8",
    )
    (split_dir / "depth_train_ids.txt").write_text(
        "\n".join(reversed(train_ids)) + "\n", encoding="utf-8"
    )
    (split_dir / "depth_test_ids.txt").write_text(
        "\n".join(reversed(test_ids)) + "\n", encoding="utf-8"
    )


class Nutrition5kDatasetTest(unittest.TestCase):
    def test_clear_removes_prepared_data_and_preserves_baseline_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "data" / "nutrition5k"
            output_root = root / "outputs" / "average-baseline"
            (data_root / "imagery").mkdir(parents=True)
            (data_root / "imagery" / "video.h264").touch()
            output_root.mkdir(parents=True)
            (output_root / "evaluation.json").touch()

            summary = clear_preparation(data_root)

            self.assertEqual((summary.removed, summary.absent), (1, 0))
            self.assertFalse(data_root.exists())
            self.assertTrue(output_root.exists())

    def test_clear_command_uses_only_the_project_data_root(self) -> None:
        summary = SimpleNamespace(removed=1, absent=0)
        with patch("nutrition5k.cli.clear_preparation", return_value=summary) as clear:
            self.assertEqual(main(["clear"]), 0)

        clear.assert_called_once_with(Path("data/nutrition5k"))

    def test_fetch_downloads_required_files_and_is_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def response() -> MagicMock:
                result = MagicMock()
                result.__enter__.return_value = result
                result.read.side_effect = [b"contents", b""]
                return result

            with patch(
                "nutrition5k.fetch.urllib.request.urlopen",
                side_effect=lambda *args, **kwargs: response(),
            ) as urlopen:
                first = fetch_dataset_index(root)

            self.assertEqual((first.downloaded, first.skipped), (4, 0))
            self.assertEqual(urlopen.call_count, 4)
            self.assertTrue((root / "metadata/dish_metadata_cafe1.csv").is_file())
            self.assertTrue((root / "dish_ids/splits/depth_test_ids.txt").is_file())

            with patch("nutrition5k.fetch.urllib.request.urlopen") as urlopen:
                second = fetch_dataset_index(root)

            self.assertEqual((second.downloaded, second.skipped), (0, 4))
            urlopen.assert_not_called()

    def test_fetch_command_uses_the_default_data_root(self) -> None:
        summary = SimpleNamespace(downloaded=4, skipped=0)
        with patch("nutrition5k.cli.fetch_dataset_index", return_value=summary) as fetch:
            self.assertEqual(main(["fetch"]), 0)

        fetch.assert_called_once_with(
            Path("data/nutrition5k"), progress=fetch.call_args.kwargs["progress"]
        )

    def test_prepare_downloads_only_dishes_without_both_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = (SimpleNamespace(dish_id="dish_1"), SimpleNamespace(dish_id="dish_2"))
            done = root / "imagery" / "realsense_overhead" / "dish_1"
            done.mkdir(parents=True)
            (done / "rgb.png").touch()
            (done / "depth_raw.png").touch()
            dataset = SimpleNamespace(root=root, mode="full", train=records, test=())
            summary = SimpleNamespace(downloaded=2, skipped=0, missing=0, failed=())
            with (
                patch("nutrition5k.cli.load_dataset", return_value=dataset) as load,
                patch("nutrition5k.cli.write_preprocess", return_value=(0, 0)) as preprocess,
                patch("nutrition5k.cli.download_overhead", return_value=summary) as download,
            ):
                self.assertEqual(main(["prepare", "--full"]), 0)

        load.assert_called_once_with(Path("data/nutrition5k"), full=True)
        download.assert_called_once_with(
            records[1:], root, progress=download.call_args.kwargs["progress"]
        )
        preprocess.assert_called_once_with(root)

    def test_prepare_reports_failed_dishes(self) -> None:
        records = (SimpleNamespace(dish_id="dish_1"),)
        dataset = SimpleNamespace(root=Path("/missing"), mode="pilot", train=records, test=())
        summary = SimpleNamespace(downloaded=0, skipped=0, missing=0, failed=("dish_1",))
        with (
            patch("nutrition5k.cli.load_dataset", return_value=dataset),
            patch("nutrition5k.cli.write_preprocess", return_value=(0, 0)),
            patch("nutrition5k.cli.download_overhead", return_value=summary),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            self.assertEqual(main(["prepare"]), 1)

        self.assertIn("1 dishes failed and will be retried by the next prepare: dish_1", stderr.getvalue())

    def test_check_reports_missing_images_and_unexpected_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for dish_id, size in (("dish_1", (640, 480)), ("dish_3", (320, 240))):
                folder = root / dish_id
                folder.mkdir()
                Image.new("RGB", size).save(folder / "rgb.png")
            (root / "dish_1" / "depth_raw.png").touch()
            records = (
                SimpleNamespace(dish_id="dish_1", image=root / "dish_1" / "rgb.png"),
                SimpleNamespace(dish_id="dish_2", image=None),
                SimpleNamespace(dish_id="dish_3", image=root / "dish_3" / "rgb.png"),
            )
            dataset = SimpleNamespace(root=root, mode="full", train=records[:2], test=records[2:])
            with (
                patch("nutrition5k.cli.load_dataset", return_value=dataset),
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
            ):
                self.assertEqual(main(["check", "--full"]), 1)

        output = stdout.getvalue()
        self.assertIn("train: 1/2 dishes with an overhead image", output)
        self.assertIn("1 dishes have no depth image (unused by the models): dish_3", output)
        self.assertIn("1 images are not 640x480, as CROP_BOX assumes: dish_3 (320x240)", output)
        self.assertIn("1 dishes have no overhead image: dish_2", output)

    def test_pilot_is_deterministic_and_finds_downloaded_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            first = load_dataset(root)
            image = root / "imagery" / "realsense_overhead" / first.train[0].dish_id / "rgb.png"
            image.parent.mkdir(parents=True)
            image.touch()
            second = load_dataset(root)

            self.assertEqual((len(first.train), len(first.test)), (32, 8))
            first_ids = [record.dish_id for record in first.train]
            second_ids = [record.dish_id for record in second.train]
            self.assertEqual(first_ids, second_ids)
            self.assertIsNone(first.train[0].image)
            self.assertEqual(second.train[0].image, image.resolve())
            self.assertIsNone(second.train[1].image)

    def test_preprocess_finds_impossible_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metadata").mkdir()
            ingredient = "ingr_0000000001,olives,{grams},10.0,1.0,1.0,1.0"
            rows = (
                "dish_1,100.0,200.0,5.0,10.0,5.0," + ingredient.format(grams=200.0),  # consistent
                "dish_2,9000.0,7974.0,800.0,500.0,60.0," + ingredient.format(grams=7974.0),  # huge ingredient
                "dish_3,2000.0,100.0,200.0,10.0,5.0," + ingredient.format(grams=100.0),  # 20 kcal/g
                "dish_4,100.0,150.0,5.0,10.0,5.0," + ingredient.format(grams=100.0),  # grams != mass
            )
            (root / "metadata" / "dish_metadata_cafe1.csv").write_text("\n".join(rows) + "\n")
            (root / "metadata" / "dish_metadata_cafe2.csv").write_text("")

            errors = label_errors(root)

        self.assertEqual(set(errors), {"dish_2", "dish_3", "dish_4"})
        self.assertIn("1500", errors["dish_2"])
        self.assertIn("kcal/g", errors["dish_3"])
        self.assertIn("total mass", errors["dish_4"])

    def test_preprocess_writes_exclusions_and_groups(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metadata").mkdir()
            ingredient = "ingr_0000000001,olives,{grams},10.0,1.0,1.0,1.0"
            (root / "metadata" / "dish_metadata_cafe1.csv").write_text(
                "dish_2,9000.0,7974.0,800.0,500.0,60.0," + ingredient.format(grams=7974.0) + "\n"
            )
            (root / "metadata" / "dish_metadata_cafe2.csv").write_text("")

            count, group_count = write_preprocess(root)
            excluded = {line.split(",")[0] for line in (root / "excluded_dishes.csv").read_text().splitlines()[1:]}
            groups = (root / "dish_groups.csv").read_text().splitlines()

        self.assertEqual(excluded, {"dish_2", *MANUAL_EXCLUSIONS})
        self.assertEqual(count, len(excluded))
        self.assertEqual((groups[0], groups[1], group_count), ("dish_id,group", "dish_2,dish_2", 1))

    def test_scan_groups_join_consecutive_scans_of_one_plate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metadata").mkdir()

            def row(dish_id: str, *ingredients: tuple[str, float]) -> str:
                items = ",".join(f"{key},name,{grams},1.0,1.0,1.0,1.0" for key, grams in ingredients)
                return f"{dish_id},100.0,{sum(grams for _, grams in ingredients)},1.0,1.0,1.0,{items}"

            rows = (
                row("dish_1000", ("ingr_1", 50.0)),
                row("dish_1030", ("ingr_1", 50.0), ("ingr_2", 30.0)),  # adds an item, 30 s later
                row("dish_1060", ("ingr_2", 30.0), ("ingr_1", 49.5)),  # same plate scanned again
                row("dish_1090", ("ingr_3", 80.0)),  # another plate
                row("dish_2000", ("ingr_3", 80.0), ("ingr_4", 5.0)),  # contains it, but 910 s later
            )
            (root / "metadata" / "dish_metadata_cafe1.csv").write_text("\n".join(rows) + "\n")
            (root / "metadata" / "dish_metadata_cafe2.csv").write_text("")

            groups = scan_groups(root)

        self.assertEqual(
            groups,
            {"dish_1000": "dish_1000", "dish_1030": "dish_1000", "dish_1060": "dish_1000",
             "dish_1090": "dish_1090", "dish_2000": "dish_2000"},
        )

    def test_validation_holds_out_whole_groups(self) -> None:
        records = tuple(
            DishRecord(f"dish_{index:04d}", 1.0, 1.0, 1.0, 1.0, 1.0) for index in range(100)
        )
        groups = {record.dish_id: f"plate_{index // 4}" for index, record in enumerate(records)}

        train, validation = split_validation(records, 0.1, groups)
        ungrouped = split_validation(records, 0.1)

        held_out = {groups[record.dish_id] for record in validation}
        self.assertTrue(held_out.isdisjoint(groups[record.dish_id] for record in train))
        self.assertEqual(len(validation), 12)  # three whole groups of four reach the 10 dishes
        self.assertEqual(len(ungrouped[1]), 10)  # without groups, exactly 10% of the dishes

    def test_excluded_dishes_leave_train_but_stay_in_test(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root, train_count=4, test_count=2)
            (root / "excluded_dishes.csv").write_text(
                "dish_id,reasons\ndish_0000000001,x\ndish_0000001000,x\n"
            )
            (root / "dish_groups.csv").write_text("dish_id,group\ndish_0000000000,dish_0000000000\n")

            dataset = load_dataset(root, full=True)

        self.assertNotIn("dish_0000000001", {record.dish_id for record in dataset.train})
        self.assertEqual(len(dataset.train), 3)
        self.assertIn("dish_0000001000", {record.dish_id for record in dataset.test})
        self.assertEqual(dataset.excluded, {"dish_0000000001", "dish_0000001000"})

    def test_exclusions_without_groups_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root, train_count=4, test_count=2)
            (root / "excluded_dishes.csv").write_text("dish_id,reasons\ndish_0000000001,x\n")

            with self.assertRaisesRegex(Nutrition5kError, "run `nutrition5k preprocess`"):
                load_dataset(root, full=True)

    def test_full_mode_uses_every_official_split_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            dataset = load_dataset(root, full=True)

            self.assertEqual((len(dataset.train), len(dataset.test)), (40, 12))

    def test_malformed_metadata_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            bad_metadata = root / "metadata" / "dish_metadata_cafe1.csv"
            bad_metadata.write_text("dish_bad,not-a-number\n", encoding="utf-8")

            with self.assertRaisesRegex(Nutrition5kError, "malformed metadata row"):
                load_dataset(root)

    def test_overlapping_splits_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            test_path = root / "dish_ids" / "splits" / "depth_test_ids.txt"
            existing = test_path.read_text(encoding="utf-8")
            test_path.write_text("dish_0000000000\n" + existing, encoding="utf-8")

            with self.assertRaisesRegex(Nutrition5kError, "splits overlap"):
                load_dataset(root)

    def test_missing_required_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(Nutrition5kError, "required Nutrition5k file is missing"):
                load_dataset(Path(temporary))

    def test_overhead_download_counts_files_missing_upstream(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            record = load_dataset(root).train[0]
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.side_effect = [b"image", b""]

            with patch(
                "nutrition5k.download.urllib.request.urlopen",
                side_effect=[response, urllib.error.HTTPError("url", 404, "missing", {}, None)],
            ):
                summary = download_overhead((record,), root)

            folder = root / "imagery" / "realsense_overhead" / record.dish_id
            self.assertEqual((summary.downloaded, summary.missing), (1, 1))
            self.assertTrue((folder / "rgb.png").is_file())
            self.assertFalse((folder / "depth_raw.png").exists())

    def test_overhead_download_retries_timeouts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            record = load_dataset(root).train[0]
            responses = [MagicMock(), MagicMock()]
            for response in responses:
                response.__enter__.return_value = response
                response.read.side_effect = [b"image", b""]

            with patch(
                "nutrition5k.download.urllib.request.urlopen",
                side_effect=[TimeoutError("The read operation timed out"), *responses],
            ), patch("nutrition5k.download.time.sleep"):
                summary = download_overhead((record,), root)

            self.assertEqual(summary.downloaded, 2)

    def test_overhead_download_skips_empty_files_and_failed_dishes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            first, second = load_dataset(root).train[:2]

            def urlopen(url: str, timeout: int) -> MagicMock:
                if first.dish_id in url:
                    raise TimeoutError("timed out")
                response = MagicMock()
                response.__enter__.return_value = response
                response.read.side_effect = [b"image", b""] if url.endswith("rgb.png") else [b""]
                return response

            with patch("nutrition5k.download.urllib.request.urlopen", side_effect=urlopen), patch(
                "nutrition5k.download.time.sleep"
            ):
                summary = download_overhead((first, second), root)

            self.assertEqual(summary.failed, (first.dish_id,))
            self.assertEqual((summary.downloaded, summary.missing), (1, 1))
            folder = root / "imagery" / "realsense_overhead" / second.dish_id
            self.assertTrue((folder / "rgb.png").is_file())
            self.assertFalse((folder / "depth_raw.png").exists())


class AverageBaselineTest(unittest.TestCase):
    def test_fits_training_means_and_predicts_a_constant_vector(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_dataset(root)
            dataset = load_dataset(root)
            model = AverageBaseline.fit(dataset.train)
            expected = tuple(
                sum(record.targets[index] for record in dataset.train) / len(dataset.train)
                for index in range(5)
            )

            self.assertEqual(model.means, expected)
            dish_ids = (record.dish_id for record in dataset.test)
            self.assertTrue(
                all(vector == expected for vector in model.predict(dish_ids).values())
            )

    def test_evaluator_uses_official_percentage_mae_aggregation(self) -> None:
        records = (
            DishRecord("dish_a", 2.0, 2.0, 2.0, 2.0, 2.0),
            DishRecord("dish_b", 8.0, 8.0, 8.0, 8.0, 8.0),
        )
        result = evaluate_predictions(
            records,
            {"dish_a": (4.0, 4.0, 4.0, 4.0, 4.0), "dish_b": (4.0, 4.0, 4.0, 4.0, 4.0)},
        )

        self.assertEqual(result["metrics"]["total_mass"]["pmae"], 60.0)

    def test_seed_summary_reports_mean_and_sample_sd(self) -> None:
        records = (DishRecord("dish_a", 10.0, 10.0, 10.0, 10.0, 10.0),)
        evaluations = [
            evaluate_predictions(records, {"dish_a": (value,) * 5})
            for value in (8.0, 10.0, 13.0)
        ]
        summary = summarize_seeds(evaluations)

        self.assertAlmostEqual(summary["mean_pmae"]["mean"], 50 / 3)
        self.assertAlmostEqual(summary["mean_pmae"]["sd"], (700 / 3) ** 0.5)
        self.assertEqual(summary["metrics"]["total_mass"]["rsquared"], {"mean": None, "sd": None})


@unittest.skipUnless(importlib.util.find_spec("timm"), "training extra not installed")
class MobileNetTest(unittest.TestCase):
    def test_every_head_layout_predicts_five_targets_in_order(self) -> None:
        import torch

        from nutrition5k.models.nutrition_net import NutritionNet

        images = torch.zeros(2, 3, 64, 64)
        for heads in ("single", "grouped", "per-target"):
            model = NutritionNet("v4s", heads, hidden=(), pretrained=False).eval()
            model.freeze_backbone(1)
            self.assertEqual(model(images).shape, (2, 5))
        self.assertFalse(model.backbone.conv_stem.weight.requires_grad)
        self.assertTrue(model.backbone.conv_head.weight.requires_grad)

    def test_backbone_batchnorm_keeps_its_statistics_but_still_trains(self) -> None:
        import torch

        from nutrition5k.models.nutrition_net import NutritionNet

        model = NutritionNet("v4s", "single", hidden=(), pretrained=False).train()
        norms = [m for m in model.backbone.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        self.assertTrue(norms)
        self.assertFalse(any(norm.training for norm in norms))
        self.assertTrue(all(norm.weight.requires_grad for norm in norms))
        self.assertTrue(model.backbone.conv_stem.training)

        before = norms[0].running_mean.clone()
        model(torch.rand(2, 3, 64, 64))
        self.assertTrue(torch.equal(norms[0].running_mean, before))

    def test_predict_crops_the_plate_and_undoes_the_target_scale(self) -> None:
        import json

        import torch

        from nutrition5k.models.nutrition_net import NutritionNet
        from nutrition5k.training.regression import _transform, crop_plate, predict_image

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            model = NutritionNet("v4s", "grouped", hidden=(8,), pretrained=False).eval()
            torch.save(model.state_dict(), run / "best.pt")
            scale = [100.0, 200.0, 10.0, 20.0, 30.0]
            config = {"backbone": "v4s", "heads": "grouped", "hidden": [8], "image_size": 64}
            (run / "config.json").write_text(json.dumps({**config, "target_scale": scale}))
            image = run / "rgb.png"
            Image.effect_noise((640, 480), 64).convert("RGB").save(image)
            Image.new("RGB", (320, 240)).save(run / "small.png")

            self.assertEqual(crop_plate(Image.open(image)).size, (448, 448))
            batch = _transform(model, 64)(Image.open(image).convert("RGB")).unsqueeze(0)
            self.assertEqual(batch.shape, (1, 3, 64, 64))
            with torch.no_grad():
                expected = model(batch)[0] * torch.tensor(scale)
            estimate = predict_image(run, image)
            for value, reference in zip(estimate, expected.tolist(), strict=True):
                self.assertAlmostEqual(value, reference, places=4)

            self.assertEqual(main(["predict", "--run", directory, "missing.png"]), 2)
            with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(main(["predict", "--run", directory, str(run / "small.png")]), 2)
            self.assertIn("needs a 640x480 overhead image", stderr.getvalue())


@unittest.skipUnless(importlib.util.find_spec("timm"), "training extra not installed")
class FamilyTest(unittest.TestCase):
    def test_every_backbone_belongs_to_exactly_one_family(self) -> None:
        from nutrition5k.models.families import BACKBONES, FAMILIES, FAMILY

        self.assertEqual(sum(len(family) for family in FAMILIES.values()), len(BACKBONES))
        self.assertEqual(set(FAMILY), set(BACKBONES))

    def test_every_non_mobilenet_backbone_freezes_all_but_its_last_stage(self) -> None:
        import torch

        from nutrition5k.models.families import FAMILIES
        from nutrition5k.models.nutrition_net import NutritionNet

        images = torch.zeros(1, 3, 224, 224)
        for family, backbones in FAMILIES.items():
            if family == "mobilenet":  # covered by the MobileNet tests
                continue
            for backbone in backbones:
                with self.subTest(backbone=backbone):
                    model = NutritionNet(backbone, "grouped", hidden=(), pretrained=False).eval()
                    model.freeze_backbone(1)
                    self.assertEqual(model(images).shape, (1, 5))
                    stages = [getattr(model.backbone, name, None) for name in ("blocks", "stages", "layers")]
                    stages = next(stage for stage in stages if stage is not None)
                    self.assertFalse(any(p.requires_grad for p in stages[0].parameters()))
                    self.assertTrue(all(p.requires_grad for p in stages[-1].parameters()))
                    stem = next(
                        getattr(model.backbone, name)
                        for name in ("patch_embed", "stem", "conv_stem")
                        if hasattr(model.backbone, name)
                    )
                    self.assertFalse(any(p.requires_grad for p in stem.parameters()))

    def test_backbone_lr_is_in_the_run_name_only_when_changed(self) -> None:
        from nutrition5k.training.regression import TrainConfig

        default = TrainConfig(backbone="deit_t").run_name("full")
        changed = TrainConfig(backbone="deit_t", backbone_lr=3e-5).run_name("full")
        self.assertEqual(default, "deit_t-ft_all-single-h512-224-full-s0")
        self.assertEqual(changed, "deit_t-ft_all-single-h512-224-blr3e-05-full-s0")

    def test_head_options_add_a_suffix_only_when_changed(self) -> None:
        from nutrition5k.training.heads import HeadConfig
        from nutrition5k.training.regression import TrainConfig

        changed = TrainConfig(backbone="deit_t", head_width=0, pooling="mean", augment="d4")
        self.assertEqual(changed.run_name("full"), "deit_t-ft_all-single-h512-224-hw0-mean-d4-full-s0")
        head = HeadConfig(backbone="v3", heads="grouped", hidden=(1024, 1024))
        self.assertEqual(head.run_name("full"), "v3-frozen-grouped-h1024x1024-hw256-flip-full-s0")
        cosine = TrainConfig(backbone="deit_t", unfreeze=6, pooling="cls+mean", augment="d4", schedule="cosine")
        self.assertEqual(cosine.run_name("full"), "deit_t-ft_6-single-h512-224-cls+mean-d4-cosine-full-s0")
        head = HeadConfig(backbone="deit_t", pooling="cls+mean", augment="d4", schedule="cosine")
        self.assertEqual(head.run_name("full"), "deit_t-frozen-single-h512-hw256-cls+mean-d4-cosine-full-s0")

    def test_cosine_schedule_reaches_zero_and_resumes(self) -> None:
        import torch

        from nutrition5k.training.regression import lr_scheduler

        def optimizer():
            weight = torch.nn.Parameter(torch.zeros(1))
            return torch.optim.AdamW([{"params": [weight], "lr": 1e-3}, {"params": [], "lr": 1e-4}])

        first = optimizer()
        scheduler = lr_scheduler(first, "cosine", 10)
        rates = []
        for _ in range(10):
            rates.append([group["lr"] for group in first.param_groups])
            first.step()
            scheduler.step()
        self.assertEqual(rates[0], [1e-3, 1e-4])  # the first epoch uses the initial lr of each group
        self.assertTrue(all(a[0] > b[0] for a, b in zip(rates, rates[1:])))
        self.assertAlmostEqual(first.param_groups[0]["lr"], 0.0)

        resumed = optimizer()  # as after a restart from last.pt at epoch 5
        state = lr_scheduler(optimizer(), "cosine", 10)
        for _ in range(5):
            state.optimizer.step()
            state.step()
        again = lr_scheduler(resumed, "cosine", 10)
        again.load_state_dict(state.state_dict())
        resumed.load_state_dict(state.optimizer.state_dict())
        self.assertAlmostEqual(resumed.param_groups[0]["lr"], rates[5][0])

        constant = optimizer()
        scheduler = lr_scheduler(constant, "constant", 10)
        for _ in range(10):
            constant.step()
            scheduler.step()
        self.assertEqual([group["lr"] for group in constant.param_groups], [1e-3, 1e-4])

    def test_every_backbone_has_no_dropout_or_drop_path(self) -> None:
        import torch

        from nutrition5k.models.families import BACKBONES
        from nutrition5k.models.nutrition_net import NutritionNet

        for backbone in BACKBONES:
            with self.subTest(backbone=backbone):
                model = NutritionNet(backbone, pretrained=False)
                for module in model.modules():
                    self.assertFalse(getattr(module, "drop_prob", 0))  # timm DropPath
                    if isinstance(module, torch.nn.Dropout):
                        self.assertEqual(module.p, 0)

    def test_linear_heads_and_vit_pooling(self) -> None:
        import torch

        from nutrition5k.models.nutrition_net import NutritionNet, RegressionHead

        single, grouped = RegressionHead(8, "single", (), 0), RegressionHead(8, "grouped", (), 0)
        count = lambda head: sum(p.numel() for p in head.parameters())
        self.assertEqual(count(single), count(grouped))  # a linear head is the same however it is split
        self.assertEqual(grouped(torch.zeros(2, 8)).shape, (2, 5))

        images = torch.rand(2, 3, 224, 224)
        default = NutritionNet("deit_t", pretrained=False).eval()
        cls = NutritionNet("deit_t", pretrained=False, pooling="cls").eval()
        cls.load_state_dict(default.state_dict())
        both = NutritionNet("deit_t", pretrained=False, pooling="cls+mean").eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(default.features(images), cls.features(images), atol=1e-6))
            self.assertEqual(both.features(images).shape, (2, 384))
            self.assertEqual(both(images).shape, (2, 5))
        with self.assertRaises(ValueError):
            NutritionNet("v3", pretrained=False, pooling="mean")

    def test_dihedral_gives_eight_distinct_symmetries(self) -> None:
        from nutrition5k.training.regression import AUGMENT_VARIANTS, dihedral

        image = Image.effect_noise((16, 16), 64)
        variants = {dihedral(image, variant).tobytes() for variant in range(8)}
        self.assertEqual(len(variants), 8)
        self.assertEqual(dihedral(image, 0).tobytes(), image.tobytes())
        flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertEqual(dihedral(image, AUGMENT_VARIANTS["flip"][1]).tobytes(), flipped.tobytes())

    def test_train_requires_preprocess(self) -> None:
        dataset = SimpleNamespace(excluded=frozenset())
        with (
            patch("nutrition5k.cli.load_dataset", return_value=dataset),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            self.assertEqual(main(["train"]), 2)
        self.assertIn("run `nutrition5k preprocess` first", stderr.getvalue())

    def test_fixed_size_families_reject_other_image_sizes(self) -> None:
        for backbone, family in (("swin_t", "hierarchical"), ("deit_t", "plain_vit")):
            with self.subTest(backbone=backbone):
                with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    self.assertEqual(main(["train", "--backbone", backbone, "--image-size", "256"]), 2)
                self.assertIn(f"{family} backbones run at 224 px", stderr.getvalue())


class VLMTest(unittest.TestCase):
    def test_parse_answer_reads_the_last_complete_json_object(self) -> None:
        from nutrition5k.vlm import parse_answer

        answer = '{"mass_g": 210, "calories_kcal": 350.5, "fat_g": 12, "carbohydrate_g": 40, "protein_g": 18}'
        self.assertEqual(parse_answer(f"Estimate:\n```json\n{answer}\n```"), (210, 350.5, 12, 40, 18))
        self.assertEqual(parse_answer('{"mass_g": 1} then ' + answer), (210, 350.5, 12, 40, 18))
        self.assertIsNone(parse_answer('{"mass_g": 210, "calories_kcal": 350}'))  # missing targets
        self.assertIsNone(parse_answer(answer.replace("210", "-5")))  # negative
        self.assertIsNone(parse_answer(answer.replace("210", '"about 200"')))
        self.assertIsNone(parse_answer(None))

    def test_plate_jpeg_crops_frames_and_keeps_square_images(self) -> None:
        from nutrition5k.vlm import plate_jpeg

        with tempfile.TemporaryDirectory() as folder:
            frame, square = Path(folder) / "frame.png", Path(folder) / "square.jpg"
            Image.new("RGB", (640, 480), "red").save(frame)
            Image.new("RGB", (448, 448), "blue").save(square)
            for path, size in ((frame, 448), (square, 448), (square, 224)):
                with Image.open(io.BytesIO(base64.b64decode(plate_jpeg(path, size)))) as image:
                    self.assertEqual(image.size, (size, size))


class FakeHub:
    """Stands in for the ``qai_hub`` module: records the submitted jobs and answers like AI Hub."""

    __version__ = "fake"
    QuantizeDtype = {"INT8": "int8", "INT16": "int16"}

    def __init__(self) -> None:
        self.jobs, self.datasets, self.failing = {}, {}, None  # failing: the options of the jobs that fail

    def Client(self):
        return self

    def Device(self, name):
        return name

    def upload_model(self, path, name=None):
        return SimpleNamespace(model_id="model-1")

    def get_model(self, model_id):
        return model_id

    def upload_dataset(self, data, name=None):
        self.datasets[name] = data
        return self.get_dataset(name)

    def get_dataset(self, dataset_id):
        return SimpleNamespace(dataset_id=dataset_id, is_expired=lambda: False)

    def get_job(self, job_id):
        return self.jobs[job_id]

    def _submit(self, kind, options, inputs=None, **details):
        import numpy

        job = SimpleNamespace(job_id=f"job-{len(self.jobs)}", url="https://hub/job", kind=kind, options=options, **details)
        job.wait = lambda: SimpleNamespace(success=options != self.failing, message="no such layer")
        job.get_target_model = lambda: SimpleNamespace(file_size=2_000_000)
        job.download_profile = lambda: {
            "execution_summary": {
                "estimated_inference_time": 4000, "all_inference_times": [5000, 4000, 4200],
                "inference_memory_peak_range": (1_000_000, 3_000_000), "first_load_time": 90_000, "warm_load_time": 30_000,
            },
            "execution_detail": [{"compute_unit": "NPU"}, {"compute_unit": "NPU"}, {"compute_unit": "CPU"}],
        }
        # Every output is 1, so each prediction equals the target scale.
        count = len(self.datasets[inputs.dataset_id]["image"]) if inputs else 0
        job.download_output_data = lambda: {"output_0": [numpy.ones((1, 5), numpy.float32)] * count}
        self.jobs[job.job_id] = job
        return job

    def submit_compile_job(self, model, device, name=None, options=""):
        return self._submit("compile", options)

    def submit_quantize_job(self, model, calibration_data, weights_dtype, activations_dtype, name=None, options=""):
        return self._submit("quantize", options, dtypes=(weights_dtype, activations_dtype), calibration=calibration_data)

    def submit_inference_job(self, model, device, inputs=None, name=None, options="", profile=True):
        return self._submit("inference", options, inputs, profile=profile)


@unittest.skipUnless(
    importlib.util.find_spec("timm") and importlib.util.find_spec("onnxruntime"), "edge extra not installed"
)
class EdgeTest(unittest.TestCase):
    def setUp(self) -> None:
        """A 32/8 pilot with noise images and an untrained v4s run at 64 px, scored with PyTorch."""
        import json

        import torch

        from nutrition5k.models.nutrition_net import NutritionNet
        from nutrition5k.training.regression import DishImages, _transform, splits

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        _make_dataset(root / "data")
        for split in ("train", "test"):
            for dish_id in (root / "data" / f"dish_ids/splits/depth_{split}_ids.txt").read_text().split():
                folder = root / "data" / "imagery/realsense_overhead" / dish_id
                folder.mkdir(parents=True)
                Image.effect_noise((640, 480), 64).convert("RGB").save(folder / "rgb.png")
        self.dataset = load_dataset(root / "data")
        self.run_folder = root / "run-s0"
        self.run_folder.mkdir()
        self.scale = [100.0, 200.0, 10.0, 20.0, 30.0]
        model = NutritionNet("v4s", "single", hidden=(8,), pretrained=False).eval()
        torch.save(model.state_dict(), self.run_folder / "best.pt")
        config = {"backbone": "v4s", "heads": "single", "hidden": [8], "image_size": 64, "dataset_mode": "pilot",
                  "validation_fraction": 0.1, "target_scale": self.scale}
        (self.run_folder / "config.json").write_text(json.dumps(config))
        _, self.validation, self.test, _ = splits(self.dataset, 0.1)
        for suffix, records in (("_val", self.validation), ("", self.test)):
            images = DishImages(records, _transform(model, 64), self.scale)
            with torch.no_grad():
                outputs = torch.stack([model(images[index][0][None])[0] for index in range(len(records))])
            predictions = {r.dish_id: tuple(row.tolist()) for r, row in zip(records, outputs * torch.tensor(self.scale))}
            evaluation = evaluate_predictions(records, predictions)
            (self.run_folder / f"evaluation{suffix}.json").write_text(json.dumps(evaluation))
        self.output_root = root / "edge"

    def test_export_reproduces_the_pytorch_scores(self) -> None:
        import json

        from nutrition5k.edge import plate_array, run_export

        folder = run_export(self.dataset, self.run_folder, self.output_root)
        export = json.loads((folder / "export.json").read_text())
        self.assertEqual(export["input"]["shape"], [1, 3, 64, 64])
        for split in ("val", "test"):
            self.assertAlmostEqual(export["mean_pmae"][split]["onnx"], export["mean_pmae"][split]["pytorch"], places=2)
        image = plate_array(self.test[0].image, 64)
        self.assertEqual((image.shape, str(image.dtype)), ((1, 3, 64, 64), "float32"))
        self.assertTrue(0 <= image.min() and image.max() <= 1)

    def test_tta_uses_the_8_symmetries_and_keeps_the_plain_score(self) -> None:
        import json

        import numpy as np

        from nutrition5k.edge import d4_views, run_tta

        image = np.random.default_rng(0).random((1, 3, 5, 5), dtype=np.float32)
        views = d4_views(image)
        self.assertEqual(len({view.tobytes() for view in views}), 8)
        np.testing.assert_array_equal(views[0], image)
        folder = run_tta(self.dataset, self.run_folder, self.output_root)
        export = json.loads((folder / "export.json").read_text())
        tta = json.loads((folder / "tta.json").read_text())["mean_pmae"]
        for split in ("val", "test"):
            self.assertAlmostEqual(tta[split]["plain"], export["mean_pmae"][split]["onnx"], places=6)
        self.assertTrue((folder / "predictions_tta.csv").is_file())

    def test_hub_chain_shares_jobs_and_collects_results(self) -> None:
        import json
        import sys

        from nutrition5k.edge import EdgeConfig, run_edge

        hub = FakeHub()
        with patch.dict(sys.modules, {"qai_hub": hub}):
            config = EdgeConfig("int8", "tflite", "Some Phone (Family)", "npu", accuracy=True, calibration=20)
            output = run_edge(self.dataset, self.run_folder, config, wait=False, output_root=self.output_root)
            self.assertFalse((output / "summary.json").exists())  # only submitted
            kinds = [(job.kind, job.options) for job in hub.jobs.values()]
            self.assertEqual(kinds, [
                ("compile", "--target_runtime onnx"), ("quantize", ""), ("compile", "--target_runtime tflite"),
                ("inference", "--compute_unit npu"), ("inference", "--compute_unit npu"), ("inference", "--compute_unit npu"),
            ])
            self.assertEqual(hub.jobs["job-1"].dtypes, ("int8", "int8"))
            self.assertEqual(len(hub.datasets["nutrition5k-pilot-calibration-64-n20"]["image"]), 20)
            self.assertEqual([job.profile for job in hub.jobs.values() if job.kind == "inference"], [True, False, False])

            output = run_edge(self.dataset, self.run_folder, config, output_root=self.output_root)  # collects
            self.assertEqual(len(hub.jobs), 6)
            self.assertEqual(output.relative_to(self.output_root).parts[2:], ("int8-n20-tflite", "some-phone-family-npu"))
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual((summary["latency_ms"], summary["latency_median_ms"], summary["model_MB"]), (4.0, 4.2, 2.0))
            self.assertEqual((summary["memory_peak_MB"], summary["layers"]), ([1.0, 3.0], {"NPU": 2, "CPU": 1}))
            evaluation = json.loads((output / "evaluation.json").read_text())
            self.assertEqual(evaluation["test_count"], len(self.test))
            mass = [record.total_mass for record in self.test]  # every prediction is the scale, 100 g
            self.assertAlmostEqual(evaluation["metrics"]["total_mass"]["mae"], sum(abs(m - 100) for m in mass) / len(mass))

            # Another compute unit of the same variant reuses its three jobs and adds one profile.
            run_edge(self.dataset, self.run_folder, EdgeConfig("int8", "tflite", "Some Phone (Family)", "cpu", calibration=20),
                     output_root=self.output_root)
            self.assertEqual(len(hub.jobs), 7)
            self.assertEqual(hub.jobs["job-6"].options, "--compute_unit cpu")

            # The results table: the exported float model first, then both measurements against it.
            from nutrition5k.results import load_edge

            table = load_edge("pilot", self.output_root.parent)
            self.assertEqual(list(table["runtime"]), ["onnx", "tflite", "tflite"])
            self.assertEqual(list(table["unit"]), ["cpu", "cpu", "npu"])
            measured = table.iloc[2]
            self.assertAlmostEqual(measured["npu_pct"], 200 / 3)
            self.assertAlmostEqual(measured["val_delta"], measured["val_mean_pmae"] - table.iloc[0]["val_mean_pmae"])
            self.assertEqual(measured["memory_MB"], 3.0)

            # fp16 weights are a compile option; a failed job is reported and forgotten.
            hub.failing = "--target_runtime tflite --quantize_weight_type float16"
            with self.assertRaisesRegex(Nutrition5kError, "compile/fp16-tflite: no such layer"):
                run_edge(self.dataset, self.run_folder, EdgeConfig("fp16", device="Some Phone (Family)"), output_root=self.output_root)
            jobs = json.loads((output.parent.parent / "jobs.json").read_text())
            self.assertNotIn("compile/fp16-tflite", jobs)
            self.assertIn("compile/int8-n20-tflite", jobs)
            with self.assertRaisesRegex(Nutrition5kError, "w8a16 is not available for tflite"):
                run_edge(self.dataset, self.run_folder, EdgeConfig("w8a16"), output_root=self.output_root)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(importlib.util.find_spec("timm"), "training extra not installed")
class TrainingExtrasTest(unittest.TestCase):
    def test_height_grid_turns_like_the_image(self) -> None:
        import numpy as np
        import torch

        from nutrition5k.training.extras import dihedral_grid
        from nutrition5k.training.regression import dihedral

        grid = np.arange(16, dtype=np.uint8).reshape(4, 4) * 10
        for variant in range(8):
            expected = np.asarray(dihedral(Image.fromarray(grid), variant))
            turned = dihedral_grid(torch.tensor(grid[None]), torch.tensor([variant]))[0].numpy()
            np.testing.assert_array_equal(turned, expected, err_msg=f"variant {variant}")

    def test_height_grid_measures_height_above_the_table_and_masks_holes(self) -> None:
        import numpy as np

        from nutrition5k.training.extras import height_grid

        depth = np.full((480, 640), 0.40, dtype=np.float32)
        depth[0:64, 146:146 + 64] = 0.35  # first cell of the 7 × 7 grid over the crop: 5 cm of food
        depth[64:128, 146:146 + 64] = 0  # second row, first cell: no depth
        heights, valid = height_grid(depth, 7)
        self.assertAlmostEqual(float(heights[0, 0]), 5.0, places=3)
        self.assertFalse(valid[1, 0])
        self.assertTrue(valid[0, 1])
        self.assertAlmostEqual(float(heights[3, 3]), 0.0, places=5)

    def test_default_runs_keep_their_names_and_extras_add_suffixes(self) -> None:
        from nutrition5k.training.regression import TrainConfig

        recipe = TrainConfig(backbone="v2", augment="d4", schedule="cosine", seed=0)
        self.assertEqual(recipe.run_name("full"), "v2-ft_all-single-h512-224-d4-cosine-full-s0")
        self.assertFalse(recipe.uses_extras)
        cases = {
            "-kdfeat": dict(distill="features", teacher="run"),
            "-kdfeat0.5": dict(distill="features", teacher="run", distill_weight=0.5),
            "-kdoof": dict(distill="oof", teacher="oof.csv"),
            "-ing": dict(ingredient_weight=1.0),
            "-depth": dict(depth_weight=1.0),
            "-ing-depth": dict(ingredient_weight=1.0, depth_weight=1.0),
            "-fold2of5": dict(fold=2),
        }
        for suffix, changes in cases.items():
            config = TrainConfig(backbone="v2", augment="d4", schedule="cosine", **changes)
            self.assertEqual(config.run_name("full"), f"v2-ft_all-single-h512-224-d4-cosine{suffix}-full-s0")
            self.assertTrue(config.uses_extras)

    def test_forward_parts_matches_forward_for_a_cnn_and_a_vit(self) -> None:
        import torch

        from nutrition5k.models.nutrition_net import NutritionNet

        for backbone, pooling, size, shape in (("v2", None, 64, (2, 1280, 2, 2)),
                                               ("dinov2_s", "cls+mean", 224, (2, 384, 16, 16))):
            model = NutritionNet(backbone, pooling=pooling, pretrained=False).eval()
            images = torch.rand(2, 3, size, size)
            with torch.no_grad():
                outputs, pooled, spatial = model.forward_parts(images)
                self.assertTrue(torch.allclose(outputs, model(images), atol=1e-5))
                self.assertTrue(torch.allclose(pooled, model.features(images), atol=1e-5))
            self.assertEqual(pooled.shape, (2, model.feature_size))
            self.assertEqual(tuple(spatial.shape), shape)

    def test_folds_split_the_train_dishes_by_scan_group(self) -> None:
        from nutrition5k.training.extras import fold_split

        records = [DishRecord(f"dish_{index}", 1, 1, 1, 1, 1) for index in range(50)]
        groups = {f"dish_{index}": f"group_{index // 3}" for index in range(50)}
        held = [fold_split(records, 5, fold, groups)[1] for fold in range(5)]
        ids = [record.dish_id for fold in held for record in fold]
        self.assertEqual(sorted(ids), sorted(record.dish_id for record in records))
        for fold in held:
            fold_groups = {groups[record.dish_id] for record in fold}
            other = {groups[record.dish_id] for other in held if other is not fold for record in other}
            self.assertFalse(fold_groups & other)
        train, left_out = fold_split(records, 5, 0, groups)
        self.assertEqual(len(train) + len(left_out), len(records))


class UnifiedTest(unittest.TestCase):
    def test_square_images_are_not_cropped_again_and_frames_are(self) -> None:
        from nutrition5k.training.regression import crop_plate

        self.assertEqual(crop_plate(Image.new("RGB", (480, 480))).size, (480, 480))
        self.assertEqual(crop_plate(Image.new("RGB", (640, 480))).size, (448, 448))

    def test_fixed_validation_is_used_as_given(self) -> None:
        from nutrition5k.dataset import Dataset
        from nutrition5k.training.regression import splits

        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "a.png"
            Image.new("RGB", (448, 448)).save(image)
            train = tuple(DishRecord(f"omni_{i}", 1, 1, 1, 1, 1, image=image) for i in range(20))
            validation = (DishRecord("dish_1", 1, 1, 1, 1, 1, image=image),)
            dataset = Dataset(Path(temporary), "pilot", train, (), validation=validation)
            kept_train, kept_validation, _, _ = splits(dataset, 0.1)
            self.assertEqual(kept_train, train)
            self.assertEqual(kept_validation, validation)

    def test_records_with_views_draw_one_and_others_use_their_image(self) -> None:
        from nutrition5k.training.regression import record_image

        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for index, size in enumerate((10, 20, 30)):
                paths.append(Path(temporary) / f"{index}.png")
                Image.new("RGB", (size, size)).save(paths[-1])
            plain = DishRecord("dish_1", 1, 1, 1, 1, 1, image=paths[0])
            self.assertEqual(record_image(plain).size, (10, 10))
            viewed = DishRecord("omni_1", 1, 1, 1, 1, 1, image=paths[1], views=(paths[1], paths[2]))
            sizes = {record_image(viewed).size for _ in range(40)}
            self.assertEqual(sizes, {(20, 20), (30, 30)})

    def test_omni_split_converts_kilojoules_and_reorders_the_targets(self) -> None:
        from nutrition5k.unified import _omni_split

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.txt"
            path.write_text("2\t106.8\t418.4\t10.0\t15.0\t6.0\n")
            mass, kcal, fat, carb, protein = _omni_split(path)["2"]
            self.assertEqual((mass, fat, carb, protein), (106.8, 15.0, 6.0, 10.0))
            self.assertAlmostEqual(kcal, 100.0)

    def test_nvreal_train_photos_repeat_in_train_and_validation_stays_out(self) -> None:
        from nutrition5k.unified import NVREAL_REPEAT, load_external, load_unified

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            header = "source,sample_id,split,group,image,views,total_mass,total_calories,total_fat,total_carb,total_protein"
            rows = ["nutrition5k,dish_1,train,g1,a.png,,1,1,1,1,1", "nutrition5k,dish_2,validation,g2,b.png,,1,1,1,1,1",
                    "omni,omni_1,train,r1,c.jpg,,1,1,1,1,1",
                    "nvreal,nvreal_dish_1_a,test,nvreal_dish_1,d.jpg,,1,1,1,1,1",
                    "nvreal,nvreal_dish_2_b,test,nvreal_dish_2,e.jpg,,1,1,1,1,1"]
            (root / "manifest.csv").write_text("\n".join([header, *rows]) + "\n")
            (root / "nvreal_split.csv").write_text("file_name,category\ndish_1_a.jpg,Train\ndish_2_b.jpg,Val\n")
            plain = load_unified(root)
            mixed = load_unified(root, nvreal=True)
            self.assertEqual([r.dish_id for r in plain.train], ["dish_1", "omni_1"])
            self.assertEqual([r.dish_id for r in mixed.train], ["dish_1", "omni_1", *["nvreal_dish_1_a"] * NVREAL_REPEAT])
            self.assertEqual([r.dish_id for r in load_external("nvreal_validation", root)], ["nvreal_dish_2_b"])
            self.assertEqual(len(load_external("nvreal_test", root)), 2)


@unittest.skipUnless(importlib.util.find_spec("timm"), "training extra not installed")
class FederatedTests(unittest.TestCase):
    def test_lora_starts_as_the_base_layer_and_folds_into_it(self) -> None:
        import torch

        from nutrition5k.federated import LoRA

        torch.manual_seed(0)
        for base, x in ((torch.nn.Linear(6, 4), torch.randn(3, 6)),
                        (torch.nn.Conv2d(6, 4, 1), torch.randn(3, 6, 5, 5))):
            lora = LoRA(base, rank=2, alpha=2)
            self.assertTrue(torch.allclose(lora(x), base(x)))
            torch.nn.init.normal_(lora.lora_b)
            self.assertFalse(torch.allclose(lora(x), base(x)))
            self.assertTrue(torch.allclose(lora(x), lora.merged()(x), atol=1e-5))
            self.assertFalse(base.weight.requires_grad)

    def test_lora_refuses_strided_or_grouped_convolutions(self) -> None:
        import torch

        from nutrition5k.federated import LoRA

        for conv in (torch.nn.Conv2d(4, 4, 3), torch.nn.Conv2d(4, 4, 1, groups=2), torch.nn.Conv2d(4, 4, 1, stride=2)):
            with self.assertRaises(ValueError):
                LoRA(conv)

    def test_users_get_whole_dishes(self) -> None:
        import torch

        from nutrition5k.federated import Part, users

        groups = [f"dish_{i // 3}" for i in range(30)]  # 10 dishes, 3 photos each
        part = Part([f"p{i}" for i in range(30)], torch.zeros(30, 2, dtype=torch.long), torch.zeros(30, 5), groups)
        dealt = users(part, 4)
        self.assertEqual(sorted(i for u in dealt for i in u.ids), sorted(part.ids))
        owners = [{g for g in u.groups} for u in dealt]
        self.assertTrue(all(not (a & b) for i, a in enumerate(owners) for b in owners[i + 1:]))
        self.assertEqual(sorted(len(o) for o in owners), [2, 2, 3, 3])

    def test_batch_images_without_training_is_the_normalised_first_view(self) -> None:
        import torch

        from nutrition5k.federated import MEAN, STD, batch_images

        images = torch.randint(0, 256, (3, 3, 8, 8), dtype=torch.uint8)
        rows = torch.tensor([[2, 2], [0, 1]])
        expected = (images[[2, 0]].float() / 255 - MEAN) / STD
        self.assertTrue(torch.allclose(batch_images(images, rows, train=False), expected))
        self.assertEqual(batch_images(images, rows, train=True).shape, (2, 3, 8, 8))

    def test_server_updates(self) -> None:
        import torch

        from nutrition5k.federated import Client, FedConfig, quantize, server_update

        torch.manual_seed(0)
        deltas = [{"w": torch.randn(4, 3)} for _ in range(3)]
        weights = [10.0, 20.0, 30.0]
        clients = [Client(f"c{i}", None, 1) for i in range(3)]
        for client in clients:
            client.steps = 5
        mean = sum(w / 60 * d["w"] for d, w in zip(deltas, weights))
        step = lambda method, server=None, **kw: server_update(FedConfig(method=method, **kw), deltas, weights, clients,
                                                                {} if server is None else server)["w"]
        self.assertTrue(torch.allclose(step("fedavg"), mean))
        self.assertTrue(torch.allclose(step("fednova"), mean))  # equal local steps: FedNova is FedAvg
        server = {}
        step("fedavgm", server, server_lr=0.1)
        self.assertTrue(torch.allclose(step("fedavgm", server, server_lr=0.1), 0.1 * 1.9 * mean))
        norms = [float(d["w"].norm()) for d in deltas]
        clip = sorted(norms)[1]
        clipped = sum(d["w"] * min(1, clip / n) for d, n in zip(deltas, norms)) / 3  # equal weights
        self.assertTrue(torch.allclose(step("dp", noise=0.0), clipped, atol=1e-6))
        x = torch.randn(100)
        self.assertLessEqual(float((quantize(x, 8) - x).abs().max()), float(x.abs().max()) / 254 + 1e-7)


class MemoriaTest(unittest.TestCase):
    def test_error_sources_attributes_the_error_to_the_dish_when_every_model_agrees(self) -> None:
        import pandas as pd

        from nutrition5k.memoria import error_sources
        from nutrition5k.results import TARGETS

        true = pd.DataFrame({target: [100.0, 200.0, 300.0] for target in TARGETS}, index=["a", "b", "c"])
        wrong = true + pd.DataFrame({target: [0.0, 10.0, 60.0] for target in TARGETS}, index=true.index)
        shares = error_sources({"small": [wrong, wrong], "large": [wrong, wrong]}, true)

        self.assertAlmostEqual(shares.loc["masa", "plato"], 100.0)
        self.assertAlmostEqual(shares.loc["masa", ["plato × modelo", "semilla", "modelo"]].sum(), 0.0)

    def test_useful_levels_counts_the_steps_under_the_central_values(self) -> None:
        import pandas as pd

        from nutrition5k.memoria import useful_levels

        # Range 0-255 in 255 steps of 1: a central 99 % of width 51 spans 51 levels; 257 times more with 16 bits.
        tensors = pd.DataFrame({"min": [0.0], "max": [255.0], "p0.5": [100.0], "p99.5": [151.0]})

        self.assertAlmostEqual(useful_levels(tensors)[0], 51.0)
        self.assertAlmostEqual(useful_levels(tensors, bits=16)[0], 51.0 * 257)

    def test_dataset_separation_tells_apart_features_that_do_not_overlap(self) -> None:
        import numpy as np

        from nutrition5k.memoria import DATASETS, dataset_separation

        random = np.random.default_rng(0)
        samples = {f"{source}_features": random.normal(10 * index, 1, size=(40, 8))
                   for index, source in enumerate(DATASETS)}
        accuracy, distance = dataset_separation(samples)

        self.assertEqual(accuracy, 1.0)
        self.assertGreater(distance.iloc[0, 2], distance.iloc[0, 1])



class ExplorationTest(unittest.TestCase):
    def test_food_share_counts_the_coloured_pixels_on_the_white_plate_only(self) -> None:
        import numpy as np
        from PIL import Image, ImageDraw

        from nutrition5k.exploration import SIZE, coloured, food_share, white_region

        photo = Image.new("RGB", (SIZE, SIZE), (20, 20, 25))  # dark table
        draw = ImageDraw.Draw(photo)
        draw.ellipse((40, 40, 184, 184), fill=(240, 240, 240))  # white plate
        draw.rectangle((100, 100, 131, 131), fill=(200, 40, 30))  # 32 × 32 px of red food
        hsv = np.asarray(photo.convert("HSV"), dtype=np.float32) / 255
        region = white_region(hsv)

        self.assertTrue(coloured(hsv)[0, 0])  # the table is dark, so only the plate region keeps it out
        self.assertFalse(region[0, 0])
        self.assertAlmostEqual(food_share(hsv, region), 32 * 32 / SIZE ** 2, delta=0.001)

    def test_ks_is_zero_for_equal_samples_and_one_for_samples_that_do_not_overlap(self) -> None:
        from nutrition5k.exploration import ks

        self.assertEqual(ks([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(ks([1, 2, 3], [10, 11]), 1.0)
