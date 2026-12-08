import hashlib
import io
import json

import cv2
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from rxsentinel.pipelines.segmentation import main
from rxsentinel.vision import segmentation_comparison
from rxsentinel.vision.evaluation import EvaluationManifest, run_evaluation
from rxsentinel.vision.segmentation import SegmentationConfig, process_segmented_photo
from rxsentinel.vision.single import evaluate_mask, process_photo


def encode(rgb, exif=None):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG", **({"exif": exif} if exif else {}))
    return stream.getvalue()


def scene(*, objects=1, padding=False):
    y, x = np.mgrid[:400, :600]
    gradient = np.clip(35 + x * 0.22 + y * 0.08, 0, 255).astype(np.uint8)
    rgb = np.repeat(gradient[:, :, None], 3, axis=2)
    mask = np.zeros((400, 600), np.uint8)
    for center in [(300, 200)] if objects == 1 else [(150, 200), (450, 200)][:objects]:
        cv2.ellipse(mask, center, (80, 55), 20, 0, 360, 255, -1)
    rgb[mask > 0] = (230, 200, 170)
    if padding:
        rgb = np.pad(rgb, ((60, 60), (40, 40), (0, 0)))
        mask = np.pad(mask, ((60, 60), (40, 40)))
    return rgb, mask


def dataset(root):
    root.mkdir()
    cases = []
    for case_id, count, kind in [("object", 1, "positive"), ("empty", 0, "negative")]:
        rgb, mask = scene(objects=count)
        image, annotation = f"{case_id}.png", f"{case_id}-mask.png"
        (root / image).write_bytes(encode(rgb))
        (root / annotation).write_bytes(encode(mask))
        cases.append(
            {
                "case_id": case_id,
                "kind": kind,
                "image": image,
                "annotation": annotation,
                "input_sha256": hashlib.sha256((root / image).read_bytes()).hexdigest(),
                "annotation_sha256": hashlib.sha256((root / annotation).read_bytes()).hexdigest(),
                "capture_session": f"synthetic-{case_id}",
                "conditions": ["synthetic-gradient"],
            }
        )
    manifest = EvaluationManifest(
        dataset_id="Synthetic segmentation fixture; no medication",
        scope="synthetic",
        partition="validation",
        annotator="Synthetic fixture generator",
        annotation_basis="Known geometric fixture masks, not real pill data",
        cases=cases,
    )
    path = root / "manifest.json"
    path.write_text(manifest.model_dump_json(indent=2))
    return path


@pytest.mark.parametrize("padding", [False, True])
def test_nonuniform_background_can_be_processed_without_annotation_input(padding):
    rgb, truth = scene(padding=padding)
    source = encode(rgb)
    baseline, _ = process_photo(source)
    assert baseline.status == "rejected"
    expected = "object_too_large" if padding else "background_not_uniform"
    assert expected in baseline.rejection_reasons
    report, artifacts = process_segmented_photo(source)
    evaluate_mask(report, artifacts, encode(truth), scope="synthetic")
    assert report.status == "processed"
    assert report.annotation_evaluation["mask_iou"] > 0.95
    assert report.annotation_evaluation["crop_completeness"] == 1
    left, top, right, bottom = report.crop_box
    np.testing.assert_array_equal(artifacts["crop_original"], rgb[top:bottom, left:right])
    assert artifacts["full_mask"].shape == truth.shape
    assert report.segmentation_parameters["seed"] == 17
    assert not report.medication_identification_available


def test_high_resolution_and_exif_masks_map_back_to_original_oriented_pixels():
    rgb, truth = scene(padding=True)
    rgb = np.array(Image.fromarray(rgb).resize((2040, 1560)))
    truth = np.array(Image.fromarray(truth).resize((2040, 1560), Image.Resampling.NEAREST))
    exif = Image.Exif()
    exif[274] = 6
    report, artifacts = process_segmented_photo(encode(rgb, exif))
    oriented = np.rot90(rgb, k=3)
    evaluate_mask(report, artifacts, encode(np.rot90(truth, k=3)), scope="synthetic")
    assert report.status == "processed"
    assert max(report.analysis_dimensions) == 640
    assert report.annotation_evaluation["mask_iou"] > 0.95
    assert report.annotation_evaluation["crop_completeness"] == 1
    left, top, right, bottom = report.crop_box
    np.testing.assert_array_equal(artifacts["crop_original"], oriented[top:bottom, left:right])


@pytest.mark.parametrize("case", ["empty", "multiple", "low_contrast", "clipped", "all_black"])
def test_missing_or_ambiguous_boundaries_produce_no_accepted_crop(case):
    rgb, _ = scene(objects=0 if case == "empty" else 2 if case == "multiple" else 1)
    if case == "low_contrast":
        rgb[:] = 80
        cv2.circle(rgb, (300, 200), 70, (82, 82, 82), -1)
    elif case == "clipped":
        rgb, _ = scene(objects=0)
        cv2.circle(rgb, (0, 200), 70, (230, 200, 170), -1)
    elif case == "all_black":
        rgb[:] = 0
    report, artifacts = process_segmented_photo(encode(rgb))
    assert report.status == "rejected"
    assert report.rejection_reasons
    assert report.crop_box is None and "crop_original" not in artifacts
    if case == "multiple":
        assert report.candidate_count == 2
        assert "ambiguous_object_boundaries" in report.rejection_reasons


def test_candidate_and_refinement_budgets_fail_closed(monkeypatch):
    rgb, _ = scene(objects=2)
    report, _ = process_segmented_photo(encode(rgb), config=SegmentationConfig(max_candidates=1))
    assert "candidate_budget_exceeded" in report.rejection_reasons
    rgb, _ = scene()

    def fail(*args):
        raise cv2.error("Synthetic refinement failure")

    monkeypatch.setattr(cv2, "grabCut", fail)
    report, artifacts = process_segmented_photo(encode(rgb))
    assert "foreground_refinement_failed" in report.rejection_reasons
    assert "full_mask" not in artifacts


def test_deterministic_mask_and_versioned_configuration():
    rgb, _ = scene()
    source = encode(rgb)
    first, a = process_segmented_photo(source)
    second, b = process_segmented_photo(source)
    np.testing.assert_array_equal(a["full_mask"], b["full_mask"])
    assert first.config_sha256 == second.config_sha256
    changed, _ = process_segmented_photo(source, config=SegmentationConfig(seed=18))
    assert changed.config_sha256 != first.config_sha256


@pytest.mark.parametrize(
    "config",
    [
        {"canny_low": 100, "canny_high": 90},
        {"grabcut_iterations": 6},
        {"analysis_size": 1600},
        {"max_candidates": 0},
        {"seed": True},
        {"min_circularity": float("nan")},
        {"annotation": "mask.png"},
    ],
)
def test_invalid_or_annotation_bearing_configuration_is_refused(config):
    with pytest.raises(ValidationError):
        SegmentationConfig.model_validate(config)


def test_paired_metrics_include_rejections_and_timing(tmp_path):
    path = dataset(tmp_path / "fixtures")
    output = tmp_path / "comparison"
    result = segmentation_comparison.compare_segmentation(path, output)
    old, new = [result["methods"][k]["metrics"] for k in ("contour", "edge-grabcut")]
    assert old["positive_localized_count"] == 0
    assert new["positive_localized_count"] == 1
    assert old["positive_count"] == new["positive_count"] == 1
    assert old["negative_count"] == new["negative_count"] == 1
    assert new["negative_false_detection_count"] == 0
    assert new["mean_processing_ms"] > 0 and new["p95_processing_ms"] > 0
    assert not result["m3_exit_gate_satisfied"]
    assert (output / "manifest.json").read_bytes() == path.read_bytes()
    assert (output / "edge-grabcut/object/crop_original.png").exists()
    with pytest.raises(ValueError, match="already exists"):
        segmentation_comparison.compare_segmentation(path, output)


def test_round_nonpill_distractor_is_counted_as_false_detection(tmp_path):
    path = dataset(tmp_path / "fixtures")
    manifest = json.loads(path.read_text())
    case = manifest["cases"][0]
    case["kind"] = "negative"
    mask = path.parent / case["annotation"]
    mask.write_bytes(encode(np.zeros((400, 600), np.uint8)))
    case["annotation_sha256"] = hashlib.sha256(mask.read_bytes()).hexdigest()
    manifest["cases"] = [case]
    path.write_text(json.dumps(manifest))
    result = segmentation_comparison.compare_segmentation(path, tmp_path / "comparison")
    assert result["methods"]["edge-grabcut"]["metrics"]["negative_false_detection_count"] == 1
    assert result["methods"]["edge-grabcut"]["metrics"]["positive_localization_recall"] is None


def test_changing_ground_truth_changes_scores_but_not_predictions(tmp_path):
    path = dataset(tmp_path / "fixtures")
    segmentation_comparison.compare_segmentation(path, tmp_path / "first")
    manifest = json.loads(path.read_text())
    case = manifest["cases"][0]
    mask = np.zeros((400, 600), np.uint8)
    mask[20:50, 20:50] = 255
    (path.parent / case["annotation"]).write_bytes(encode(mask))
    case["annotation_sha256"] = hashlib.sha256(
        (path.parent / case["annotation"]).read_bytes()
    ).hexdigest()
    path.write_text(json.dumps(manifest))
    result = segmentation_comparison.compare_segmentation(path, tmp_path / "second")
    for name in ("full_mask.png", "crop_original.png", "image_derived_seeds.png"):
        assert (tmp_path / "first/edge-grabcut/object" / name).read_bytes() == (
            tmp_path / "second/edge-grabcut/object" / name
        ).read_bytes()
    assert result["methods"]["edge-grabcut"]["metrics"]["positive_wrong_crop_count"] == 1
    assert result["methods"]["edge-grabcut"]["metrics"]["positive_localized_count"] == 0


@pytest.mark.parametrize("change", ["image", "configuration", "manifest"])
def test_mid_comparison_changes_publish_nothing(tmp_path, monkeypatch, change):
    path = dataset(tmp_path / "fixtures")
    config = SegmentationConfig()
    original = segmentation_comparison.run_evaluation

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if "processor" in kwargs:
            if change == "image":
                (path.parent / "object.png").write_bytes(b"changed")
            elif change == "configuration":
                config.seed = 18
            else:
                path.write_text(path.read_text() + " ")
        return result

    monkeypatch.setattr(segmentation_comparison, "run_evaluation", mutate)
    output = tmp_path / "comparison"
    with pytest.raises(ValueError):
        segmentation_comparison.compare_segmentation(path, output, config=config)
    assert not output.exists()
    assert not list(tmp_path.glob(".rxsentinel-comparison-*"))


def test_untouched_test_partition_is_not_used_for_experimental_comparison(tmp_path):
    path = dataset(tmp_path / "fixtures")
    value = json.loads(path.read_text())
    value["partition"] = "test"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="validation data"):
        segmentation_comparison.compare_segmentation(path, tmp_path / "comparison")
    assert not (tmp_path / "comparison").exists()


def test_mixed_processor_configuration_is_refused(tmp_path):
    path = dataset(tmp_path / "fixtures")
    count = 0

    def unstable(source, common):
        nonlocal count
        count += 1
        return process_segmented_photo(source, common, SegmentationConfig(seed=count))

    with pytest.raises(ValueError, match="configuration changed"):
        run_evaluation(path, tmp_path / "results", processor=unstable)
    assert not (tmp_path / "results").exists()


def test_cli_process_and_comparison_are_offline_and_preserve_source(tmp_path, monkeypatch, capsys):
    path = dataset(tmp_path / "fixtures")
    monkeypatch.setattr(
        "rxsentinel.pipelines.segmentation.configured_catalog",
        lambda _: pytest.fail("Unverified/synthetic CLI must not open a database"),
    )
    source = path.parent / "object.png"
    before = source.read_bytes()
    monkeypatch.setattr(
        "sys.argv",
        ["segmentation", "process", "--input", str(source), "--output-dir", str(tmp_path / "one")],
    )
    assert main() == 0
    assert (tmp_path / "one/source.png").read_bytes() == before == source.read_bytes()
    monkeypatch.setattr(
        "sys.argv",
        [
            "segmentation",
            "compare",
            "--manifest",
            str(path),
            "--output-dir",
            str(tmp_path / "both"),
        ],
    )
    assert main() == 0
    assert "edge-grabcut-0.1" in capsys.readouterr().out
