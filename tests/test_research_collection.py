import json
from pathlib import Path

import numpy as np
import pytest
import rxsentinel.research_collection as research
from PIL import Image, ImageDraw
from pydantic import ValidationError
from rxsentinel.research_collection import (
    CaseReview,
    ResearchReview,
    annotation_mask,
    difference_hash,
    digest,
    export_annotation_review,
    inside,
    near_pairs,
    prepare_mediseg,
)
from rxsentinel.vision.evaluation import EvaluationManifest, prepare_cases


def dataset(root, count=3):
    folder = root / "MEDISEG/32pills/images"
    folder.mkdir(parents=True)
    images, annotations = [], []
    for index in range(count):
        image = Image.new("RGB", (160, 160), (30 + index * 15, 30, 40))
        ImageDraw.Draw(image).ellipse((45, 45, 105, 105), fill=(180, 140, 120))
        image.save(folder / f"pill-{index}.png")
        images.append({"id": index, "file_name": f"pill-{index}.png", "width": 160, "height": 160})
        annotations.append(
            {
                "id": index,
                "image_id": index,
                "category_id": 1,
                "bbox": [45, 45, 60, 60],
                "area": 3600,
                "segmentation": [[45, 45, 105, 45, 105, 105, 45, 105]],
                "iscrowd": 0,
            }
        )
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "HK-00001"}],
    }
    annotation_path = root / "MEDISEG/32pills/annotations.json"
    annotation_path.write_text(json.dumps(coco))
    (root / "MEDISEG/metadata.csv").write_text(
        'id,name\nHK-00001,"<script>Test</script>"\n', encoding="utf-8"
    )
    (root / "MEDISEG/LICENSE").write_text("Synthetic fixture license, not a real product")
    (root / "download-manifest.json").write_text(
        json.dumps({"doi": "10.25383/city.28574786.v2", "license": {"name": "CC BY 4.0"}})
    )
    return coco, annotation_path


def load(path):
    return json.loads(path.read_bytes())


def approve_one(package):
    draft = load(package / "review-draft.json")
    draft["cases"][0].update(
        decision="approve",
        reviewer="Synthetic test reviewer",
        basis="Synthetic annotation contract fixture, not a real medication",
        observed_object_count=1,
        boundary_accurate=True,
    )
    path = package.parent / "review.json"
    path.write_text(json.dumps(draft))
    return path


def test_prepared_package_preserves_originals_and_pending_reviews(tmp_path):
    dataset(tmp_path)
    package = tmp_path / "pilot"
    summary = prepare_mediseg(tmp_path, package)
    assert summary["pilot_case_count"] == 3
    assert summary["pilot_class_count"] == 1
    assert not summary["held_out_test_ready"]
    assert summary["eligible_identification_reference_count"] == 0
    cases = load(package / "cases.json")
    for case in cases:
        assert (package / case["image"]).read_bytes() == (
            tmp_path / case["source_file"]
        ).read_bytes()
        assert case["production_product_link"] is None
        assert not case["capture_session_verified"]
    draft = ResearchReview.model_validate_json((package / "review-draft.json").read_bytes())
    assert all(c.decision == "pending" for c in draft.cases)
    assert draft.package_sha256 == digest((package / "bundle.json").read_bytes())
    manifest = EvaluationManifest.model_validate_json(
        (package / "development-manifest.json").read_bytes()
    )
    assert manifest.scope == "unverified-local"
    assert manifest.partition == "validation"
    assert len({c.capture_session for c in manifest.cases}) == 1
    prepared, _ = prepare_cases(manifest, package)
    assert len(prepared) == 3
    assert "<script>Test" not in (package / "report.html").read_text()


@pytest.mark.parametrize("change", ["duplicate_image", "duplicate_annotation", "missing_category"])
def test_invalid_coco_links_publish_nothing(tmp_path, change):
    coco, path = dataset(tmp_path)
    if change == "duplicate_image":
        coco["images"].append(coco["images"][0])
    elif change == "duplicate_annotation":
        coco["annotations"].append(coco["annotations"][0])
    else:
        coco["annotations"][0]["category_id"] = 999
    path.write_text(json.dumps(coco))
    with pytest.raises(ValueError):
        prepare_mediseg(tmp_path, tmp_path / "pilot")
    assert not (tmp_path / "pilot").exists()


@pytest.mark.parametrize("name", ["../outside.png", "C:/outside.png", "folder\\pill.png"])
def test_path_escape_is_rejected_before_publication(tmp_path, name):
    coco, path = dataset(tmp_path)
    coco["images"][0]["file_name"] = name
    path.write_text(json.dumps(coco))
    with pytest.raises(ValueError):
        prepare_mediseg(tmp_path, tmp_path / "pilot")
    assert not (tmp_path / "pilot").exists()


@pytest.mark.parametrize("change", ["corrupt", "dimensions", "orientation"])
def test_changed_image_geometry_is_rejected(tmp_path, change):
    coco, path = dataset(tmp_path)
    photo = tmp_path / "MEDISEG/32pills/images/pill-0.png"
    if change == "corrupt":
        photo.write_bytes(b"broken")
    elif change == "dimensions":
        coco["images"][0]["width"] = 159
        path.write_text(json.dumps(coco))
    else:
        with Image.open(photo) as image:
            exif = image.getexif()
            exif[274] = 6
            image.save(photo, exif=exif)
    with pytest.raises((ValueError, OSError)):
        prepare_mediseg(tmp_path, tmp_path / "pilot")
    assert not (tmp_path / "pilot").exists()


def test_duplicate_bytes_and_filename_families_are_not_selected_twice(tmp_path):
    coco, path = dataset(tmp_path, 4)
    folder = tmp_path / "MEDISEG/32pills/images"
    (folder / "pill-1.png").write_bytes((folder / "pill-0.png").read_bytes())
    for index in (2, 3):
        old = folder / coco["images"][index]["file_name"]
        name = f"shared.rf.{index}.png"
        old.rename(folder / name)
        coco["images"][index]["file_name"] = name
    path.write_text(json.dumps(coco))
    summary = prepare_mediseg(tmp_path, tmp_path / "pilot")
    assert summary["pilot_case_count"] == 2
    assert summary["exact_duplicate_groups"] == 1
    assert summary["filename_family_groups"] == 1


@pytest.mark.parametrize(
    "polygon",
    [[-2, 0, 50, 0, 50, 50], [0, 0, 200, 0, 200, 50], [1, 1, 2, 2, 3, 3], [0, 0, 2]],
)
def test_invalid_polygons_are_recorded_and_excluded_from_pilot(tmp_path, polygon):
    coco, path = dataset(tmp_path)
    coco["annotations"][0]["segmentation"] = [polygon]
    path.write_text(json.dumps(coco))
    package = tmp_path / "pilot"
    summary = prepare_mediseg(tmp_path, package)
    assert summary["pilot_case_count"] == 2
    assert summary["annotation_issue_counts"]["invalid_polygon"] == 1
    assert load(package / "annotation-checks.json")[0]["issues"] == ["invalid_polygon"]


def test_disconnected_mask_does_not_pass_geometry_screen():
    mask, checks = annotation_mask(
        {
            "segmentation": [[10, 10, 20, 10, 20, 20], [60, 60, 80, 60, 80, 80]],
            "bbox": [10, 10, 70, 70],
            "area": 200,
        },
        100,
        100,
    )
    assert mask.getbbox()
    assert checks["significant_component_count"] == 2
    assert "multiple_mask_components" in checks["issues"]


def test_perceptual_match_is_a_pending_flag_and_does_not_verify_sessions():
    rgb = np.tile(np.arange(16, dtype=np.uint8)[None, :, None], (16, 1, 3))
    hashed = difference_hash(rgb)
    rows = [{"image_id": i, "dhash": hashed} for i in (1, 2)]
    assert near_pairs(rows) == [
        {"image_ids": [1, 2], "hamming_distance": 0, "review_status": "pending"}
    ]
    with pytest.raises(ValueError, match="at most 100"):
        near_pairs(rows * 51)


@pytest.mark.parametrize(
    "fields",
    [
        {"decision": "approve"},
        {"decision": "approve", "reviewer": "Test", "basis": "Test", "observed_object_count": 2},
        {"decision": "reject", "reviewer": "Test", "basis": " "},
        {"decision": "approve", "identity_approved": True},
        {"observed_object_count": True},
        {"boundary_accurate": "true"},
    ],
)
def test_incomplete_and_identity_review_assertions_are_refused(fields):
    with pytest.raises(ValidationError):
        CaseReview(case_id="image-1", **fields)


def test_review_export_retains_unknown_identity_and_only_approved_annotations(tmp_path):
    dataset(tmp_path)
    package, output = tmp_path / "pilot", tmp_path / "reviewed"
    prepare_mediseg(tmp_path, package)
    summary = export_annotation_review(package, approve_one(package), output)
    assert summary["approved_annotation_count"] == 1
    assert summary["pending_annotation_count"] == 2
    assert not summary["identity_approved"]
    assert not summary["held_out_test_ready"]
    manifest = EvaluationManifest.model_validate_json(
        (output / "evaluation-manifest.json").read_bytes()
    )
    assert len(manifest.cases) == 1
    assert manifest.scope == "unverified-local"
    assert len(prepare_cases(manifest, output)[0]) == 1


@pytest.mark.parametrize("change", ["image", "mask", "fingerprint", "missing_case", "all_pending"])
def test_stale_or_incomplete_reviews_publish_nothing(tmp_path, change):
    dataset(tmp_path)
    package, output = tmp_path / "pilot", tmp_path / "reviewed"
    prepare_mediseg(tmp_path, package)
    review_path = approve_one(package)
    review = load(review_path)
    case = load(package / "cases.json")[0]
    if change in ("image", "mask"):
        target = package / case["image" if change == "image" else "annotation"]
        target.write_bytes(b"changed")
    elif change == "fingerprint":
        review["package_sha256"] = "0" * 64
    elif change == "missing_case":
        review["cases"].pop()
    else:
        review["cases"][0]["decision"] = "pending"
    review_path.write_text(json.dumps(review))
    with pytest.raises(ValueError):
        export_annotation_review(package, review_path, output)
    assert not output.exists()


def test_changed_source_during_preparation_leaves_no_partial_package(tmp_path):
    dataset(tmp_path, 1001)

    def mutate(_):
        (tmp_path / "MEDISEG/metadata.csv").write_text("changed")

    with pytest.raises(ValueError, match="metadata/evidence changed"):
        prepare_mediseg(tmp_path, tmp_path / "pilot", progress=mutate)
    assert not (tmp_path / "pilot").exists()
    assert not list(tmp_path.glob(".rxsentinel-research-*"))


def test_existing_output_and_nested_review_output_are_preserved(tmp_path):
    dataset(tmp_path)
    package = tmp_path / "pilot"
    prepare_mediseg(tmp_path, package)
    with pytest.raises(ValueError, match="refusing overwrite"):
        prepare_mediseg(tmp_path, package)
    with pytest.raises(ValueError, match="outside"):
        export_annotation_review(package, approve_one(package), package / "nested")
    with pytest.raises(ValueError):
        inside(tmp_path, str(Path("/outside")))


def test_package_context_changed_during_review_export_is_not_published(tmp_path, monkeypatch):
    dataset(tmp_path)
    package, output = tmp_path / "pilot", tmp_path / "reviewed"
    prepare_mediseg(tmp_path, package)
    review_path = approve_one(package)
    original_manifest = research.evaluation_manifest

    def change_context(cases, label):
        result = original_manifest(cases, label)
        (package / "cases.json").write_text("changed after initial verification")
        return result

    monkeypatch.setattr(research, "evaluation_manifest", change_context)
    with pytest.raises(ValueError, match="changed during review export"):
        export_annotation_review(package, review_path, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".rxsentinel-review-*"))
