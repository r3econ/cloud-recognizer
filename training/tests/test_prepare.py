import json

from PIL import Image

from cloudrec.labels import ALL_LABELS, ordered_labels
from cloudrec.prepare import assign_groups, prepare, read_manifest
from helpers import build_raw_tree, noise_image


def test_assign_groups_links_near_duplicates():
    g = assign_groups([0b0, 0b111, 0xFFFF_FFFF_FFFF_FFFF])
    assert g[0] == g[1] != g[2]


def test_assign_groups_is_transitive():
    g = assign_groups([0b0, 0b111111, 0b111111111111])  # a~b (6), b~c (6), a≁c (12)
    assert len(set(g)) == 1


def test_cross_source_duplicates_share_split(tmp_path):
    raw = build_raw_tree(tmp_path / "raw")
    duplicate = noise_image(10_000)
    (raw / "ccsn/CCSN/Cu").mkdir(parents=True, exist_ok=True)
    (raw / "imgw/samples/Cumulus").mkdir(parents=True, exist_ok=True)
    duplicate.save(raw / "ccsn/CCSN/Cu/x.jpg", quality=95)
    duplicate.save(raw / "imgw/samples/Cumulus/y.jpg", quality=95)
    rows = prepare(raw, tmp_path / "out")
    a, b = [r for r in rows if r.path.endswith(("ccsn_x.jpg", "imgw_y.jpg"))]
    assert a.label == b.label == "cumulus"
    assert a.group == b.group and a.split == b.split


def test_every_label_in_every_split(tmp_path):
    rows = prepare(build_raw_tree(tmp_path / "raw"), tmp_path / "out")
    for split in ("train", "val", "test"):
        assert {r.label for r in rows if r.split == split} == set(ALL_LABELS)


def test_prepare_converts_and_skips_bad_images(tmp_path):
    folder = tmp_path / "raw/imgw/samples/Cumulus"
    folder.mkdir(parents=True)
    noise_image(1).convert("CMYK").save(folder / "cmyk.jpg")
    noise_image(2).convert("L").save(folder / "gray.png")
    noise_image(3).convert("RGBA").save(folder / "alpha.png")
    noise_image(4).save(tmp_path / "full.jpg")
    (folder / "truncated.jpg").write_bytes((tmp_path / "full.jpg").read_bytes()[:100])
    (folder / "notes.txt").write_text("not an image")
    rows = prepare(tmp_path / "raw", tmp_path / "out")
    report = json.loads((tmp_path / "out/prepare_report.json").read_text())
    assert len([r for r in rows if r.label == "cumulus"]) == 3
    assert [s["file"].endswith("truncated.jpg") for s in report["skipped"]] == [True]
    for r in rows:
        assert Image.open(tmp_path / "out" / r.path).mode == "RGB"


def test_prepare_resizes_to_max_320(tmp_path):
    folder = tmp_path / "raw/imgw/samples/Stratus"
    folder.mkdir(parents=True)
    noise_image(5, size=(1000, 800)).save(folder / "big.jpg")
    noise_image(6, size=(200, 100)).save(folder / "small.jpg")
    rows = prepare(tmp_path / "raw", tmp_path / "out")
    sizes = {r.path.rsplit("_", 1)[-1]: Image.open(tmp_path / "out" / r.path).size for r in rows}
    assert sizes == {"big.jpg": (400, 320), "small.jpg": (200, 100)}


def test_labels_follow_present_classes(tmp_path):
    rows = prepare(build_raw_tree(tmp_path / "raw"), tmp_path / "out", use_ccsn=False)
    assert "contrail" not in {r.label for r in rows}
    assert {r.source for r in rows} == {"imgw", "openimages"}
    # without CCSN only clear_sky and not_sky remain in this synthetic tree
    assert ordered_labels({r.label for r in rows}) == ["clear_sky", "not_sky"]


def test_extra_labelled_folders_are_included(tmp_path):
    raw = tmp_path / "raw"
    (raw / "extra/cumulus").mkdir(parents=True)
    (raw / "extra/fog").mkdir(parents=True)
    noise_image(7).save(raw / "extra/cumulus/a.jpg")
    noise_image(8).save(raw / "extra/fog/b.jpg")
    rows = prepare(raw, tmp_path / "out")
    report = json.loads((tmp_path / "out/prepare_report.json").read_text())
    assert any(r.source == "extra" and r.label == "cumulus" for r in rows)
    assert any("fog" in s["file"] and "unknown label" in s["reason"] for s in report["skipped"])


def test_prepare_ignores_macos_metadata(tmp_path):
    raw = tmp_path / "raw"
    (raw / "ccsn/CCSN/Cu").mkdir(parents=True)
    (raw / "ccsn/__MACOSX/CCSN/Cu").mkdir(parents=True)
    noise_image(9).save(raw / "ccsn/CCSN/Cu/a.jpg")
    (raw / "ccsn/__MACOSX/CCSN/Cu/._a.jpg").write_bytes(b"\x00\x05\x16\x07 resource fork")
    (raw / "ccsn/CCSN/Cu/._b.jpg").write_bytes(b"\x00\x05\x16\x07 resource fork")
    rows = prepare(raw, tmp_path / "out")
    report = json.loads((tmp_path / "out/prepare_report.json").read_text())
    assert [r.path for r in rows] == ["images/cumulus/ccsn_a.jpg"]
    assert report["skipped"] == []


def test_prepare_is_deterministic(tmp_path):
    raw = build_raw_tree(tmp_path / "raw")
    prepare(raw, tmp_path / "a")
    prepare(raw, tmp_path / "b")
    assert (tmp_path / "a/manifest.csv").read_bytes() == (tmp_path / "b/manifest.csv").read_bytes()


def test_manifest_round_trip(tmp_path):
    rows = prepare(build_raw_tree(tmp_path / "raw", per_label=2), tmp_path / "out")
    assert read_manifest(tmp_path / "out/manifest.csv") == rows
