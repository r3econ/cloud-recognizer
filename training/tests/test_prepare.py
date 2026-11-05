import json
from pathlib import Path

import numpy as np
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


def test_assign_groups_applies_extra_links():
    g = assign_groups([0b0, 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_0000_FFFF_0000], extra_links=[(0, 2)])
    assert g[0] == g[2] != g[1]


def test_imgw_burst_shots_share_group(tmp_path):
    folder = tmp_path / "raw/imgw/samples/Cumulus"
    folder.mkdir(parents=True)
    noise_image(20).save(folder / "090922085225_1.jpg")  # 2022-09-09 08:52:25
    noise_image(21).save(folder / "090922085725_2.jpg")  # 5 minutes later, different picture
    noise_image(22).save(folder / "090922120000_3.jpg")  # hours later
    rows = {r.path.rsplit("_", 1)[-1]: r for r in prepare(tmp_path / "raw", tmp_path / "out")}
    assert rows["1.jpg"].group == rows["2.jpg"].group != rows["3.jpg"].group


def test_similar_ccsn_sequence_neighbours_share_group(tmp_path):
    for code, n in (("Cu", 1), ("Cu", 2), ("Cu", 9), ("St", 1)):
        folder = tmp_path / f"raw/ccsn/CCSN/{code}"
        folder.mkdir(parents=True, exist_ok=True)
        noise_image(40 + n + len(code) * 10 + (code == "St") * 100).save(folder / f"{code}-N{n:03d}.jpg")

    def fake_embed(tensors):  # path order: Cu-N001, Cu-N002, Cu-N009, St-N001; all three Cu look alike
        assert len(tensors) == 4 and tensors[0].shape == (224, 224, 3)
        return np.array([[1, 0, 0], [1, .02, 0], [1, 0, .01], [0, 1, 0]], np.float32)

    rows = {Path(r.path).stem: r for r in prepare(tmp_path / "raw", tmp_path / "out", embed=fake_embed)}
    assert rows["ccsn_Cu-N001"].group == rows["ccsn_Cu-N002"].group  # neighbours and alike
    assert rows["ccsn_Cu-N009"].group != rows["ccsn_Cu-N001"].group  # alike but not a neighbour
    assert rows["ccsn_St-N001"].group != rows["ccsn_Cu-N001"].group


def test_similar_imgw_photos_within_hours_share_group(tmp_path):
    for folder, name, seed in (("Cumulus", "090922085225_1", 50), ("Cumulus", "090922104344_2", 51),
                               ("ClearSky", "090922230000_3", 52)):
        (tmp_path / "raw/imgw/s" / folder).mkdir(parents=True, exist_ok=True)
        noise_image(seed).save(tmp_path / "raw/imgw/s" / folder / f"{name}.jpg")

    def fake_embed(tensors):  # path order: clear_sky/_3, cumulus/_1, cumulus/_2
        return np.array([[0, 1], [1, 0], [1, .02]], np.float32)

    rows = {Path(r.path).stem[-1]: r for r in prepare(tmp_path / "raw", tmp_path / "out", embed=fake_embed)}
    assert rows["1"].group == rows["2"].group != rows["3"].group  # 1 h 51 min apart and alike
