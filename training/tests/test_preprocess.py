import numpy as np
import pytest
from PIL import Image

from cloudrec.preprocess import load_upright, mean_brightness, to_model_input


def banded(w, h, outer, inner, axis):
    """Solid `inner` image with `outer` bands covering the overhang on the long axis."""
    img = Image.new("RGB", (w, h), outer)
    if axis == "x":
        band = (w - h) // 2
        img.paste(inner, (band, 0, w - band, h))
    else:
        band = (h - w) // 2
        img.paste(inner, (0, band, w, h - band))
    return img


def test_center_crop_landscape():
    t = to_model_input(banded(300, 200, outer=(255, 0, 0), inner=(0, 255, 0), axis="x"))
    assert t.shape == (224, 224, 3) and t.dtype == np.float32
    assert np.allclose(t, [0, 255, 0], atol=1)


def test_center_crop_portrait():
    t = to_model_input(banded(200, 300, outer=(255, 0, 0), inner=(0, 0, 255), axis="y"))
    assert np.allclose(t, [0, 0, 255], atol=1)


def test_rotation_clockwise_90():
    img = Image.new("RGB", (224, 224), (255, 0, 0))
    img.paste((0, 0, 255), (0, 112, 224, 224))  # top red, bottom blue
    t = to_model_input(img, rotation_degrees_clockwise=90)
    assert np.allclose(t[112, 10], [0, 0, 255], atol=1) and np.allclose(t[112, 213], [255, 0, 0], atol=1)


def test_rotation_180_and_270():
    img = Image.new("RGB", (224, 224), (255, 0, 0))
    img.paste((0, 0, 255), (0, 112, 224, 224))  # top red, bottom blue
    t180 = to_model_input(img, rotation_degrees_clockwise=180)
    assert np.allclose(t180[10, 112], [0, 0, 255], atol=1)
    t270 = to_model_input(img, rotation_degrees_clockwise=270)
    assert np.allclose(t270[112, 10], [255, 0, 0], atol=1) and np.allclose(t270[112, 213], [0, 0, 255], atol=1)


def test_rejects_bad_rotation():
    with pytest.raises(ValueError):
        to_model_input(Image.new("RGB", (10, 10)), rotation_degrees_clockwise=45)


def test_load_upright_applies_exif(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (100, 50)).save(tmp_path / "r.jpg", exif=exif)
    assert load_upright(tmp_path / "r.jpg").size == (50, 100)


def test_grayscale_cmyk_and_alpha_become_rgb(tmp_path):
    for mode, name in [("L", "g.png"), ("RGBA", "a.png"), ("CMYK", "c.jpg")]:
        Image.new(mode, (20, 20)).save(tmp_path / name)
        assert load_upright(tmp_path / name).mode == "RGB"


def test_mean_brightness():
    assert mean_brightness(np.zeros((224, 224, 3), np.float32)) == 0
    assert mean_brightness(np.full((224, 224, 3), 255, np.float32)) == 255
