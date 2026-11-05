import numpy as np
import pytest
from PIL import Image

from cloudrec.preprocess import load_upright, mean_brightness, resize_rgb, to_model_input


@pytest.mark.parametrize("src_size", [(640, 640), (1080, 1080), (300, 300), (150, 150)])
def test_resize_matches_pil_bilinear_within_rounding(src_size):
    """The pinned resampler is PIL BILINEAR's tent filter, kept in float (PIL rounds each pass to uint8)."""
    rng = np.random.default_rng(1)
    image = Image.fromarray(rng.integers(0, 256, (*src_size[::-1], 3), dtype=np.uint8))
    ours = resize_rgb(np.asarray(image), 224)
    pil = np.asarray(image.resize((224, 224), Image.BILINEAR), dtype=np.float32)
    assert ours.dtype == np.float32 and ours.shape == (224, 224, 3)
    assert np.max(np.abs(ours - pil)) <= 1.0


def test_resize_keeps_constant_image_constant():
    out = resize_rgb(np.full((1080, 1080, 3), 77, np.uint8), 224)
    assert np.allclose(out, 77, atol=1e-4)


def test_resize_same_size_is_identity():
    pixels = np.random.default_rng(2).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    assert np.allclose(resize_rgb(pixels, 224), pixels, atol=1e-4)


def test_to_model_input_uses_pinned_resize():
    image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (480, 640, 3), dtype=np.uint8))
    square = np.asarray(image)[:, 80:560]  # crop offset (640 - 480) // 2 = 80
    assert np.allclose(to_model_input(image), resize_rgb(square, 224), atol=1e-6)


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
