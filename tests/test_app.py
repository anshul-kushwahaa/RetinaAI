import io

import numpy as np
import pytest
from PIL import Image

import app as server
from retina import IMG_SIZE, NUM_CLASSES, crop_fundus, load_image, looks_like_fundus


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def fake_fundus():
    y, x = np.mgrid[:400, :600]
    image = np.zeros((400, 600, 3), dtype=np.uint8)
    image[(x - 300) ** 2 + (y - 200) ** 2 < 180 ** 2] = (170, 80, 30)
    return image


@pytest.fixture
def client():
    return server.app.test_client()


def upload(client, data, name):
    return client.post("/predict", data={"file": (data, name)})


def test_crop_removes_border_and_stays_square():
    assert crop_fundus(Image.fromarray(fake_fundus())).size == (359, 359)


def test_load_image_shape():
    assert load_image(png(fake_fundus())).shape == (IMG_SIZE, IMG_SIZE, 3)


def test_fundus_screen():
    assert looks_like_fundus(load_image(png(fake_fundus())))
    white = np.full((300, 300, 3), 255, dtype=np.uint8)
    assert not looks_like_fundus(load_image(png(white)))


def test_pages_and_assets(client):
    for path in ("/", "/health", "/static/script.js", "/static/style.css"):
        assert client.get(path).status_code == 200


def test_source_files_are_not_served(client):
    assert client.get("/app.py").status_code == 404


def test_bad_uploads_are_rejected(client):
    if server.model is None:
        pytest.skip("no trained model")
    assert client.post("/predict").status_code == 400
    assert upload(client, io.BytesIO(b"hello"), "a.txt").status_code == 400
    assert upload(client, io.BytesIO(b"not an image"), "a.png").status_code == 400


def test_prediction(client):
    if server.model is None:
        pytest.skip("no trained model")
    result = upload(client, png(fake_fundus()), "eye.png").get_json()
    assert 0 <= result["grade"] < NUM_CLASSES
    assert sum(result["all_probabilities"]) == pytest.approx(1, abs=0.01)
    assert result["heatmap"].startswith("data:image/jpeg")
