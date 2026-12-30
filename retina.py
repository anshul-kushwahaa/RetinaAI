"""Shared settings and image preprocessing.

Training (train.py) and serving (app.py) both import this module, so the model
always sees images prepared the same way.
"""
import numpy as np
from PIL import Image, ImageOps
from tf_keras.applications.densenet import preprocess_input

IMG_SIZE = 224
NUM_CLASSES = 5
MODEL_PATH = "model/retina_model.h5"
METRICS_PATH = "model/metrics.json"


def crop_fundus(img):
    """Cut away the black border and pad to a square, keeping the retina round."""
    img = img.convert("RGB")
    mask = img.convert("L").point(lambda p: 255 if p > 10 else 0)
    box = mask.getbbox()
    if box:
        img = img.crop(box)
    return ImageOps.pad(img, (max(img.size),) * 2, color=(0, 0, 0))


def load_image(source):
    """Return an IMG_SIZE x IMG_SIZE uint8 RGB array from a path or file object."""
    with Image.open(source) as img:
        img.draft("RGB", (IMG_SIZE * 3, IMG_SIZE * 3))  # faster JPEG decoding
        img = crop_fundus(ImageOps.exif_transpose(img))
        return np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)


def to_model_input(batch):
    """Scale a batch of uint8 images the way DenseNet121 expects."""
    return preprocess_input(np.array(batch, dtype=np.float32))


def looks_like_fundus(image):
    """Rough screen for photos that are clearly not retina images."""
    r, g, b = (float(image[..., i].mean()) for i in range(3))
    corner = IMG_SIZE // 16
    corners = np.concatenate([
        image[:corner, :corner], image[:corner, -corner:],
        image[-corner:, :corner], image[-corner:, -corner:],
    ])
    return r > g and r > b * 1.2 and float(corners.mean()) < 60
