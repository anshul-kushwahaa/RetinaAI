"""RetinaAI web server: serves the interface and the prediction API."""
import base64
import io
import json
import os
import threading

import numpy as np
import tensorflow as tf
import tf_keras as keras
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from retina import (IMG_SIZE, METRICS_PATH, MODEL_PATH, load_image,
                    looks_like_fundus, to_model_input)

ROOT = os.path.dirname(os.path.abspath(__file__))
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_UPLOAD_MB = 15

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

model = None
model_lock = threading.Lock()


def load_model():
    global model
    path = os.path.join(ROOT, MODEL_PATH)
    if os.path.exists(path):
        model = keras.models.load_model(path, compile=False)
        print("Model loaded successfully.")
    else:
        print("Warning: No trained model found. Train the model first using train.py")


def grad_cam(batch, grade):
    """Heat map of the regions that pushed the model towards `grade`."""
    backbone_index = next(i for i, layer in enumerate(model.layers)
                          if isinstance(layer, keras.Model))
    with tf.GradientTape() as tape:
        features = model.layers[backbone_index](batch, training=False)
        tape.watch(features)
        x = features
        for layer in model.layers[backbone_index + 1:]:
            x = layer(x, training=False)
        score = x[:, grade]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def data_url(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def overlay(image, cam):
    """Blend the heat map (blue = low, red = high) over the retina image."""
    cam = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(
        (IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    colors = np.stack([np.clip(1.5 - np.abs(4 * cam - c), 0, 1) for c in (3, 2, 1)], axis=-1)
    alpha = (0.55 * cam)[..., None]
    return np.uint8(image * (1 - alpha) + colors * 255 * alpha)


def error(message, status):
    return jsonify({"error": message}), status


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return error(f"Image is larger than {MAX_UPLOAD_MB} MB.", 413)


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/metrics")
def metrics():
    path = os.path.join(ROOT, METRICS_PATH)
    if not os.path.exists(path):
        return error("No evaluation results yet.", 404)
    with open(path) as f:
        return jsonify(json.load(f))


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return error("Model not loaded. Run train.py first.", 503)

    file = request.files.get("file")
    if file is None or file.filename == "":
        return error("No file uploaded.", 400)
    if file.filename.rsplit(".", 1)[-1].lower() not in ALLOWED_EXTENSIONS:
        return error("Please upload a JPG or PNG image.", 400)

    # The upload is processed in memory and never written to disk.
    try:
        image = load_image(file.stream)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return error("This file is not a readable image.", 400)

    batch = to_model_input(image[None])
    with model_lock:
        probs = model.predict(batch, verbose=0)[0]
        grade = int(np.argmax(probs))
        cam = grad_cam(batch, grade)

    warnings = []
    is_fundus = looks_like_fundus(image)
    if not is_fundus:
        warnings.append("This does not look like a fundus photograph, "
                        "so the result is unlikely to mean anything.")
    if float(probs[grade]) < 0.5:
        warnings.append("The model is unsure about this image. Have it reviewed by a specialist.")

    return jsonify({
        "grade": grade,
        "confidence": float(probs[grade]),
        "all_probabilities": [round(float(p), 4) for p in probs],
        "referable_probability": round(float(probs[2:].sum()), 4),
        "processed_image": data_url(image),
        "heatmap": data_url(overlay(image, cam)),
        "warnings": warnings,
        "is_fundus": is_fundus,
    })


load_model()

if __name__ == "__main__":
    # A PORT variable means a hosting service, which needs all interfaces.
    hosted = "PORT" in os.environ
    app.run(host="0.0.0.0" if hosted else "127.0.0.1",
            port=int(os.environ.get("PORT", 5000)), debug=False)
