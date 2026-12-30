"""Train the diabetic retinopathy classifier on APTOS 2019.

    python train.py              full training
    python train.py --smoke      one quick pass on a few images, saves nothing
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from tf_keras import layers

from retina import (IMG_SIZE, METRICS_PATH, MODEL_PATH, NUM_CLASSES,
                    load_image, to_model_input)

TRAIN_DIR = "dataset/train"
CSV_PATH = "dataset/train.csv"
CACHE_PATH = f"dataset/cache_{IMG_SIZE}.npz"
BATCH_SIZE = 16
HEAD_EPOCHS = 6
FINE_TUNE_EPOCHS = 20
SEED = 42


def image_path(image_id):
    return os.path.join(TRAIN_DIR, image_id + ".png")


def file_hash(image_id):
    with open(image_path(image_id), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_labels():
    """Read the labels, dropping duplicate images so none leaks across splits."""
    df = pd.read_csv(CSV_PATH)
    with ThreadPoolExecutor(8) as pool:
        df["hash"] = list(pool.map(file_hash, df["id_code"]))
    grades_per_image = df.groupby("hash")["diagnosis"].transform("nunique")
    conflicting = int((grades_per_image > 1).sum())
    clean = df[grades_per_image == 1].drop_duplicates("hash").reset_index(drop=True)
    print(f"{len(df)} labelled images, {len(clean)} kept "
          f"({conflicting} had conflicting grades, "
          f"{len(df) - conflicting - len(clean)} were extra copies)")
    return clean


def load_images(ids):
    """Decode and crop every image once, then reuse the cache."""
    if os.path.exists(CACHE_PATH):
        cache = np.load(CACHE_PATH)
        if list(cache["ids"]) == list(ids):
            return cache["images"]
    print("Preparing images (first run only)...")
    with ThreadPoolExecutor(6) as pool:
        images = np.stack(list(pool.map(lambda i: load_image(image_path(i)), ids)))
    np.savez(CACHE_PATH, ids=np.array(ids), images=images)
    return images


def augment(image, label, weight):
    image = tf.cast(image, tf.float32)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, tf.random.uniform([], 0, 4, dtype=tf.int32))
    image = tf.image.random_brightness(image, max_delta=25.0)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    return tf.clip_by_value(image, 0.0, 255.0), label, weight


def scale(image, label, weight):
    return keras.applications.densenet.preprocess_input(tf.cast(image, tf.float32)), label, weight


def make_dataset(images, labels, weights=None, training=False):
    if weights is None:
        weights = np.ones(len(labels), dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((images, labels, weights))
    if training:
        ds = ds.shuffle(len(labels), seed=SEED).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.map(scale, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(2)


def build_model():
    base = keras.applications.DenseNet121(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # training=False keeps batch-norm statistics fixed, also while fine-tuning
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


class KeepBestKappa(keras.callbacks.Callback):
    """Keep the weights with the best validation kappa across both phases."""

    def __init__(self, val_ds, y_val, save=True, patience=6):
        super().__init__()
        self.val_ds, self.y_val, self.save, self.patience = val_ds, y_val, save, patience
        self.best, self.best_weights, self.waited = -1.0, None, 0

    def on_train_begin(self, logs=None):
        self.waited = 0

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.val_ds, verbose=0).argmax(axis=1)
        kappa = cohen_kappa_score(self.y_val, pred, weights="quadratic")
        acc = accuracy_score(self.y_val, pred)
        improved = kappa > self.best
        if improved:
            self.best, self.best_weights, self.waited = kappa, self.model.get_weights(), 0
            if self.save:
                self.model.save(MODEL_PATH, include_optimizer=False)
        else:
            self.waited += 1
            if self.waited >= self.patience:
                self.model.stop_training = True
        print(f"epoch {epoch + 1}: loss {logs['loss']:.4f}  val accuracy {acc:.4f}  "
              f"val kappa {kappa:.4f}{'  * best' if improved else ''}", flush=True)


def fit(model, train_ds, epochs, lr, callbacks):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy")
    model.fit(train_ds, epochs=epochs, callbacks=callbacks, verbose=0)


def evaluate(model, images, labels):
    probs = model.predict(make_dataset(images, labels), verbose=0)
    pred = probs.argmax(axis=1)
    report = classification_report(labels, pred, labels=range(NUM_CLASSES),
                                   output_dict=True, zero_division=0)
    truth, flagged = labels >= 2, pred >= 2  # grade 2+ needs referral
    return {
        "test_images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "quadratic_kappa": float(cohen_kappa_score(labels, pred, weights="quadratic")),
        "majority_baseline": float(np.bincount(labels).max() / len(labels)),
        "referable_sensitivity": float((truth & flagged).sum() / max(truth.sum(), 1)),
        "referable_specificity": float((~truth & ~flagged).sum() / max((~truth).sum(), 1)),
        "per_grade": [
            {"grade": g,
             "precision": report[str(g)]["precision"],
             "recall": report[str(g)]["recall"],
             "f1": report[str(g)]["f1-score"],
             "support": int(report[str(g)]["support"])}
            for g in range(NUM_CLASSES)
        ],
        "confusion_matrix": confusion_matrix(labels, pred, labels=range(NUM_CLASSES)).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="quick check, saves nothing")
    args = parser.parse_args()
    keras.utils.set_random_seed(SEED)
    started = time.time()

    df = load_labels()
    if args.smoke:
        df = df.groupby("diagnosis").sample(16, random_state=SEED).reset_index(drop=True)
        images = np.stack([load_image(image_path(i)) for i in df["id_code"]])
    else:
        images = load_images(df["id_code"].tolist())
    labels = df["diagnosis"].to_numpy(dtype=np.int32)

    # 70 % train, 15 % validation, 15 % test, same grade mix in each
    train_idx, rest = train_test_split(np.arange(len(df)), test_size=0.3,
                                       stratify=labels, random_state=SEED)
    val_idx, test_idx = train_test_split(rest, test_size=0.5,
                                         stratify=labels[rest], random_state=SEED)
    print(f"train {len(train_idx)} | validation {len(val_idx)} | test {len(test_idx)}")

    # Softened inverse-frequency weights so rare grades are not ignored
    counts = np.bincount(labels[train_idx], minlength=NUM_CLASSES)
    class_weights = np.sqrt(counts.sum() / (NUM_CLASSES * counts))
    sample_weights = class_weights[labels[train_idx]].astype(np.float32)

    train_ds = make_dataset(images[train_idx], labels[train_idx], sample_weights, training=True)
    val_ds = make_dataset(images[val_idx], labels[val_idx])

    os.makedirs("model", exist_ok=True)
    model, base = build_model()
    best = KeepBestKappa(val_ds, labels[val_idx], save=not args.smoke)

    print("Phase 1: training the new top layers", flush=True)
    fit(model, train_ds, 1 if args.smoke else HEAD_EPOCHS, 1e-3, [best])

    print("Phase 2: fine-tuning the whole network", flush=True)
    base.trainable = True
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=3)
    fit(model, train_ds, 1 if args.smoke else FINE_TUNE_EPOCHS, 1e-4, [best, reduce_lr])

    model.set_weights(best.best_weights)
    metrics = evaluate(model, images[test_idx], labels[test_idx])
    metrics.update(architecture="DenseNet121", input_size=IMG_SIZE,
                   train_images=int(len(train_idx)), validation_images=int(len(val_idx)),
                   validation_kappa=float(best.best), trained_on=date.today().isoformat())
    print(json.dumps(metrics, indent=2))
    if not args.smoke:
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f, indent=2)
    print(f"Finished in {(time.time() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
