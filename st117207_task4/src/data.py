# -*- coding: utf-8 -*-
"""Загрузка, аудит и подготовка данных UCI Gas Sensor Array Drift."""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from config import (ALL_BATCHES, BATCH_DIR, CLASS_NAMES, CLASS_ORDER,
                    FEATURES, N_CLASSES, N_SENSORS, RANDOM_STATE, RAW_DIR,
                    SENSOR_TYPES, TEST_BATCHES, TRAIN_BATCHES, TRAIN_MAX,
                    UCI_SHA256, UCI_URL, VAL_BATCHES, ZIP_PATH)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data() -> None:
    """Распаковывает архив; при его отсутствии скачивает и проверяет SHA-256."""
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    needed = [BATCH_DIR / f"batch{b}.dat" for b in ALL_BATCHES]
    if all(p.exists() for p in needed):
        return
    if not ZIP_PATH.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Скачивание {UCI_URL}")
        urllib.request.urlretrieve(UCI_URL, ZIP_PATH)
    got = _sha256(ZIP_PATH)
    if got != UCI_SHA256:
        raise ValueError(f"SHA-256 архива не совпал: {got}")
    with zipfile.ZipFile(ZIP_PATH) as z:
        for b in ALL_BATCHES:
            name = f"batch{b}.dat"
            z.extract(name, BATCH_DIR)
    print(f"Данные распакованы в {BATCH_DIR}")


def _parse_batch(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = sum(1 for _ in open(path, encoding="utf-8"))
    X = np.empty((n, len(FEATURES)), dtype=np.float32)
    y = np.empty(n, dtype=np.int16)
    conc = np.empty(n, dtype=np.float32)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.split()
            cls, c = parts[0].split(";")
            y[i] = int(cls) - 1
            conc[i] = float(c)
            for p in parts[1:]:
                k, v = p.split(":")
                X[i, int(k) - 1] = float(v)
    return X, y, conc


def load_data() -> dict:
    """Возвращает матрицу X, классы y, номер партии и концентрацию."""
    ensure_data()
    Xs, ys, cs, bs = [], [], [], []
    for b in ALL_BATCHES:
        X, y, c = _parse_batch(BATCH_DIR / f"batch{b}.dat")
        Xs.append(X)
        ys.append(y)
        cs.append(c)
        bs.append(np.full(len(y), b, dtype=np.int16))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    conc = np.concatenate(cs)
    batch = np.concatenate(bs)
    if X.shape != (13910, 128):
        raise ValueError(f"Ожидалось 13910 x 128, получено {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("В признаках есть нечисловые значения")
    return {"X": X, "y": y, "concentration": conc, "batch": batch}


def stratified_cap(y: np.ndarray, idx: np.ndarray, cap: int,
                   seed: int = RANDOM_STATE) -> np.ndarray:
    """Детерминированное стратифицированное ограничение объёма обучения."""
    if len(idx) <= cap:
        return np.sort(idx)
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        take = max(1, int(round(cap * len(ci) / len(idx))))
        out.append(rng.choice(ci, size=min(take, len(ci)), replace=False))
    out = np.sort(np.concatenate(out))
    if len(out) > cap:
        out = np.sort(rng.choice(out, size=cap, replace=False))
    return out


def split_indices(y: np.ndarray, batch: np.ndarray) -> tuple[np.ndarray, ...]:
    tr = np.where(np.isin(batch, TRAIN_BATCHES))[0]
    tr = stratified_cap(y, tr, TRAIN_MAX, RANDOM_STATE)
    va = np.where(np.isin(batch, VAL_BATCHES))[0]
    te = np.where(np.isin(batch, TEST_BATCHES))[0]
    return tr, va, te


def class_counts(y: np.ndarray, batch: np.ndarray) -> dict:
    out = {}
    for b in ALL_BATCHES:
        m = batch == b
        out[b] = {int(c): int(np.sum(y[m] == c)) for c in range(N_CLASSES)}
    return out


def audit(data: dict) -> dict:
    X, y, batch, conc = (data["X"], data["y"], data["batch"],
                         data["concentration"])
    n, p = X.shape
    counts = class_counts(y, batch)
    missing_classes = {b: [int(c) for c, v in counts[b].items() if v == 0]
                       for b in ALL_BATCHES}
    constant = [FEATURES[j] for j in range(p) if np.ptp(X[:, j]) == 0]
    dup = int(pd.DataFrame(X).duplicated().sum())
    return {
        "n": int(n), "n_features": int(p), "n_sensors": N_SENSORS,
        "n_classes": N_CLASSES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "class_counts": {str(b): {str(c): v for c, v in counts[b].items()}
                         for b in ALL_BATCHES},
        "batch_sizes": {str(b): int(np.sum(batch == b)) for b in ALL_BATCHES},
        "missing_classes": {str(b): v for b, v in missing_classes.items()},
        "missing_values": int(np.isnan(X).sum()),
        "duplicates": dup,
        "constant_features": constant,
        "n_constant": len(constant),
        "feature_min": float(np.min(X)),
        "feature_max": float(np.max(X)),
        "feature_abs_median": float(np.median(np.abs(X))),
        "concentration_min": float(conc.min()),
        "concentration_max": float(conc.max()),
    }


def prior_matrix(X: np.ndarray, kind: str = "ratio") -> tuple[np.ndarray, list[str]]:
    """Физически мотивированные безразмерные признаки откликов сенсоров.

    Для каждого сенсора используются инвариантные к мультипликативному дрейфу
    отношения: нормированный отклик absDR, вклад динамики относительно DR,
    отношение нарастания к спаду и отношения разных постоянных сглаживания.
    Вариант ``ratio_amp`` дополнительно сохраняет логарифмы амплитуд.
    """
    n = len(X)
    B = X.reshape(n, N_SENSORS, len(SENSOR_TYPES))
    dr = B[:, :, 0]
    adr = B[:, :, 1]
    emai = B[:, :, 2:5]
    emad = B[:, :, 5:8]
    eps = 1e-6
    scale = np.abs(dr) + eps

    def slog(v):
        return np.sign(v) * np.log1p(np.abs(v))

    feats, names = [], []
    feats.append(slog(adr))
    names += [f"s{s:02d}_absDR" for s in range(1, N_SENSORS + 1)]
    for a, tag in enumerate(("0001", "001", "01")):
        feats.append(slog(emai[:, :, a] / scale))
        names += [f"s{s:02d}_i{tag}_over_DR" for s in range(1, N_SENSORS + 1)]
        feats.append(slog(emad[:, :, a] / scale))
        names += [f"s{s:02d}_d{tag}_over_DR" for s in range(1, N_SENSORS + 1)]
        feats.append(slog(emai[:, :, a] / (np.abs(emad[:, :, a]) + eps)))
        names += [f"s{s:02d}_i{tag}_over_d{tag}" for s in range(1, N_SENSORS + 1)]
    feats.append(slog(emai[:, :, 0] / (np.abs(emai[:, :, 2]) + eps)))
    names += [f"s{s:02d}_i0001_over_i01" for s in range(1, N_SENSORS + 1)]
    feats.append(slog(emad[:, :, 0] / (np.abs(emad[:, :, 2]) + eps)))
    names += [f"s{s:02d}_d0001_over_d01" for s in range(1, N_SENSORS + 1)]

    if kind == "ratio_amp":
        feats += [slog(dr),
                  slog(np.mean(np.abs(emai), axis=2)),
                  slog(np.mean(np.abs(emad), axis=2))]
        names += [f"s{s:02d}_logDR" for s in range(1, N_SENSORS + 1)]
        names += [f"s{s:02d}_logEMAi" for s in range(1, N_SENSORS + 1)]
        names += [f"s{s:02d}_logEMAd" for s in range(1, N_SENSORS + 1)]

    M = np.concatenate(feats, axis=1).astype(np.float32)
    return M, names


def split_sizes(y: np.ndarray, batch: np.ndarray,
                tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> dict:
    return {
        "train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
        "train_batches": TRAIN_BATCHES, "val_batches": VAL_BATCHES,
        "test_batches": TEST_BATCHES,
        "train_classes": {str(c): int(np.sum(y[tr] == c)) for c in range(N_CLASSES)},
        "val_classes": {str(c): int(np.sum(y[va] == c)) for c in range(N_CLASSES)},
        "test_classes": {str(c): int(np.sum(y[te] == c)) for c in range(N_CLASSES)},
    }
