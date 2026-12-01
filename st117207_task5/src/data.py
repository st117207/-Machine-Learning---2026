# -*- coding: utf-8 -*-
"""Загрузка, аудит и подготовка набора UCR Wafer.

Формат .ts (UCR archive): заголовок с метаданными, затем строки вида
``x_1,x_2,...,x_152:<label>`` (в train разделитель метки может быть ``:`` или
``,``). Метки UCR: -1 — нормальная пластина, +1 — аномальная.

ВАЖНО. Каждый ряд отдельно нормирован по своим точкам (среднее≈0, СКО≈1), но
средние по точкам разных отсчётов различаются: у ряда есть небольшой постоянный
сдвиг (DC-уровень датчика). Если подавать в свёрточную сеть сырые значения,
после слоёв с неотрицательными весами этот сдвиг маскирует редкие вспышки
аномалий. Поэтому ``fit_scaler`` оценивает среднее по точкам только по
обучающей части и вычитает его.
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np

from config import (CLASS_NAMES, N_CLASSES, RANDOM_STATE, RAW_DIR,
                    SERIES_LENGTH, TEST_TS, TRAIN_TS, ZENODO_FILES)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(verify: bool = True) -> None:
    """Проверяет наличие файлов, при отсутствии скачивает с Zenodo."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, info in ZENODO_FILES.items():
        path = RAW_DIR / name
        if not path.exists() or path.stat().st_size != info["size"]:
            print(f"Скачивание {info['url']}")
            urllib.request.urlretrieve(info["url"], path)
        if verify:
            got = _md5(path)
            if got != info["md5"]:
                raise ValueError(f"MD5 файла {name} не совпал: {got}")
    print(f"Данные UCR Wafer в {RAW_DIR}")


def _parse_ts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    X: list[list[float]] = []
    y: list[int] = []
    in_data = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s == "@data":
                in_data = True
                continue
            if not in_data or not s or s.startswith("#"):
                continue
            parts = [t for t in re.split(r"[,:]", s) if t != ""]
            X.append([float(v) for v in parts[:-1]])
            label = int(float(parts[-1]))
            y.append(0 if label < 0 else 1)
    return (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64))


def load_data() -> dict:
    """Возвращает train/test: матрицы (n, 152) и метки 0/1."""
    ensure_data()
    Xtr, ytr = _parse_ts(TRAIN_TS)
    Xte, yte = _parse_ts(TEST_TS)
    if Xtr.shape[1] != SERIES_LENGTH or Xte.shape[1] != SERIES_LENGTH:
        raise ValueError(f"Ожидалось {SERIES_LENGTH} отсчётов, "
                         f"получено {Xtr.shape[1]} и {Xte.shape[1]}")
    if not np.isfinite(Xtr).all() or not np.isfinite(Xte).all():
        raise ValueError("В рядах есть нечисловые значения")
    return {"X_train": Xtr, "y_train": ytr, "X_test": Xte, "y_test": yte}


def audit(data: dict) -> dict:
    """Аудит набора: размеры, баланс классов, масштабы, дубликаты."""
    Xtr, ytr = data["X_train"], data["y_train"]
    Xte, yte = data["X_test"], data["y_test"]
    cnt_tr = np.bincount(ytr, minlength=N_CLASSES)
    cnt_te = np.bincount(yte, minlength=N_CLASSES)
    # дубликаты ищем по хешу строки (с точностью до float32)
    def _dups(X):
        h = [hash(x.tobytes()) for x in X]
        return len(h) - len(set(h))
    return {
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "series_length": int(Xtr.shape[1]),
        "n_classes": N_CLASSES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "train_abnormal": int(cnt_tr[1]), "train_normal": int(cnt_tr[0]),
        "test_abnormal": int(cnt_te[1]), "test_normal": int(cnt_te[0]),
        "train_abnormal_share": float(cnt_tr[1] / len(ytr)),
        "test_abnormal_share": float(cnt_te[1] / len(yte)),
        "train_majority_accuracy": float(cnt_tr.max() / len(ytr)),
        "test_majority_accuracy": float(cnt_te.max() / len(yte)),
        "missing_values": int(np.isnan(Xtr).sum() + np.isnan(Xte).sum()),
        "train_min": float(Xtr.min()), "train_max": float(Xtr.max()),
        "test_min": float(Xte.min()), "test_max": float(Xte.max()),
        "train_mean": float(Xtr.mean()), "train_std": float(Xtr.std()),
        "test_mean": float(Xte.mean()), "test_std": float(Xte.std()),
        "train_duplicates": int(_dups(Xtr)),
        "test_duplicates": int(_dups(Xte)),
        "train_total_size_mb": float(
            (TRAIN_TS.stat().st_size if TRAIN_TS.exists() else 0) / 2**20),
        "test_total_size_mb": float(
            (TEST_TS.stat().st_size if TEST_TS.exists() else 0) / 2**20),
    }


# ---------------------------------------------------------------------------
# Нормировка внутри обучающей части
# ---------------------------------------------------------------------------
# Сигнал уже нормирован по каждой пластине (СКО по точкам≈1 у каждого ряда),
# но средние по точкам разных отсчётов неодинаковы: ряд имеет небольшой
# постоянный сдвиг (DC-уровень датчика). Этот сдвиг оценивается только по
# обучающей части и вычитается из train и test. Глобальный масштаб (std=1)
# не меняется: |x| — уже интерпретируемая величина.
def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, float]:
    mu = X.mean(axis=0)
    sd = float(X.std() + 1e-8)
    return mu, sd


def apply_scaler(X: np.ndarray, mu: np.ndarray, sd: float) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------------------
# Разбиение обучения на «обучение внутри» и «подбор порога»
# ---------------------------------------------------------------------------
def inner_split(y: np.ndarray, n_folds: int = 5,
                seed: int = RANDOM_STATE) -> list[tuple[np.ndarray, np.ndarray]]:
    """Стратифицированные фолды для выбора порога out-of-fold внутри train.

    Тестовая выборка не участвует. Возвращает список (train_idx, val_idx).
    """
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % n_folds].append(j)
    folds = [np.sort(np.asarray(f)) for f in folds]
    out = []
    for k in range(n_folds):
        va = folds[k]
        tr = np.sort(np.concatenate([folds[j] for j in range(n_folds) if j != k]))
        out.append((tr, va))
    return out


# ---------------------------------------------------------------------------
# Физически мотивированные агрегаты сигнала (вход контрольной линейной модели)
# ---------------------------------------------------------------------------
AGGREGATE_NAMES = [
    "mean", "std", "rms", "min", "max", "ptp",
    "skew", "kurt", "deriv_energy", "deriv_max", "zero_cross",
    "trend_slope", "energy", "crest_factor",
]


def aggregate_matrix(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Простые агрегаты ряда (безмоментные к сдвигу и масштабу показатели)."""
    n, L = X.shape
    t = np.arange(L, dtype=np.float64)
    t = (t - t.mean()) / t.std()
    feats = np.empty((n, len(AGGREGATE_NAMES)), dtype=np.float64)
    for i in range(n):
        x = X[i].astype(np.float64)
        mu, sd = x.mean(), x.std() + 1e-8
        d = np.diff(x)
        z = (x - mu) / sd
        slope = float(np.mean(z * t))          # нормированный линейный тренд
        rms = float(np.sqrt(np.mean(z ** 2)))
        peak = float(np.max(np.abs(z)))
        feats[i] = [
            mu, sd, float(np.sqrt(np.mean(x ** 2))), float(x.min()),
            float(x.max()), float(np.ptp(x)),
            float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0),
            float(np.sum(d ** 2)), float(np.max(np.abs(d))),
            float(np.mean(np.abs(np.diff(np.signbit(x).astype(int))))),
            slope, float(np.sum(z ** 2)), peak / (rms + 1e-8),
        ]
    return feats.astype(np.float32), list(AGGREGATE_NAMES)


def physics_matrix(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Физически осмысленные показатели «отклонения от нормы» ряда.

    Каждый датчик откалиброван так, что нормальный процесс даёт нормированный
    сигнал (среднее≈0, СКО≈1 по точкам). Аномальная пластина — это редкая сильная
    вспышка: |x| заметно превышает типичный уровень. Поэтому строятся простые
    показатели «какая доля сигнала выходит за полосу |x|>a»:
      hit(1.25), hit(1.5), hit(2); а также mean|x|, max|x|, std|x|, 95-й
    процентиль, положение и высота пика, длина самой длинной серии |x|>2.
    Эти величины — прямой прообраз того, что видит оператор на графике
    сигнала, и не зависят от знака сигнала.
    """
    n, L = X.shape
    levels = [1.25, 1.5, 2.0]
    names = ["mean_abs", "max_abs", "argmax_norm", "std_abs", "q95_abs"]
    names += [f"hit_{str(lv).replace('.', '')}" for lv in levels]
    names += ["run_max_2", "bursts_2", "burst_height_2", "top3_mean_abs"]
    feats = np.empty((n, len(names)), dtype=np.float64)
    for i in range(n):
        x = X[i].astype(np.float64)
        a = np.abs(x)
        hit = [float(np.mean(a > lv)) for lv in levels]
        over = a > 2.0
        # длиннейшая серия и число вспышек (переходов 0→1)
        runs = np.diff(np.concatenate([[0], over.astype(int), [0]]))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        run_max = int(np.max(ends - starts)) if len(starts) else 0
        bursts = int(len(starts))
        height = float(np.mean([a[s:e].max() for s, e in zip(starts, ends)])) \
            if bursts else 0.0
        top3 = float(np.mean(np.sort(a)[-3:]))
        feats[i] = [float(a.mean()), float(a.max()),
                    float(np.argmax(a)) / (L - 1), float(a.std()),
                    float(np.percentile(a, 95))] + hit + [
                    float(run_max), float(bursts), height, top3]
    return feats.astype(np.float32), names
