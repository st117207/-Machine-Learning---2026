# -*- coding: utf-8 -*-
"""Константы задачи 4 (вариант 21): дрейф отклика массива химических сенсоров.

Набор UCI Gas Sensor Array Drift at Different Concentrations (id 270, DOI
10.24432/C5MK6M): 13 910 измерений, 128 признаков (8 признаков на 16
сенсоров), 6 газов, 10 хронологических партий.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BATCH_DIR = RAW_DIR / "batches"
PROC_DIR = DATA_DIR / "processed"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
TAB_DIR = REPORT_DIR / "tables"

ZIP_PATH = RAW_DIR / "gas_sensor_array_drift.zip"
RESULTS_JSON = PROC_DIR / "results.json"

# Условия задачи
RANDOM_STATE = 42
SEEDS = [42, 43, 44, 45, 46]
N_CLASSES = 6
N_SENSORS = 16

CLASS_NAMES = {
    1: "Этанол",
    2: "Этилен",
    3: "Аммиак",
    4: "Ацетальдегид",
    5: "Ацетон",
    6: "Толуол",
}
CLASS_ORDER = list(CLASS_NAMES)

# Разбиение по партиям: 1--6 обучение, 7--8 валидация, 9--10 тест.
TRAIN_BATCHES = [1, 2, 3, 4, 5, 6]
VAL_BATCHES = [7, 8]
TEST_BATCHES = [9, 10]
ALL_BATCHES = list(range(1, 11))
TRAIN_MAX = 8000

# Порядок признаков внутри блока сенсора в файлах UCI.
SENSOR_TYPES = [
    "DR", "absDR",
    "EMAi0.001", "EMAi0.01", "EMAi0.1",
    "EMAd0.001", "EMAd0.01", "EMAd0.1",
]
FEATURES = [f"s{s:02d}_{t}" for s in range(1, N_SENSORS + 1)
            for t in SENSOR_TYPES]
SENSOR_GROUP = {f: int(f[1:3]) for f in FEATURES}
FEATURE_TYPE = {f: f.split("_", 1)[1] for f in FEATURES}

# Сетки экспериментов
ACTIVATIONS = ["identity", "relu", "tanh"]
DEPTHS = [1, 2, 3, 4]
WIDTHS = [8, 16, 32, 64, 128, 256]
OPTIMIZERS = ["sgd_momentum", "adam", "adamw"]
LRS = [1e-4, 3e-4, 1e-3, 3e-3]
BATCH_SIZES = [32, 64, 128, 256]
WEIGHT_DECAYS = [0.0, 1e-5, 1e-4, 1e-3]

# Базовый конфиг до перебора
BASE_HIDDEN = (64, 64)
BASE_ACTIVATION = "relu"
BASE_OPTIMIZER = "adam"
BASE_LR = 1e-3
BASE_BATCH = 64
BASE_WD = 1e-4

# Официальный архив UCI
UCI_URL = ("https://archive.ics.uci.edu/static/public/270/"
           "gas+sensor+array+drift+dataset+at+different+concentrations.zip")
UCI_SHA256 = ("98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e")
