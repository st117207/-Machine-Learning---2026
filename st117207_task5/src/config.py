# -*- coding: utf-8 -*-
"""Константы задачи 5 (вариант 23): контроль производства пластин кремния.

Набор UCR Wafer (DOI 10.5281/zenodo.11198387): сигнал одного датчика
производственного процесса при обработке одной пластины одной установкой.
152 отсчёта, два класса — «нормальная» и «аномальная» пластина, выраженный
дисбаланс. Официальный train/test UCR: 1000 / 6164 записи.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
TAB_DIR = REPORT_DIR / "tables"

TRAIN_TS = RAW_DIR / "Wafer_TRAIN.ts"
TEST_TS = RAW_DIR / "Wafer_TEST.ts"
RESULTS_JSON = PROC_DIR / "results.json"
MODELS_DIR = PROC_DIR / "models"

# Официальный источник (Zenodo, часть архива UCR)
ZENODO_RECORD = 11198387
ZENODO_FILES = {
    "Wafer_TRAIN.ts": {
        "url": "https://zenodo.org/api/records/11198387/files/Wafer_TRAIN.ts/content",
        "md5": "02a3160202b18f39bd6c17df5b2247a1",
        "size": 1664391,
    },
    "Wafer_TEST.ts": {
        "url": "https://zenodo.org/api/records/11198387/files/Wafer_TEST.ts/content",
        "md5": "fb5dde761a1e319bc7d1ffff91da9e86",
        "size": 10260055,
    },
}

# Условия задачи
RANDOM_STATE = 42
TRAIN_SEEDS = [42, 43, 44]      # не меньше трёх запусков финала
SERIES_LENGTH = 152
N_CLASSES = 2
# Класс 0 — нормальная пластина, класс 1 — аномальная. Метки UCR: -1 и +1.
CLASS_NAMES = {0: "Нормальная", 1: "Аномальная"}
CLASS_SHORT = {0: "Норм.", 1: "Аном."}

# Бюджет из условий: <=1000 train, <=35 эпох, <=1 ч CPU на конфигурацию.
MAX_EPOCHS = 35
BATCH_SIZE = 64
# Ранняя остановка для финальной модели: 35 эпох — потолок. На этом наборе
# плато наступает быстро, поэтому терпение — 4 эпохи.
PATIENCE = 4
# OOF-фолды внутри train (для выбора порога) — короткий бюджет, чтобы 5 моделей
# уложились в разумное время; порог устойчив на плато.
OOF_EPOCHS = 12
OOF_PATIENCE = 3
CPU_TIME_LIMIT = 60 * 60   # секунд на один запуск обучения

# Архитектура ResNet1D
BASE_CHANNELS = 24         # ширина ствола
N_RES_BLOCKS = 2           # два остаточных блока (как требует вариант)
KERNEL_SIZE = 5
STEM_KERNEL = 7

# Перебор для контроля (одинаковый бюджет)
LR_GRID = [1e-3, 2e-3, 3e-3]
WD_GRID = [0.0, 1e-4]

# Сетка порогов: порог выбирается только по train (out-of-fold)
THRESHOLD_GRID = [i / 100 for i in range(5, 96)]

# Отказ компонента: убираем всё, что относится к стволу/остаточным связям
ABLATIONS = ["resnet", "no_residual", "no_stem", "no_se"]

# Признаки физической постановки для контрольной линейной модели
# (агрегаты и безразмерные показатели формы сигнала)
def feature_groups():  # pragma: no cover - только документация
    return ["raw (152)", "aggregates", "physics+aggregates"]
