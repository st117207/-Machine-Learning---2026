# -*- coding: utf-8 -*-
"""Моделирование задачи «Деградация подшипника» (вариант 13).

Версия 3: перекрёстная проверка Leave-One-Test-Out (LOTO)
---------------------------------------------------------
Что изменено по сравнению с предыдущей версией:

* **Три испытания, три сплита.** Каждое испытание по очереди полностью
  откладывается в тест, а на двух оставшихся обучаются модели:
  ``[1,2] -> 3``, ``[1,3] -> 2``, ``[2,3] -> 1``. Отложенное испытание не
  участвует ни в подборе гиперпараметров, ни в выборе целевого
  преобразования, ни в выборе агрегации.
* **Две агрегации по четырём подшипникам.** Для каждого из девяти базовых
  признаков (``rms_logrel``, ``var_logrel``, ``crest_logrel``, ``kurt``,
  ``e0_1khz`` ... ``e5_10khz``) считаются:
  конфигурация Б~--- поэлементный максимум по подшипникам (``max``);
  конфигурация В~--- среднее трёх наибольших значений из четырёх
  (``top3_mean``). Дополнительно сохраняется конфигурация А «по
  подшипникам» (36 признаков) как контрольная: она показывает, сколько
  информации теряется при агрегации.
* **Residual-over-Constant.** Модель предсказывает не сам ресурс, а
  отклонение от константы ``y_base``~--- медианы целевой переменной на
  обучающей выборке:
  ``dy = y - y_base``, ``y_hat = y_base + f(X)``, где ``f``~--- Ridge,
  Lasso или Elastic Net **без свободного члена** (``fit_intercept=False``).
  При сильной регуляризации или в здоровой зоне ``f(X) -> 0``, и прогноз
  стягивается к ``y_base``, а не занижается. Вариант проверяется на
  обычной цели ``RUL``, на усечённой ``min(RUL, C)`` (порог ``C``
  подбирается внутри обучающей пары) и, как расширение, в логарифмической
  шкале.
* **Единая метрика сравнения~--- MAPE** по записям с ``RUL >= 24`` ч;
  дополнительно выводятся общий MAPE (по ``RUL > 0``), MAE, RMSE,
  ``R^2`` и ранговая корреляция Спирмена.
* **Защита от утечки.** Здоровый базовый уровень амплитудных признаков
  вычисляется по фиксированному калибровочному окну из первых
  ``CALIBRATION_RECORDS`` записей каждого испытания; это же окно полностью
  исключается из обучения, кросс-валидации и теста, поэтому моделирование
  начинается со следующей записи. ``RangeClipper`` ограничивает признаки
  диапазоном обучающей складки, стандартизация обучается только на складке,
  ``TimeSeriesSplit(5)`` выполняется раздельно внутри каждого обучающего
  испытания. Отложенный тест используется один раз.

Все числа отчёта (таблицы, рисунки, макросы) генерируются из
``data/processed/results.json``; сборка~--- ``python build.py``.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from config import (CALIBRATION_RECORDS, FEATURES_CSV, FIG_DIR,
                    HOLDOUT_TEST_NAME, N_BOOTSTRAP, RANDOM_STATE,
                    RESULTS_JSON, TAB_DIR, THIRD_TEST_NAME, TRAIN_TEST_NAME)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

ALPHAS = list(np.logspace(-4, 4, 33))
L1_RATIOS = [0.1, 0.5, 0.9]
CAP_GRID = [200, 250, 300, 400]       # порог C для residual-over-constant
POLY_DEGREES = [1, 2, 3]
N_CV_FOLDS = 5

AMP = ["rms", "var", "crest"]
BANDS = ["e0_1khz", "e1_2khz", "e2_3khz", "e3_5khz", "e5_10khz"]
BASE9 = [f"{s}_logrel" for s in AMP] + ["kurt"] + BANDS

# MAPE считаем по записям с фактическим ресурсом не меньше порога: при
# малых значениях процент теряет смысл.
MAPE_MIN_Y = 24.0

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------------------
# Признаки: две агрегации по четырём подшипникам
# ---------------------------------------------------------------------------

def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Добавляет нормированные и агрегированные признаки.

    Амплитудные признаки нормируются на медиану первых
    ``CALIBRATION_RECORDS`` записей каждого испытания (калибровочный
    участок); сами эти записи затем исключаются из моделирования.

    Возвращает ``(df, feats_a, feats_b, feats_v)``:

    * ``feats_a``~--- конфигурация А «по подшипникам» (36 признаков);
    * ``feats_b``~--- конфигурация Б ``max``: поэлементный максимум по
      четырём подшипникам (9 признаков);
    * ``feats_v``~--- конфигурация В ``top3_mean``: среднее трёх наибольших
      значений из четырёх по каждому признаку (9 признаков).
    """
    df = df.copy().sort_values(["test", "t_start"]).reset_index(drop=True)
    acols = [f"b{b}_{s}" for b in (1, 2, 3, 4) for s in AMP]
    # Здоровый базовый уровень: медиана строго первых CALIBRATION_RECORDS
    # записей каждого испытания. Доля от общей длины испытания здесь не
    # используется: она зависела бы от момента отказа и давала бы утечку
    # информации о полной длительности эксперимента.
    baseline = df.groupby("test")[acols].transform(
        lambda s: s.iloc[:CALIBRATION_RECORDS].median())
    for c in acols:
        df[c + "_logrel"] = np.log10(df[c] / baseline[c])

    feats_a = [f"b{b}_{s}_logrel" for b in (1, 2, 3, 4) for s in AMP]
    feats_a += [f"b{b}_{s}" for b in (1, 2, 3, 4) for s in ["kurt"] + BANDS]

    feats_b: list[str] = []
    feats_v: list[str] = []
    for s in BASE9:
        cols = [f"b{b}_{s}" for b in (1, 2, 3, 4)]
        arr = df[cols].to_numpy(dtype=float)
        name_max = f"max_{s}"
        name_top = f"top3_{s}"
        df[name_max] = arr.max(axis=1)
        df[name_top] = np.sort(arr, axis=1)[:, -3:].mean(axis=1)
        feats_b.append(name_max)
        feats_v.append(name_top)
    return df, feats_a, feats_b, feats_v


class RangeClipper(BaseEstimator, TransformerMixin):
    """Ограничение признаков диапазоном обучающих данных.

    Значения вне ``[min, max]`` обучающей выборки заменяются границами:
    модель не экстраполирует по признакам за пределы области, на которой
    она определена. Границы запоминаются при обучении конвейера.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = X.min(axis=0)
        self.hi_ = X.max(axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# ---------------------------------------------------------------------------
# Целевые преобразования и конвейеры
# ---------------------------------------------------------------------------

def _inv_log(t):
    """Обратное к log(1+y); ресурс неотрицателен."""
    return np.maximum(np.expm1(t), 0.0)


class LogTargetRegressor(TransformedTargetRegressor):
    """Линейная модель для ``log(1+RUL)`` с физичным выходным ограничением.

    Обратное преобразование ``exp(t)-1`` усиливает ошибку в лог-шкале при
    больших ресурсах и может дать нефизично большой прогноз. Поэтому прогноз
    ограничивается сверху максимальным ресурсом, наблюдённым при обучении:
    модель не обещает ресурс, которого не видела ни в одном испытании.
    Это ограничение области применимости, а не подбираемый порог цели.
    """

    def fit(self, X, y, **fit_params):
        self.y_max_ = float(np.max(y))
        return super().fit(X, y, **fit_params)

    def predict(self, X):
        t = np.asarray(self.regressor_.predict(X), dtype=float)
        with np.errstate(over="ignore"):
            y = np.expm1(t)
        return np.clip(y, 0.0, self.y_max_)


class ResidualOverConstant(BaseEstimator, RegressorMixin):
    """Модель отклонения от константного базового прогноза.

    ``y_base``~--- медиана (или среднее) целевой переменной на обучающей
    выборке; ``f(X)``~--- регуляризованная линейная модель **без свободного
    члена**. Прогноз: ``y_hat = y_base + f(X)``. При сильной регуляризации
    ``f(X) -> 0``, поэтому в здоровой зоне прогноз стягивается именно к
    ``y_base``, а не занижается.

    Параметр ``cap`` позволяет проверить ту же идею на усечённой цели
    ``min(RUL, C)``; ``space="log"``~--- расширение в логарифмической шкале.
    """

    def __init__(self, regressor=None, cap=None, space: str = "raw",
                 base_stat: str = "median"):
        self.regressor = regressor
        self.cap = cap
        self.space = space
        self.base_stat = base_stat

    def _transform(self, y):
        y = np.asarray(y, dtype=float)
        if self.cap is not None:
            y = np.minimum(y, float(self.cap))
        if self.space == "log":
            y = np.log1p(y)
        return y

    def _inverse(self, t):
        if self.space == "log":
            return np.maximum(np.expm1(t), 0.0)
        return np.asarray(t, dtype=float)

    def fit(self, X, y):
        z = self._transform(y)
        self.y_base_ = float(np.median(z) if self.base_stat == "median"
                             else np.mean(z))
        self.regressor_ = clone(self.regressor).fit(X, z - self.y_base_)
        return self

    def predict(self, X):
        z = self.y_base_ + np.asarray(self.regressor_.predict(X), dtype=float)
        y = self._inverse(z)
        if self.cap is not None:
            y = np.clip(y, 0.0, float(self.cap))
        else:
            y = np.maximum(y, 0.0)
        return y


def _make_pipe(model, poly: int = 0) -> Pipeline:
    steps = [("clip", RangeClipper()), ("sc", StandardScaler())]
    if poly:
        steps += [("poly", PolynomialFeatures(degree=poly, include_bias=False)),
                  ("sc2", StandardScaler())]
    steps += [("m", model)]
    return Pipeline(steps)


def _log_target(pipe: Pipeline) -> LogTargetRegressor:
    """Логарифмическое сжатие цели: нет жёсткого потолка."""
    return LogTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=_inv_log,
        check_inverse=False)


def _cap_target(pipe: Pipeline, c: float) -> TransformedTargetRegressor:
    """Диагностическая цель ``min(RUL, C)``: жёсткий потолок (референс)."""
    return TransformedTargetRegressor(
        regressor=pipe,
        func=partial(lambda y, cc: np.minimum(y, cc), cc=c),
        inverse_func=lambda t: t, check_inverse=False)


def _residual(pipe: Pipeline, cap=None, space: str = "raw") -> ResidualOverConstant:
    return ResidualOverConstant(regressor=pipe, cap=cap, space=space)


# ---------------------------------------------------------------------------
# Метрики и форматирование
# ---------------------------------------------------------------------------

def metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE, R2, MAPE (RUL >= 24 ч), общий MAPE (RUL > 0), nMAE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    mask = yt >= MAPE_MIN_Y
    mape = (float(np.mean(np.abs(yt[mask] - yp[mask]) / yt[mask]) * 100)
            if mask.any() else float("nan"))
    mask_all = yt > 0
    mape_all = (float(np.mean(np.abs(yt[mask_all] - yp[mask_all])
                              / yt[mask_all]) * 100)
                if mask_all.any() else float("nan"))
    return {"MAE": mae,
            "RMSE": float(mean_squared_error(yt, yp) ** 0.5),
            "R2": float(r2_score(yt, yp)),
            "MAPE": mape,
            "MAPE_all": mape_all,
            "nMAE": mae / yt.mean() * 100,
            "MedAE": float(np.median(np.abs(yt - yp)))}


def _spearman_safe(y_pred, y_true) -> float:
    if np.std(np.asarray(y_pred, dtype=float)) < 1e-12:
        return float("nan")
    return float(spearmanr(y_pred, y_true).statistic)


def _final_estimator(model):
    """Достаёт финальную оценку из обёрток и конвейера."""
    m = model
    while hasattr(m, "regressor_"):
        m = m.regressor_
    if isinstance(m, Pipeline):
        m = m.steps[-1][1]
    return m


def _dof(model) -> int:
    """Эффективное число параметров: ненулевые коэффициенты + свободный член."""
    est = _final_estimator(model)
    if hasattr(est, "coef_"):
        nz = int(np.sum(np.abs(np.asarray(est.coef_)) > 1e-10))
        intercept = 1 if getattr(est, "fit_intercept", True) else 0
        return nz + intercept
    return 1


def fmt(x: float, nd: int = 2) -> str:
    """Десятичная запятая и типографский минус (для ГОСТ); NaN -> «---»."""
    if x is None or not np.isfinite(x):
        return "---"
    if abs(x) >= 1e4:
        s = f"{x:.1e}"
        mant, exp = s.split("e")
        return f"${mant.replace('.', ',')}\\cdot10^{{{int(exp)}}}$"
    s = f"{x:.{nd}f}"
    if float(s.replace(",", ".")) == 0 and s.startswith("-"):
        s = s[1:]
    return s.replace("-", r"\ensuremath{-}").replace(".", ",")


def _pyval(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _describe_params(params: dict) -> str:
    bits = []
    for k, v in params.items():
        short = k.split("__")[-1]
        if short == "alpha":
            bits.append(f"$\\alpha$={fmt(float(v), 4)}")
        elif short == "l1_ratio":
            bits.append(f"$l_1$={fmt(float(v), 1)}")
        elif short == "degree":
            bits.append(f"$d$={int(v)}")
        elif short == "cap":
            bits.append(f"$C$={fmt(float(v), 0)}")
    return ", ".join(bits) if bits else "---"


# ---------------------------------------------------------------------------
# Протоколы Leave-One-Test-Out и разбиения
# ---------------------------------------------------------------------------

@dataclass
class Protocol:
    key: str
    title: str
    train_names: tuple[str, str]
    test_name: str


PROTOCOLS = [
    Protocol("p1", "Обучение на испытаниях 1 и 2, тест — 3",
             (TRAIN_TEST_NAME, HOLDOUT_TEST_NAME), THIRD_TEST_NAME),
    Protocol("p2", "Обучение на испытаниях 1 и 3, тест — 2",
             (TRAIN_TEST_NAME, THIRD_TEST_NAME), HOLDOUT_TEST_NAME),
    Protocol("p3", "Обучение на испытаниях 2 и 3, тест — 1",
             (HOLDOUT_TEST_NAME, THIRD_TEST_NAME), TRAIN_TEST_NAME),
]

TEST_RU = {TRAIN_TEST_NAME: "Исп. 1", HOLDOUT_TEST_NAME: "Исп. 2",
           THIRD_TEST_NAME: "Исп. 3"}
TEST_SUFFIX = {TRAIN_TEST_NAME: "One", HOLDOUT_TEST_NAME: "Two",
               THIRD_TEST_NAME: "Three"}


def per_test_splits(tests: dict[str, pd.DataFrame],
                    train_names: tuple[str, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Временные складки внутри каждого обучающего испытания.

    Складки разных испытаний не смешиваются: КВ проверяет интерполяцию
    внутри того же режима, на котором модель обучается. Индексы — в общем
    пуле обучающих записей (испытания идут подряд). Это эквивалент
    группового разбиения ``LeaveOneGroupOut`` по двум обучающим испытаниям
    с временным порядком внутри каждой группы.
    """
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    offset = 0
    for name in train_names:
        n = len(tests[name])
        for a, b in TimeSeriesSplit(n_splits=N_CV_FOLDS).split(np.arange(n)):
            splits.append((a + offset, b + offset))
        offset += n
    return splits


def build_specs(feats_a: list[str], feats_b: list[str],
                feats_v: list[str]) -> dict[str, dict]:
    """Модельная матрица: агрегации, residual-over-constant и константы."""
    specs: dict[str, dict] = {
        "base_median": dict(
            name="Константа (медиана)", family="const", cfg="—", feats=[],
            est=DummyRegressor(strategy="median"), grid=None),
        "base_mean": dict(
            name="Константа (среднее)", family="const", cfg="—", feats=[],
            est=DummyRegressor(strategy="mean"), grid=None),
    }

    def add_linear(cfg: str, feats: list[str]) -> None:
        specs[f"ols_{cfg}"] = dict(
            name=f"МНК ({cfg})", family="per" if cfg == "A" else "agg",
            cfg=cfg, feats=feats,
            est=_log_target(_make_pipe(LinearRegression())), grid=None)
        specs[f"ridge_{cfg}"] = dict(
            name=f"Ridge ({cfg})", family="per" if cfg == "A" else "agg",
            cfg=cfg, feats=feats,
            est=_log_target(_make_pipe(Ridge(random_state=RANDOM_STATE))),
            grid={"regressor__m__alpha": ALPHAS})
        specs[f"lasso_{cfg}"] = dict(
            name=f"Lasso ({cfg})", family="per" if cfg == "A" else "agg",
            cfg=cfg, feats=feats,
            est=_log_target(_make_pipe(
                Lasso(max_iter=500000, random_state=RANDOM_STATE))),
            grid={"regressor__m__alpha": ALPHAS})
        if cfg != "A":
            specs[f"enet_{cfg}"] = dict(
                name=f"Elastic Net ({cfg})", family="agg", cfg=cfg,
                feats=feats,
                est=_log_target(_make_pipe(
                    ElasticNet(max_iter=500000, random_state=RANDOM_STATE))),
                grid={"regressor__m__alpha": ALPHAS,
                      "regressor__m__l1_ratio": L1_RATIOS})

    add_linear("A", feats_a)
    add_linear("B", feats_b)
    add_linear("V", feats_v)

    for cfg, feats in (("A", feats_a), ("B", feats_b), ("V", feats_v)):
        if cfg != "A":
            specs[f"poly_{cfg}"] = dict(
                name=f"Полином + Ridge ({cfg})", family="agg", cfg=cfg,
                feats=feats,
                est=_log_target(_make_pipe(Ridge(random_state=RANDOM_STATE), poly=1)),
                grid={"regressor__poly__degree": POLY_DEGREES,
                      "regressor__m__alpha": ALPHAS})

        factories = {
            "ridge": lambda: Ridge(fit_intercept=False,
                                   random_state=RANDOM_STATE),
            "lasso": lambda: Lasso(fit_intercept=False, max_iter=500000,
                                   random_state=RANDOM_STATE),
            "enet": lambda: ElasticNet(fit_intercept=False, max_iter=500000,
                                       random_state=RANDOM_STATE),
        }
        for mname, factory in factories.items():
            if cfg == "A" and mname == "enet":
                continue
            base_grid = {"regressor__m__alpha": ALPHAS}
            if mname == "enet":
                base_grid["regressor__m__l1_ratio"] = L1_RATIOS
            # обычная цель RUL
            specs[f"res_{mname}_rul_{cfg}"] = dict(
                name=f"Residual-{mname}-RUL ({cfg})", family="res_rul",
                cfg=cfg, feats=feats,
                est=_residual(_make_pipe(factory()), cap=None, space="raw"),
                grid=dict(base_grid))
            # усечённая цель min(RUL, C), C подбирается внутри обучения
            specs[f"res_{mname}_cap_{cfg}"] = dict(
                name=f"Residual-{mname}-CAP ({cfg})", family="res_cap",
                cfg=cfg, feats=feats,
                est=_residual(_make_pipe(factory()), cap=250, space="raw"),
                grid={**base_grid, "cap": CAP_GRID})
            # расширение: та же идея в логарифмической шкале
            if mname in ("ridge", "lasso"):
                specs[f"res_{mname}_log_{cfg}"] = dict(
                    name=f"Residual-{mname}-log ({cfg})", family="res_log",
                    cfg=cfg, feats=feats,
                    est=_residual(_make_pipe(factory()), cap=None, space="log"),
                    grid=dict(base_grid))
    return specs


def _per_test_summary(tests: dict[str, pd.DataFrame]) -> dict[str, dict]:
    return {
        t: {
            "n": int(len(g)),
            "t_start": g["t_start"].min().strftime("%d.%m.%Y"),
            "t_end": g["t_start"].max().strftime("%d.%m.%Y"),
            "dur_h": float((g["t_start"].max() - g["t_start"].min())
                           .total_seconds()) / 3600.0,
            "rul_max": float(g["rul_h"].max()),
            "rul_mean": float(g["rul_h"].mean()),
            "rul_median": float(g["rul_h"].median()),
        } for t, g in tests.items()
    }


def _data_summary(tests: dict[str, pd.DataFrame], proto: Protocol,
                  full_tests: dict[str, pd.DataFrame] | None = None) -> dict:
    trn = pd.concat([tests[t] for t in proto.train_names])
    ho = tests[proto.test_name]
    # Полные характеристики нужны для таблицы исходных испытаний; выборки
    # n_train/n_test и статистики ресурса считаются уже без калибровочного
    # участка (первые CALIBRATION_RECORDS записей каждого испытания).
    per_test = _per_test_summary(tests)
    raw_per_test = _per_test_summary(full_tests if full_tests is not None
                                     else tests)
    return {
        "train_names": list(proto.train_names),
        "test_name": proto.test_name,
        "n_train": int(len(trn)),
        "n_test": int(len(ho)),
        "calibration_records": int(CALIBRATION_RECORDS),
        "rul_max_train": float(trn["rul_h"].max()),
        "rul_max_test": float(ho["rul_h"].max()),
        "rul_mean_train": float(trn["rul_h"].mean()),
        "rul_median_train": float(trn["rul_h"].median()),
        "rul_mean_test": float(ho["rul_h"].mean()),
        "rul_median_test": float(ho["rul_h"].median()),
        "dur_train_h": float(trn["rul_h"].max()),
        "dur_test_h": float(ho["rul_h"].max()),
        "per_test": per_test,
        "raw_per_test": raw_per_test,
    }


def _best_in(results: dict[str, dict], keys: list[str]) -> str | None:
    keys = [k for k in keys if k in results
            and np.isfinite(results[k]["cv"].get("MAPE", np.nan))]
    if not keys:
        return None
    return min(keys, key=lambda k: (results[k]["cv"]["MAPE"],
                                    results[k]["cv"]["MAE"]))


def _select_1se(results: dict[str, dict], keys: list[str]):
    """Правило 1SE по MAPE КВ; при равенстве — меньшая сложность."""
    keys = [k for k in keys if k in results
            and np.isfinite(results[k]["cv"].get("MAPE", np.nan))]
    if not keys:
        return None, None, float("nan"), []
    k_min = min(keys, key=lambda k: results[k]["cv"]["MAPE"])
    thr = (results[k_min]["cv"]["MAPE"]
           + np.nan_to_num(results[k_min]["cv"].get("MAPE_std", 0.0)))
    within = [k for k in keys if results[k]["cv"]["MAPE"] <= thr]
    best = min(within, key=lambda k: (results[k]["dof"],
                                      results[k]["cv"]["MAPE"]))
    return best, k_min, float(thr), within


def run_protocol(proto: Protocol, tests: dict[str, pd.DataFrame],
                 feats_a: list[str], feats_b: list[str],
                 feats_v: list[str],
                 full_tests: dict[str, pd.DataFrame] | None = None) -> dict:
    """Обучение всех моделей одного сплита LOTO и оценка на отложенном тесте."""
    trn = pd.concat([tests[t] for t in proto.train_names]).reset_index(drop=True)
    tst = tests[proto.test_name]
    y = trn["rul_h"].to_numpy()
    yt = tst["rul_h"].to_numpy()
    splits = per_test_splits(tests, proto.train_names)

    specs = build_specs(feats_a, feats_b, feats_v)
    results: dict[str, dict] = {}
    curves: dict[str, dict] = {}
    fitted: dict[str, object] = {}

    for key, spec in specs.items():
        print(f"=== [{proto.key}] {key}: {spec['name']}")
        feats = spec["feats"]
        X = trn[feats].to_numpy() if feats else np.zeros((len(trn), 1))
        Xt = tst[feats].to_numpy() if feats else np.zeros((len(tst), 1))

        if spec["grid"] is not None:
            gs = GridSearchCV(clone(spec["est"]), spec["grid"], cv=splits,
                              scoring="neg_mean_absolute_error",
                              n_jobs=-1, refit=True)
            gs.fit(X, y)
            best = gs.best_estimator_
            params = {k: _pyval(v) for k, v in gs.best_params_.items()}
            curves[key] = {
                "params": [dict(p) for p in gs.cv_results_["params"]],
                "mae": (-gs.cv_results_["mean_test_score"]).tolist(),
            }
        else:
            best = clone(spec["est"]).fit(X, y)
            params = {}
            curves[key] = None

        # Полные метрики КВ на тех же складках. MAE — среднее по складкам
        # (как в GridSearchCV), RMSE/R2/MAPE — по объединённым out-of-fold
        # прогнозам: усреднять R2 по складкам разного масштаба некорректно.
        if feats:
            oof = np.full(len(y), np.nan)
            fold_maes: list[float] = []
            fold_mapes: list[float] = []
            for a, b in splits:
                m = clone(best).fit(X[a], y[a])
                pb = m.predict(X[b])
                oof[b] = pb
                fold_maes.append(mean_absolute_error(y[b], pb))
                fold_mapes.append(metrics(y[b], pb)["MAPE"])
            mask = np.isfinite(oof)
            cv = metrics(y[mask], oof[mask])
            cv["MAE"] = float(np.mean(fold_maes))
            cv["MAE_std"] = float(np.std(fold_maes))
            cv["MAPE_fold_mean"] = float(np.nanmean(fold_mapes))
            cv["MAPE_std"] = float(np.nanstd(fold_mapes))
            cv["nMAE"] = cv["MAE"] / y.mean() * 100
        else:
            cv = {"MAE": float("nan"), "MAE_std": 0.0, "RMSE": float("nan"),
                  "R2": float("nan"), "MAPE": float("nan"),
                  "MAPE_all": float("nan"), "MAPE_std": 0.0,
                  "MAPE_fold_mean": float("nan"), "nMAE": float("nan"),
                  "MedAE": float("nan")}

        if feats:
            pred = best.predict(Xt)
            train_pred = best.predict(X)
        else:
            pred = np.full(len(tst), float(best.predict(np.zeros((1, 1)))[0]))
            train_pred = np.full(len(trn), float(best.predict(np.zeros((1, 1)))[0]))

        results[key] = dict(
            name=spec["name"], family=spec["family"], cfg=spec["cfg"],
            feats=len(feats), params=params,
            train=metrics(y, train_pred),
            cv=cv,
            test=metrics(yt, pred),
            test_spearman=_spearman_safe(pred, yt),
            dof=_dof(best) if feats else 1,
        )
        fitted[key] = (best, X, y, Xt, yt, pred)
        r_ = results[key]
        print(f"   CV MAE={r_['cv']['MAE']:.1f}  CV MAPE={r_['cv']['MAPE']:.1f}  "
              f"test MAE={r_['test']['MAE']:.1f}  test MAPE={r_['test']['MAPE']:.1f} "
              f"(R2={r_['test']['R2']:.2f}, rho={r_['test_spearman']:.2f})")

    # --- выбор итоговой модели по правилу одного стандартного отклонения ---
    # Сопоставимый набор: две агрегации (max/top3) и residual-модели на них.
    # Конфигурация А «по подшипникам» и residual на ней — диагностика: она
    # полезна, когда отказавший подшипник совпадает с обучающим, но
    # неприменима, когда он неизвестен (гипотеза H3). Поэтому итоговая
    # модель для сравнения выбирается без неё, а лучшая модель «в целом»
    # (best_overall_key) и лучшая канало-специфичная (best_perbearing_key)
    # сохраняются отдельно.
    req_keys = [k for k, s in specs.items()
                if s["family"] not in ("const", "per")
                and not (s["family"].startswith("res_") and s["cfg"] == "A")]
    all_keys = [k for k, s in specs.items() if s["family"] != "const"]
    per_keys = [k for k, s in specs.items() if s["family"] == "per"]
    best_key, k_min, thr, within = _select_1se(results, req_keys)
    best_overall_key, _, _, _ = _select_1se(results, all_keys)
    best_perbearing_key = _best_in(results, per_keys)
    if best_key is None:
        best_key = "base_median"
    print(f"[{proto.key}] 1SE (сопоставимые): min={k_min} "
          f"{results[k_min]['cv']['MAPE']:.1f}, порог={thr:.1f}, "
          f"кандидаты={within}; итог={best_key}; "
          f"overall={best_overall_key}; per={best_perbearing_key}")

    # --- лучшие представители семейств ---
    fam_keys = {
        "max": [k for k, s in specs.items()
                if s["family"] == "agg" and s["cfg"] == "B"],
        "top3": [k for k, s in specs.items()
                 if s["family"] == "agg" and s["cfg"] == "V"],
        "res_rul": [k for k, s in specs.items() if s["family"] == "res_rul"],
        "res_cap": [k for k, s in specs.items() if s["family"] == "res_cap"],
        "res_log": [k for k, s in specs.items() if s["family"] == "res_log"],
        "per_bearing": [k for k, s in specs.items()
                        if s["family"] == "per"],
    }
    family_best = {fam: _best_in(results, keys)
                   for fam, keys in fam_keys.items()}

    return dict(protocol=proto, results=results, curves=curves, fitted=fitted,
                best_key=best_key, best_overall_key=best_overall_key,
                best_perbearing_key=best_perbearing_key,
                k_min=k_min, thr_1se=float(thr),
                within_1se=within, family_best=family_best,
                data_summary=_data_summary(tests, proto, full_tests))


# ---------------------------------------------------------------------------
# Референс: прежняя лучшая модель (Lasso-max, обучение только на испытании 1)
# ---------------------------------------------------------------------------

def run_reference(tests: dict[str, pd.DataFrame], feats_b: list[str]) -> dict:
    """Прежняя лучшая модель: Lasso по ``max``, цель ``min(RUL, 250)``,
    обучение только на испытании 1, ``alpha`` — по TimeSeriesSplit(5)."""
    tr = tests[TRAIN_TEST_NAME]
    y = tr["rul_h"].to_numpy()
    X = tr[feats_b].to_numpy()
    splits = per_test_splits(tests, (TRAIN_TEST_NAME,))
    est = _cap_target(_make_pipe(
        Lasso(max_iter=500000, random_state=RANDOM_STATE)), 250)
    gs = GridSearchCV(est, {"regressor__m__alpha": ALPHAS}, cv=splits,
                      scoring="neg_mean_absolute_error", n_jobs=-1, refit=True)
    gs.fit(X, y)
    best = gs.best_estimator_
    params = {k: _pyval(v) for k, v in gs.best_params_.items()}

    out: dict = {"params": params, "results": {}, "pred": {}}
    for name, tst in tests.items():
        pred = best.predict(tst[feats_b].to_numpy())
        out["pred"][name] = pred
        out["results"][name] = dict(
            metrics=metrics(tst["rul_h"].to_numpy(), pred),
            spearman=_spearman_safe(pred, tst["rul_h"].to_numpy()))

    c = float(np.median(y))
    out["const_median"] = {"value": c, "results": {}}
    for name, tst in tests.items():
        yt = tst["rul_h"].to_numpy()
        out["const_median"]["results"][name] = metrics(
            yt, np.full(len(tst), c))
    return out


# ---------------------------------------------------------------------------
# Диагностика: бутстрэп и остатки
# ---------------------------------------------------------------------------

def _feature_names(model, feature_names: list[str]) -> list[str]:
    m = model
    while hasattr(m, "regressor_"):
        m = m.regressor_
    if isinstance(m, Pipeline):
        try:
            return [str(s) for s in m[:-1].get_feature_names_out(feature_names)]
        except Exception:
            pass
    return [str(s) for s in feature_names]


def bootstrap_coefficients(best_model, X, y, feature_names: list[str]) -> dict:
    est = _final_estimator(best_model)
    if not hasattr(est, "coef_"):
        return {"summary": [], "coefs": np.zeros((0, 0)),
                "names": [], "intercept": float("nan")}
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(X)
    coefs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        mdl = clone(best_model).fit(X[idx], y[idx])
        coefs.append(np.asarray(_final_estimator(mdl).coef_))
    coefs = np.asarray(coefs)
    names = _feature_names(best_model, feature_names)
    summary = []
    for j, nm in enumerate(names):
        c = coefs[:, j]
        summary.append(dict(feature=nm,
                            coef_median=float(np.median(c)),
                            ci_lo=float(np.quantile(c, 0.025)),
                            ci_hi=float(np.quantile(c, 0.975)),
                            sign_pos=float((c > 0).mean())))
    summary.sort(key=lambda d: -abs(d["coef_median"]))
    return {"summary": summary, "coefs": coefs, "names": names,
            "intercept": float(getattr(est, "intercept_", np.nan))}


def residual_diagnostics(tst: pd.DataFrame, yt: np.ndarray,
                         pred: np.ndarray, feats_b: list[str]) -> dict:
    res = yt - pred
    Xw = tst[feats_b].to_numpy()
    return dict(
        rho_pred=float(spearmanr(res, pred).statistic),
        rho_max_rms_logrel=float(spearmanr(res, Xw[:, 0]).statistic),
        rho_max_kurt=float(spearmanr(res, Xw[:, 3]).statistic),
    )


# ---------------------------------------------------------------------------
# Рисунки
# ---------------------------------------------------------------------------

def _t_hours(t: pd.Series, origin: pd.Timestamp | None = None) -> np.ndarray:
    t0 = t.iloc[0] if origin is None else origin
    return (t - t0).dt.total_seconds().to_numpy() / 3600.0


def _rec_by_test(recs: list[dict]) -> dict[str, dict]:
    return {r["protocol"].test_name: r for r in recs}


def _family_keys(results: dict[str, dict], fam: str) -> list[str]:
    """Ключи моделей семейства (max/top3 = агрегации Б/В)."""
    keys: list[str] = []
    for k, v in results.items():
        if fam == "max" and v["family"] == "agg" and v["cfg"] == "B":
            keys.append(k)
        elif fam == "top3" and v["family"] == "agg" and v["cfg"] == "V":
            keys.append(k)
        elif fam == "per_bearing" and v["family"] == "per":
            keys.append(k)
        elif fam in ("res_rul", "res_cap", "res_log") and v["family"] == fam:
            keys.append(k)
    return keys


def _family_test_best(results: dict[str, dict], fam: str) -> str | None:
    """Лучшая по тесту модель семейства (оракул, не для выбора)."""
    keys = _family_keys(results, fam)
    if not keys:
        return None
    return min(keys, key=lambda k: (results[k]["test"]["MAE"],
                                    results[k]["test"]["MAPE"]))


def _fam_value(rec: dict, fam: str, metric: str) -> float:
    key = rec["family_best"].get(fam)
    if key is None:
        return float("nan")
    return float(rec["results"][key]["test"][metric])


def make_figures(recs: list[dict], ref: dict,
                 tests: dict[str, pd.DataFrame], feats_b: list[str],
                 full_tests: dict[str, pd.DataFrame] | None = None) -> None:
    rbt = _rec_by_test(recs)
    tests_order = [TRAIN_TEST_NAME, HOLDOUT_TEST_NAME, THIRD_TEST_NAME]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    plot_tests = full_tests if full_tests is not None else tests
    origins = {t: plot_tests[t]["t_start"].iloc[0] for t in tests_order}

    # 1. Деградация: RMS по подшипникам во всех трёх испытаниях
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.6), sharey=False)
    for ax, name, ttl in [(axes[0], TRAIN_TEST_NAME, "Испытание 1"),
                          (axes[1], HOLDOUT_TEST_NAME, "Испытание 2"),
                          (axes[2], THIRD_TEST_NAME, "Испытание 3")]:
        g = plot_tests[name]
        t_ = _t_hours(g["t_start"])
        for b in range(1, 5):
            ax.plot(t_, g[f"b{b}_rms"], color=colors[b - 1], lw=0.9,
                    label=f"подшипник {b}")
        ax.set_xlabel("Время испытания, ч")
        ax.set_title(ttl, fontsize=10)
    axes[0].set_ylabel("RMS, В")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_degradation.pdf")
    plt.close(fig)

    # 2. Перераспределение энергии по полосам
    labels = ["0–1 кГц", "1–2 кГц", "2–3 кГц", "3–5 кГц", "5–10 кГц"]
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.9), sharey=True)
    for ax, name, ttl, b in [
            (axes[0], TRAIN_TEST_NAME, "Испытание 1, подшипник 3", 3),
            (axes[1], HOLDOUT_TEST_NAME, "Испытание 2, подшипник 1", 1),
            (axes[2], THIRD_TEST_NAME, "Испытание 3, подшипник 3", 3)]:
        g = plot_tests[name]
        t_ = _t_hours(g["t_start"])
        ax.stackplot(t_, *[g[f"b{b}_{bd}"].to_numpy() for bd in BANDS],
                     labels=labels, alpha=0.85, linewidth=0.2)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Время испытания, ч")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Доля энергии полосы")
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_bands.pdf")
    plt.close(fig)

    # 3. LOTO: MAPE лучших представителей семейств на трёх тестах
    series = [
        ("Константа (мед.)", "base_median", "#9e9e9e"),
        ("Константа (ср.)", "base_mean", "#c9c9c9"),
        ("Лучшая max", "max", "#1f77b4"),
        ("Лучшая top3_mean", "top3", "#ff7f0e"),
        (r"Лучшая $\Delta$RUL", "res_rul", "#2ca02c"),
        (r"Лучшая $\Delta$CAP", "res_cap", "#d62728"),
        ("Лучшая по подш.", "per_bearing", "#9467bd"),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    x = np.arange(len(tests_order))
    w = 0.8 / len(series)
    for i, (label, key, color) in enumerate(series):
        vals = []
        for t in tests_order:
            rec = rbt[t]
            if key in ("base_median", "base_mean"):
                vals.append(rec["results"][key]["test"]["MAPE"])
            else:
                vals.append(_fam_value(rec, key, "MAPE"))
        ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w,
               label=label, color=color)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["Исп. 1", "Исп. 2", "Исп. 3"])
    ax.set_ylabel("MAPE, % (RUL $\\geq$ 24 ч)")
    ax.set_title("Лучшие модели семейств на отложенных испытаниях (лог. шкала)",
                 fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_loto.pdf")
    plt.close(fig)

    # 4. Измеренное — предсказанное для лучшей модели каждого сплита
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
    for ax, t in zip(axes, tests_order):
        rec = rbt[t]
        key = rec["best_key"]
        model, Xtr, ytr, Xte, yte, pred = rec["fitted"][key]
        lim = max(ytr.max(), yte.max(), pred.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.scatter(pred, yte, s=5, alpha=0.45, c="#d62728")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Прогноз, ч")
        ax.set_title(f"Тест — {TEST_RU[t]}\n{_short(key)}", fontsize=8)
        r = rec["results"][key]["test"]
        ax.text(0.04, 0.96,
                f"MAE={fmt(r['MAE'], 1)}\nMAPE={fmt(r['MAPE'], 0)}\\%, "
                f"$\\rho$={fmt(rec['results'][key]['test_spearman'], 2)}",
                transform=ax.transAxes, va="top", fontsize=7)
    axes[0].set_ylabel("Измерено, ч")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_pred_actual.pdf")
    plt.close(fig)

    # 5. Остатки лучшей модели на испытании 3
    rec3 = rbt[THIRD_TEST_NAME]
    key3 = rec3.get("best_overall_key") or rec3["best_key"]
    _, Xtr3, ytr3, Xte3, yte3, pred3 = rec3["fitted"][key3]
    res = yte3 - pred3
    Xw = tests[THIRD_TEST_NAME][feats_b].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9))
    axes[0].scatter(pred3, res, s=9, alpha=0.6, c="#08519c")
    axes[0].axhline(0, color="k", lw=1, ls="--")
    axes[0].set_xlabel("Прогноз, ч")
    axes[0].set_ylabel("Остаток, ч")
    axes[1].scatter(Xw[:, 0], res, s=9, alpha=0.6, c="#2ca02c")
    axes[1].axhline(0, color="k", lw=1, ls="--")
    axes[1].set_xlabel(r"lg(RMS/RMS$_{баз}$) худшего подшипника")
    axes[1].set_ylabel("Остаток, ч")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_residuals.pdf")
    plt.close(fig)

    # 6. Residual-over-Constant: стягивание к константе на испытании 3
    rec3 = rbt[THIRD_TEST_NAME]
    key_res = rec3["family_best"].get("res_rul") or rec3["family_best"].get("res_cap")
    if key_res is not None:
        model_r, _, _, _, yte_r, pred_r = rec3["fitted"][key_res]
        g = tests[THIRD_TEST_NAME]
        t_ = _t_hours(g["t_start"], origins[THIRD_TEST_NAME])
        base = float(getattr(model_r, "y_base_", np.nan))
        fig, ax = plt.subplots(figsize=(6.5, 3.1))
        ax.plot(t_, yte_r, color="k", lw=1.2, label="измерено")
        ax.plot(t_, pred_r, color="#d62728", lw=1.0,
                label=f"{_short(key_res)}")
        ax.axhline(base, color="#08519c", ls=":", lw=1.2,
                   label=f"$y_{{base}}$={fmt(base, 1)} ч")
        ax.set_xlabel("Время испытания 3, ч")
        ax.set_ylabel("Время до конца, ч")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig6_residual_constant.pdf")
        plt.close(fig)

    # 7. Сравнение агрегаций max и top3_mean по семействам
    families = [("ols", "МНК"), ("ridge", "Ridge"), ("lasso", "Lasso"),
                ("enet", "ENet"), ("poly", "Полином")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.8), sharey=True)
    for ax, t in zip(axes, tests_order):
        rec = rbt[t]
        x = np.arange(len(families))
        vmax = [rec["results"][f"{f}_B"]["test"]["MAPE"] for f, _ in families]
        vtop = [rec["results"][f"{f}_V"]["test"]["MAPE"] for f, _ in families]
        ax.bar(x - 0.18, vmax, 0.36, label="max", color="#1f77b4")
        ax.bar(x + 0.18, vtop, 0.36, label="top3_mean", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in families], rotation=30,
                           ha="right", fontsize=7.5)
        ax.set_title(f"Тест — {TEST_RU[t]}", fontsize=9)
        ax.set_yscale("log")
    axes[0].set_ylabel("MAPE, % (RUL $\\geq$ 24 ч)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_agg_compare.pdf")
    plt.close(fig)

    # 8. Прежняя модель против новой и констант
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for ax, t in [(axes[0], THIRD_TEST_NAME), (axes[1], HOLDOUT_TEST_NAME)]:
        rec = rbt[t]
        new = rec["results"][rec["best_key"]]["test"]["MAE"]
        med = rec["results"]["base_median"]["test"]["MAE"]
        mean = rec["results"]["base_mean"]["test"]["MAE"]
        labels = ["Старая\nLasso-max", "Старая\nконстанта",
                  "Новая\nлучшая", "Новая\nмедиана", "Новая\nсреднее"]
        vals = [ref["results"][t]["metrics"]["MAE"],
                ref["const_median"]["results"][t]["MAE"], new, med, mean]
        cols = ["#d62728", "#9e9e9e", "#2ca02c", "#c9c9c9", "#bdbdbd"]
        ax.bar(np.arange(len(vals)), vals, color=cols)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("MAE, ч")
        ax.set_title(f"Тест — {TEST_RU[t]}", fontsize=9)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt(v, 0), ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_reference.pdf")
    plt.close(fig)

    # Д1. Эксцесс по подшипникам
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.7), sharey=False)
    for name, ax in zip(tests_order, axes):
        g = plot_tests[name]
        t_ = _t_hours(g["t_start"])
        for b in range(1, 5):
            ax.plot(t_, g[f"b{b}_kurt"], color=colors[b - 1], lw=0.9,
                    label=f"подшипник {b}")
        ax.set_xlabel(f"Время испытания {name[0]}, ч")
    axes[0].set_ylabel("Эксцесс")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figD1_kurtosis.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Сокращённые имена моделей
# ---------------------------------------------------------------------------

MODEL_RU = {"ols": "МНК", "ridge": "Ridge", "lasso": "Lasso",
            "enet": "ENet", "poly": "Полином"}
CFG_RU = {"A": "подш.", "B": "max", "V": "top3"}
TARGET_RU = {"rul": "RUL", "cap": "CAP", "log": "log"}


def _short(key: str) -> str:
    if key == "base_median":
        return "Константа (мед.)"
    if key == "base_mean":
        return "Константа (ср.)"
    if key.startswith("res_"):
        parts = key.split("_")
        if len(parts) == 4:
            _, model, target, cfg = parts
            return f"{MODEL_RU.get(model, model)}-d{TARGET_RU.get(target, target)}-{CFG_RU.get(cfg, cfg)}"
    if "_" in key:
        model, cfg = key.split("_", 1)
        return f"{MODEL_RU.get(model, model)}-{CFG_RU.get(cfg, cfg)}"
    return key


def _family_label(fam: str) -> str:
    return {
        "max": "max (конфигурация Б)",
        "top3": "top3_mean (конфигурация В)",
        "res_rul": r"$\Delta$RUL (Residual-over-Constant)",
        "res_cap": r"$\Delta$CAP (усечённая цель)",
        "res_log": r"$\Delta$log (логарифмическая шкала)",
        "per_bearing": "по подшипникам (конфигурация А)",
    }.get(fam, fam)


# ---------------------------------------------------------------------------
# Таблицы
# ---------------------------------------------------------------------------

def _write(name: str, lines: list[str]) -> None:
    (TAB_DIR / name).write_text("\n".join(lines), encoding="utf-8")


def make_tables(recs: list[dict], ref: dict) -> None:
    rbt = _rec_by_test(recs)
    tests_order = [TRAIN_TEST_NAME, HOLDOUT_TEST_NAME, THIRD_TEST_NAME]
    per = recs[0]["data_summary"]["per_test"]
    raw = recs[0]["data_summary"].get("raw_per_test", per)
    ncal = recs[0]["data_summary"].get("calibration_records", CALIBRATION_RECORDS)

    # --- Таблица 1: характеристика испытаний ---
    roles = {
        TRAIN_TEST_NAME: "тест в P3; обучение в P1, P2",
        HOLDOUT_TEST_NAME: "тест в P2; обучение в P1, P3",
        THIRD_TEST_NAME: "тест в P1; обучение в P2, P3",
    }
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Характеристика исходных испытаний}\label{tab:data}",
        r"\begin{tabular}{p{2.7cm}p{3.1cm}p{3.1cm}p{3.1cm}}", r"\toprule",
        r"Параметр & Исп. 1 & Исп. 2 & Исп. 3 \\", r"\midrule",
        f"Число записей (исходное) & {raw[TRAIN_TEST_NAME]['n']} & "
        f"{raw[HOLDOUT_TEST_NAME]['n']} & {raw[THIRD_TEST_NAME]['n']} \\\\",
        f"Записей после калибровки ({ncal}) & {per[TRAIN_TEST_NAME]['n']} & "
        f"{per[HOLDOUT_TEST_NAME]['n']} & {per[THIRD_TEST_NAME]['n']} \\\\",
        f"Период & {raw[TRAIN_TEST_NAME]['t_start']} --- "
        f"{raw[TRAIN_TEST_NAME]['t_end']} & "
        f"{raw[HOLDOUT_TEST_NAME]['t_start']} --- "
        f"{raw[HOLDOUT_TEST_NAME]['t_end']} & "
        f"{raw[THIRD_TEST_NAME]['t_start']} --- "
        f"{raw[THIRD_TEST_NAME]['t_end']} \\\\",
        f"Длительность, ч & {fmt(raw[TRAIN_TEST_NAME]['dur_h'], 1)} & "
        f"{fmt(raw[HOLDOUT_TEST_NAME]['dur_h'], 1)} & "
        f"{fmt(raw[THIRD_TEST_NAME]['dur_h'], 1)} \\\\",
        f"Средний ресурс, ч & {fmt(raw[TRAIN_TEST_NAME]['rul_mean'], 1)} & "
        f"{fmt(raw[HOLDOUT_TEST_NAME]['rul_mean'], 1)} & "
        f"{fmt(raw[THIRD_TEST_NAME]['rul_mean'], 1)} \\\\",
        f"Медиана ресурса, ч & {fmt(raw[TRAIN_TEST_NAME]['rul_median'], 1)} & "
        f"{fmt(raw[HOLDOUT_TEST_NAME]['rul_median'], 1)} & "
        f"{fmt(raw[THIRD_TEST_NAME]['rul_median'], 1)} \\\\",
        r"Отказавший подшипник & №3 (внутр.), №4 (ролики) & "
        r"№1 (наружн.) & №3 (наружн.) \\",
        f"Роль в LOTO & {roles[TRAIN_TEST_NAME]} & "
        f"{roles[HOLDOUT_TEST_NAME]} & {roles[THIRD_TEST_NAME]} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    _write("tab_data.tex", lines)

    # --- Таблица 2: схема Leave-One-Test-Out ---
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Схема Leave-One-Test-Out: три сплита}\label{tab:loto}",
             r"\begin{tabular}{p{1.2cm}p{2.6cm}p{2.1cm}rrrr}", r"\toprule",
             r"Сплит & Обучение & Тест & $n_{\text{об}}$ & $n_{\text{тест}}$ & "
             r"Медиана об., ч & Медиана тест., ч \\", r"\midrule"]
    for rec in recs:
        ms = rec["data_summary"]
        trn = ", ".join(str(int(t[0])) for t in ms["train_names"])
        lines.append(
            f"{rec['protocol'].key.upper()} & Исп. {trn} & "
            f"{TEST_RU[ms['test_name']]} & {ms['n_train']} & {ms['n_test']} & "
            f"{fmt(ms['rul_median_train'], 1)} & "
            f"{fmt(ms['rul_median_test'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("tab_loto.tex", lines)

    # --- Таблица 3: сравнение агрегаций max и top3_mean ---
    families = [("ols", "МНК"), ("ridge", "Ridge"), ("lasso", "Lasso"),
                ("enet", "ENet"), ("poly", "Полином + Ridge")]
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{MAPE (\%; RUL $\geq$ 24 ч) агрегаций \texttt{max} и "
             r"\texttt{top3\_mean} на отложенных испытаниях}\label{tab:agg}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{\texttt{max} (9 признаков)} & "
             r"\multicolumn{4}{c}{\texttt{top3\_mean} (9 признаков)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Семейство & Исп. 1 & Исп. 2 & Исп. 3 & Среднее & "
             r"Исп. 1 & Исп. 2 & Исп. 3 & Среднее \\", r"\midrule"]
    for fam, label in families:
        row = [label]
        for cfg in ("B", "V"):
            vals = [rbt[t]["results"][f"{fam}_{cfg}"]["test"]["MAPE"]
                    for t in tests_order]
            row += [fmt(v, 0) for v in vals]
            row.append(fmt(float(np.nanmean(vals)), 0))
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_agg.tex", lines)

    # --- Таблица 4: residual-over-constant ---
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{MAPE (\%; RUL $\geq$ 24 ч) моделей отклонения от "
             r"константы на трёх отложенных испытаниях}\label{tab:resid}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l rrr rrr}", r"\toprule",
             r" & \multicolumn{3}{c}{\texttt{max}} & "
             r"\multicolumn{3}{c}{\texttt{top3\_mean}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Вариант & Исп. 1 & Исп. 2 & Исп. 3 & Исп. 1 & Исп. 2 & Исп. 3 \\",
             r"\midrule"]
    for mname, mlab in [("ridge", "Ridge"), ("lasso", "Lasso"),
                        ("enet", "ENet")]:
        for target, tlab in [("rul", r"$\Delta$RUL"), ("cap", r"$\Delta$CAP")]:
            row = [f"{mlab}, {tlab}"]
            for cfg in ("B", "V"):
                for t in tests_order:
                    row.append(fmt(rbt[t]["results"][f"res_{mname}_{target}_{cfg}"]["test"]["MAPE"], 0))
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_resid.tex", lines)

    # --- Таблица 5: лучшие представители семейств ---
    fams = [("base_median", "Константа (медиана)"),
            ("base_mean", "Константа (среднее)"),
            ("max", "max"), ("top3", r"top3\_mean"),
            ("res_rul", r"$\Delta$RUL"), ("res_cap", r"$\Delta$CAP"),
            ("res_log", r"$\Delta$log"), ("per_bearing", "по подшипникам")]
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Лучшие представители семейств: выбранная по КВ "
             r"(официально) и лучшая на тесте (оракул); MAPE, \% / MAE, ч}"
             r"\label{tab:family}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{p{3.3cm} p{3.6cm} p{3.6cm} p{3.6cm}}",
             r"\toprule",
             r"Семейство & Тест — Исп. 1 & Тест — Исп. 2 & Тест — Исп. 3 \\",
             r"\midrule"]
    for fam, label in fams:
        row = [label]
        for t in tests_order:
            rec = rbt[t]
            if fam in ("base_median", "base_mean"):
                r_ = rec["results"][fam]["test"]
                row.append(f"{fmt(r_['MAPE'], 0)} / {fmt(r_['MAE'], 0)}")
            else:
                ckey = rec["family_best"].get(fam)
                tkey = _family_test_best(rec["results"], fam)
                if ckey is None or tkey is None:
                    row.append("---")
                else:
                    rc = rec["results"][ckey]["test"]
                    rt = rec["results"][tkey]["test"]
                    row.append(
                        f"КВ: {_short(ckey)} {fmt(rc['MAPE'], 0)}/"
                        f"{fmt(rc['MAE'], 0)}; тест: {_short(tkey)} "
                        f"{fmt(rt['MAPE'], 0)}/{fmt(rt['MAE'], 0)}")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_family.tex", lines)

    # --- Таблица 6: полные метрики лучших моделей ---
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Полные метрики лучших моделей LOTO и константных "
             r"прогнозов}\label{tab:best}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{p{1.2cm}p{3.3cm} rrr rrr rr}", r"\toprule",
             r"Сплит & Модель & MAE КВ & MAPE КВ & MAE теста & MAPE теста & "
             r"MAPE общ. & RMSE & $R^2$ & $\rho$ \\", r"\midrule"]
    for rec in recs:
        key = rec["best_key"]
        r_ = rec["results"][key]
        lines.append(
            f"{rec['protocol'].key.upper()} & {_short(key)} & "
            f"{fmt(r_['cv']['MAE'], 1)} & {fmt(r_['cv']['MAPE'], 0)} & "
            f"{fmt(r_['test']['MAE'], 1)} & {fmt(r_['test']['MAPE'], 0)} & "
            f"{fmt(r_['test']['MAPE_all'], 0)} & {fmt(r_['test']['RMSE'], 1)} & "
            f"{fmt(r_['test']['R2'], 2)} & {fmt(r_['test_spearman'], 2)} \\\\")
    lines.append(r"\midrule")
    for base, blab in [("base_median", "Константа (мед.)"),
                       ("base_mean", "Константа (ср.)")]:
        for rec in recs:
            r_ = rec["results"][base]
            lines.append(
                f"{rec['protocol'].key.upper()} & {blab} & --- & --- & "
                f"{fmt(r_['test']['MAE'], 1)} & {fmt(r_['test']['MAPE'], 0)} & "
                f"{fmt(r_['test']['MAPE_all'], 0)} & {fmt(r_['test']['RMSE'], 1)} & "
                f"{fmt(r_['test']['R2'], 2)} & --- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_best.tex", lines)

    # --- Таблица 7: прежняя модель против новой ---
    new3 = rbt[THIRD_TEST_NAME]
    new2 = rbt[HOLDOUT_TEST_NAME]
    b3 = new3["results"][new3["best_key"]]
    b2 = new2["results"][new2["best_key"]]

    def _ref_row(label, m3, m2):
        return (f"{label} & {fmt(m3['MAE'], 1)} & {fmt(m3['MAPE'], 0)} & "
                f"{fmt(m3['R2'], 2)} & {fmt(m3.get('rho', np.nan), 2)} & "
                f"{fmt(m2['MAE'], 1)} & {fmt(m2['MAPE'], 0)} & "
                f"{fmt(m2['R2'], 2)} & {fmt(m2.get('rho', np.nan), 2)} \\\\")

    ref3 = dict(ref["results"][THIRD_TEST_NAME]["metrics"],
                rho=ref["results"][THIRD_TEST_NAME]["spearman"])
    ref2 = dict(ref["results"][HOLDOUT_TEST_NAME]["metrics"],
                rho=ref["results"][HOLDOUT_TEST_NAME]["spearman"])
    refc3 = dict(ref["const_median"]["results"][THIRD_TEST_NAME], rho=np.nan)
    refc2 = dict(ref["const_median"]["results"][HOLDOUT_TEST_NAME], rho=np.nan)
    b3d = dict(b3["test"], rho=b3["test_spearman"])
    b2d = dict(b2["test"], rho=b2["test_spearman"])
    c3m = dict(new3["results"]["base_median"]["test"], rho=np.nan)
    c3a = dict(new3["results"]["base_mean"]["test"], rho=np.nan)
    c2m = dict(new2["results"]["base_median"]["test"], rho=np.nan)
    c2a = dict(new2["results"]["base_mean"]["test"], rho=np.nan)

    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Прежняя модель (Lasso-max, обучение только на Исп. 1, "
             r"$C=250$) против новых моделей LOTO}\label{tab:reference}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{p{3.9cm} rrrr rrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{Тест — Исп. 3} & "
             r"\multicolumn{4}{c}{Тест — Исп. 2} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"Модель & MAE & MAPE & $R^2$ & $\rho$ & MAE & MAPE & $R^2$ & $\rho$ \\",
             r"\midrule"]
    lines.append(_ref_row("Старая Lasso-max ($C=250$)", ref3, ref2))
    lines.append(_ref_row("Старая константа (медиана Исп. 1)", refc3, refc2))
    lines.append(_ref_row(f"Новая лучшая на Исп. 3 (P1): {_short(new3['best_key'])}",
                          b3d, {k: np.nan for k in ("MAE", "MAPE", "R2", "rho")}))
    if new3.get("best_overall_key") and new3["best_overall_key"] != new3["best_key"]:
        bo3 = new3["results"][new3["best_overall_key"]]
        bo3d = dict(bo3["test"], rho=bo3["test_spearman"])
        lines.append(_ref_row(
            f"Новая лучшая по подшипникам (P1): {_short(new3['best_overall_key'])}",
            bo3d, {k: np.nan for k in ("MAE", "MAPE", "R2", "rho")}))
    lines.append(_ref_row(f"Новая лучшая на Исп. 2 (P2): {_short(new2['best_key'])}",
                          {k: np.nan for k in ("MAE", "MAPE", "R2", "rho")}, b2d))
    lines.append(_ref_row("Новая константа (медиана)", c3m, c2m))
    lines.append(_ref_row("Новая константа (среднее)", c3a, c2a))
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_reference.tex", lines)

    # --- Таблица 8: гиперпараметры лучших моделей ---
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Гиперпараметры лучших моделей каждого сплита LOTO}"
             r"\label{tab:hyper}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{p{1.2cm}p{3.4cm}cp{4.2cm}rrr}", r"\toprule",
             r"Сплит & Модель & Призн. & Гиперпараметры & $p_{\text{эф}}$ & "
             r"MAE КВ, ч & MAPE КВ, \% \\", r"\midrule"]
    for rec in recs:
        key = rec["best_key"]
        r_ = rec["results"][key]
        lines.append(
            f"{rec['protocol'].key.upper()} & {_short(key)} & {r_['feats']} & "
            f"{_describe_params(r_['params'])} & {r_['dof']} & "
            f"{fmt(r_['cv']['MAE'], 1)} & {fmt(r_['cv']['MAPE'], 0)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_hyper.tex", lines)

    # --- Таблица 9: бутстрэп коэффициентов итоговой модели P1 ---
    rec = rbt[THIRD_TEST_NAME]
    boot = rec["boot"]
    nz = [d for d in boot["summary"] if abs(d["coef_median"]) > 1e-9]
    rows = nz if nz else boot["summary"]
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Бутстрэп-оценки коэффициентов итоговой модели P1 "
             r"(95\,\%-ные интервалы)}\label{tab:coef}",
             r"\begin{tabular}{p{5.4cm}rrrr}", r"\toprule",
             r"Признак & Медиана & 2,5\,\% & 97,5\,\% & Доля $\beta>0$ \\",
             r"\midrule"]
    for d in rows[:12]:
        nm = (str(d["feature"]).replace("_", r"\_")
              .replace("^", r"\^{}"))
        lines.append(f"{nm} & {fmt(d['coef_median'], 3)} & {fmt(d['ci_lo'], 3)} & "
                     f"{fmt(d['ci_hi'], 3)} & {fmt(d['sign_pos'], 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("tab_coef.tex", lines)


# ---------------------------------------------------------------------------
# Макросы
# ---------------------------------------------------------------------------

PREFIX = {"p1": "Pone", "p2": "Ptwo", "p3": "Pthree"}
FAMCAP = {"max": "Max", "top3": "Top", "res_rul": "ResRul",
          "res_cap": "ResCap", "res_log": "ResLog", "per_bearing": "Per"}


def make_macros(recs: list[dict], ref: dict) -> None:
    rbt = _rec_by_test(recs)
    macros: list[tuple[str, str]] = []

    def add(name: str, value) -> None:
        macros.append((name, str(value)))

    # данные
    per = recs[0]["data_summary"]["per_test"]
    raw = recs[0]["data_summary"].get("raw_per_test", per)
    add("CalibRecords", recs[0]["data_summary"].get("calibration_records",
                                                    CALIBRATION_RECORDS))
    add("CalibLast", int(recs[0]["data_summary"].get(
        "calibration_records", CALIBRATION_RECORDS)) - 1)
    for t in (TRAIN_TEST_NAME, HOLDOUT_TEST_NAME, THIRD_TEST_NAME):
        suf = TEST_SUFFIX[t]
        add(f"NTest{suf}", raw[t]["n"])
        add(f"DurTest{suf}", fmt(raw[t]["dur_h"], 1))
        add(f"RulMedTest{suf}", fmt(raw[t]["rul_median"], 1))
        add(f"RulMeanTest{suf}", fmt(raw[t]["rul_mean"], 1))
        add(f"RulMaxTest{suf}", fmt(raw[t]["rul_max"], 1))
        add(f"NModelTest{suf}", per[t]["n"])

    add("NProtocols", len(recs))
    add("NFeaturesMax", 9)
    add("NFeaturesTop", 9)
    add("NFeaturesPer", 36)
    add("NModelsAll", len(recs[0]["results"]))

    # по каждому сплиту
    for rec in recs:
        pre = PREFIX[rec["protocol"].key]
        ms = rec["data_summary"]
        add(pre + "TrainNames", ", ".join(str(int(t[0])) for t in ms["train_names"]))
        add(pre + "TestName", TEST_RU[ms["test_name"]])
        add(pre + "NTrain", ms["n_train"])
        add(pre + "NTest", ms["n_test"])
        add(pre + "TrainMed", fmt(ms["rul_median_train"], 1))
        add(pre + "TestMed", fmt(ms["rul_median_test"], 1))
        add(pre + "TestMean", fmt(ms["rul_mean_test"], 1))
        add(pre + "TestDur", fmt(ms["dur_test_h"], 1))

        best = rec["results"][rec["best_key"]]
        add(pre + "BestName", best["name"])
        add(pre + "BestMAE", fmt(best["test"]["MAE"], 1))
        add(pre + "BestMAPE", fmt(best["test"]["MAPE"], 0))
        add(pre + "BestRtwo", fmt(best["test"]["R2"], 2))
        add(pre + "BestRho", fmt(best["test_spearman"], 2))
        add(pre + "BestShort", _short(rec["best_key"]))
        add(pre + "BestHyper", _describe_params(best["params"]))
        add(pre + "BestNFeat", best["feats"])
        add(pre + "BestDof", best["dof"])
        add(pre + "BestNonzero", max(best["dof"] - 1, 0))
        add(pre + "CVMAE", fmt(best["cv"]["MAE"], 1))
        add(pre + "CVMAEStd", fmt(best["cv"]["MAE_std"], 1))
        add(pre + "CVMAPE", fmt(best["cv"]["MAPE"], 0))
        add(pre + "CVMAPEStd", fmt(best["cv"]["MAPE_std"], 0))
        add(pre + "TestMAE", fmt(best["test"]["MAE"], 1))
        add(pre + "TestMAPE", fmt(best["test"]["MAPE"], 0))
        add(pre + "TestMAPEAll", fmt(best["test"]["MAPE_all"], 0))
        add(pre + "TestRMSE", fmt(best["test"]["RMSE"], 1))
        add(pre + "TestRtwo", fmt(best["test"]["R2"], 2))
        add(pre + "TestRho", fmt(best["test_spearman"], 2))

        # константы
        for base, blab in (("base_median", "Median"), ("base_mean", "Mean")):
            r_ = rec["results"][base]["test"]
            add(pre + "Const" + blab + "MAE", fmt(r_["MAE"], 1))
            add(pre + "Const" + blab + "MAPE", fmt(r_["MAPE"], 0))
            add(pre + "Const" + blab + "Rtwo", fmt(r_["R2"], 2))

        rc = rec.get("resid_corr") or {}
        add(pre + "ResidRhoPred", fmt(rc.get("rho_pred", np.nan), 2))
        add(pre + "ResidRhoRms", fmt(rc.get("rho_max_rms_logrel", np.nan), 2))
        add(pre + "ResidRhoKurt", fmt(rc.get("rho_max_kurt", np.nan), 2))

        # лучшие семейств
        for fam, cap in FAMCAP.items():
            key = rec["family_best"].get(fam)
            if key is None:
                add(pre + "Fam" + cap + "Name", "---")
                add(pre + "Fam" + cap + "MAPE", "---")
                add(pre + "Fam" + cap + "MAE", "---")
                add(pre + "Fam" + cap + "Hyper", "---")
                add(pre + "Fam" + cap + "BeatMean", "---")
                continue
            r_ = rec["results"][key]["test"]
            add(pre + "Fam" + cap + "Name", _short(key))
            add(pre + "Fam" + cap + "MAPE", fmt(r_["MAPE"], 0))
            add(pre + "Fam" + cap + "MAE", fmt(r_["MAE"], 1))
            add(pre + "Fam" + cap + "Hyper",
                _describe_params(rec["results"][key]["params"]))
            mean_mae = rec["results"]["base_mean"]["test"]["MAE"]
            add(pre + "Fam" + cap + "BeatMean",
                "да" if r_["MAE"] < mean_mae else "нет")

        # лучшая модель семейства именно на тесте (оракул; не используется
        # для выбора, но показывает достижимый на этом испытании уровень)
        for fam, cap in FAMCAP.items():
            key = _family_test_best(rec["results"], fam)
            if key is None:
                continue
            r_ = rec["results"][key]["test"]
            add(pre + "TestFam" + cap + "Name", _short(key))
            add(pre + "TestFam" + cap + "MAE", fmt(r_["MAE"], 1))
            add(pre + "TestFam" + cap + "MAPE", fmt(r_["MAPE"], 0))
            add(pre + "TestFam" + cap + "Rtwo", fmt(r_["R2"], 2))

        _ks = [k for k, v in rec["results"].items() if v["family"] != "const"]
        _kb = min(_ks, key=lambda k: (rec["results"][k]["test"]["MAE"],
                                      rec["results"][k]["test"]["MAPE"]))
        _rb = rec["results"][_kb]["test"]
        add(pre + "TestOverallName", _short(_kb))
        add(pre + "TestOverallMAE", fmt(_rb["MAE"], 1))
        add(pre + "TestOverallMAPE", fmt(_rb["MAPE"], 0))
        add(pre + "TestOverallRtwo", fmt(_rb["R2"], 2))

        # лучшая модель среди всех (включая конфигурацию А) и отдельно
        # лучшая канало-специфичная модель
        for tag, kk in (("Overall", rec.get("best_overall_key")),
                        ("Per", rec.get("best_perbearing_key"))):
            if kk is None:
                add(pre + tag + "Name", "---")
                add(pre + tag + "MAE", "---")
                add(pre + tag + "MAPE", "---")
                add(pre + tag + "Rtwo", "---")
                add(pre + tag + "Rho", "---")
                add(pre + tag + "NFeat", "---")
                add(pre + tag + "Dof", "---")
                add(pre + tag + "Hyper", "---")
                add(pre + tag + "BeatMean", "---")
                add(pre + tag + "GainMedian", "---")
                add(pre + tag + "GainMean", "---")
                continue
            rr = rec["results"][kk]
            add(pre + tag + "Name", _short(kk))
            add(pre + tag + "MAE", fmt(rr["test"]["MAE"], 1))
            add(pre + tag + "MAPE", fmt(rr["test"]["MAPE"], 0))
            add(pre + tag + "Rtwo", fmt(rr["test"]["R2"], 2))
            add(pre + tag + "Rho", fmt(rr["test_spearman"], 2))
            add(pre + tag + "NFeat", rr["feats"])
            add(pre + tag + "Dof", rr["dof"])
            add(pre + tag + "Hyper", _describe_params(rr["params"]))
            add(pre + tag + "BeatMean",
                "да" if rr["test"]["MAE"]
                < rec["results"]["base_mean"]["test"]["MAE"] else "нет")
            add(pre + tag + "GainMedian", fmt(
                rec["results"]["base_median"]["test"]["MAE"]
                / rr["test"]["MAE"], 2))
            add(pre + tag + "GainMean", fmt(
                rec["results"]["base_mean"]["test"]["MAE"]
                / rr["test"]["MAE"], 2))

        # выигрыш относительно констант
        cm = rec["results"]["base_median"]["test"]["MAE"]
        ca = rec["results"]["base_mean"]["test"]["MAE"]
        add(pre + "GainMedian", fmt(cm / best["test"]["MAE"], 2))
        add(pre + "GainMean", fmt(ca / best["test"]["MAE"], 2))
        add(pre + "BeatMedian", "да" if best["test"]["MAE"] < cm else "нет")
        add(pre + "BeatMean", "да" if best["test"]["MAE"] < ca else "нет")

    # агрегации: MAPE лучших max/top3 по тестам
    for t in (TRAIN_TEST_NAME, HOLDOUT_TEST_NAME, THIRD_TEST_NAME):
        suf = TEST_SUFFIX[t]
        rec = rbt[t]
        add("AggMaxMAPE" + suf, fmt(_fam_value(rec, "max", "MAPE"), 0))
        add("AggTopMAPE" + suf, fmt(_fam_value(rec, "top3", "MAPE"), 0))
        add("AggMaxMAE" + suf, fmt(_fam_value(rec, "max", "MAE"), 1))
        add("AggTopMAE" + suf, fmt(_fam_value(rec, "top3", "MAE"), 1))
        add("PerMAPE" + suf, fmt(_fam_value(rec, "per_bearing", "MAPE"), 0))

    # референс
    add("RefAlpha", fmt(ref["params"].get("regressor__m__alpha", np.nan), 4))
    for t, lab in ((HOLDOUT_TEST_NAME, "TestTwo"),
                   (THIRD_TEST_NAME, "TestThree")):
        m = ref["results"][t]["metrics"]
        add("Ref" + lab + "MAE", fmt(m["MAE"], 1))
        add("Ref" + lab + "MAPE", fmt(m["MAPE"], 0))
        add("Ref" + lab + "Rtwo", fmt(m["R2"], 2))
        add("Ref" + lab + "Rho", fmt(ref["results"][t]["spearman"], 2))
        cm = ref["const_median"]["results"][t]
        add("RefConstMedian" + lab + "MAE", fmt(cm["MAE"], 1))
        add("RefConstMedian" + lab + "MAPE", fmt(cm["MAPE"], 0))
        add("RefConstMedian" + lab + "Rtwo", fmt(cm["R2"], 2))

    # ключевые ответы
    rec3 = rbt[THIRD_TEST_NAME]
    b3 = rec3["results"][rec3["best_key"]]
    add("RefOldVsNewGain", fmt(
        ref["results"][THIRD_TEST_NAME]["metrics"]["MAE"] / b3["test"]["MAE"], 2))
    add("RefOldVsNewMAPEGain", fmt(
        ref["results"][THIRD_TEST_NAME]["metrics"]["MAPE"] / b3["test"]["MAPE"], 2))

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros]
    (TAB_DIR / "macros.tex").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Основной сценарий
# ---------------------------------------------------------------------------

def main(only_tables: bool = False) -> None:
    if only_tables:
        emit_tables()
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(FIG_DIR.glob("*.pdf")) + list(TAB_DIR.glob("*.tex")):
        old.unlink()

    df_raw = pd.read_csv(FEATURES_CSV, parse_dates=["t_start"])
    df, feats_a, feats_b, feats_v = prepare_features(df_raw)
    tests_full = {t: df[df["test"] == t].reset_index(drop=True)
                  for t in (TRAIN_TEST_NAME, HOLDOUT_TEST_NAME, THIRD_TEST_NAME)}
    # Калибровочный участок (первые CALIBRATION_RECORDS записей каждого
    # испытания) исключается из всех этапов моделирования: обучения,
    # кросс-валидации, отложенного теста и расчёта y_base.
    tests = {t: g.iloc[CALIBRATION_RECORDS:].reset_index(drop=True)
             for t, g in tests_full.items()}

    recs = [run_protocol(proto, tests, feats_a, feats_b, feats_v,
                         full_tests=tests_full)
            for proto in PROTOCOLS]
    ref = run_reference(tests, feats_b)

    # бутстрэп и остатки для лучшей модели P1 (тест — испытание 3)
    rec3 = _rec_by_test(recs)[THIRD_TEST_NAME]
    key3 = rec3.get("best_overall_key") or rec3["best_key"]
    best_model, Xtr, ytr, Xte, yte, pred = rec3["fitted"][key3]
    feats_map = {"A": feats_a, "B": feats_b, "V": feats_v}
    main_feats = feats_map[rec3["results"][key3]["cfg"]]
    rec3["boot"] = bootstrap_coefficients(best_model, Xtr, ytr, main_feats)
    rec3["resid_corr"] = residual_diagnostics(
        tests[THIRD_TEST_NAME], yte, pred, feats_b)

    make_figures(recs, ref, tests, feats_b, full_tests=tests_full)
    make_tables(recs, ref)
    make_macros(recs, ref)

    def strip(rec: dict) -> dict:
        return {
            "key": rec["protocol"].key,
            "title": rec["protocol"].title,
            "train_names": list(rec["protocol"].train_names),
            "test_name": rec["protocol"].test_name,
            "best_key": rec["best_key"],
            "best_overall_key": rec.get("best_overall_key"),
            "best_perbearing_key": rec.get("best_perbearing_key"),
            "k_min": rec["k_min"],
            "thr_1se": rec["thr_1se"],
            "within_1se": rec["within_1se"],
            "family_best": rec["family_best"],
            "results": rec["results"],
            "data_summary": rec["data_summary"],
            "boot_summary": rec.get("boot", {}).get("summary", []),
            "resid_corr": rec.get("resid_corr", {}),
        }

    out = {
        "protocols": [strip(r) for r in recs],
        "reference": {
            "params": ref["params"],
            "results": ref["results"],
            "const_median": ref["const_median"],
        },
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                       default=_pyval), encoding="utf-8")
    print("Готово: таблицы, рисунки и макросы записаны.")


def emit_tables() -> None:
    """Перезапись таблиц и макросов по сохранённому results.json."""
    d = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    class _P:
        def __init__(self, key, title, train_names, test_name):
            self.key = key
            self.title = title
            self.train_names = tuple(train_names)
            self.test_name = test_name

    recs = []
    for r in d["protocols"]:
        rec = dict(r)
        rec["protocol"] = _P(r["key"], r["title"], r["train_names"],
                             r["test_name"])
        rec["boot"] = {"summary": r.get("boot_summary", [])}
        recs.append(rec)
    make_tables(recs, d["reference"])
    make_macros(recs, d["reference"])
    print("Готово: таблицы и макросы перезаписаны по results.json.")


if __name__ == "__main__":
    import sys
    main(only_tables="tables" in sys.argv)
