# -*- coding: utf-8 -*-
"""Эксперименты задачи 5 (вариант 23, UCR Wafer).

Порядок:
  1. аудит и разбиение (официальный train/test UCR);
  2. контрольные методы: логистическая регрессия по ряду и агрегатам,
     обычная 1D CNN без остаточных связей;
  3. перебор скорости обучения / weight decay (OOF-фолды trunk);
  4. финалы: ResNet1D с остаточными связями при нескольких seed, порог по OOF;
  5. отключение компонента: без остаточных связей / без ствола / с SE;
  6. class_weight: с весами и без;
  7. контроль утечки: перемешанные метки;
  8. обобщённые средние сигналы (средний ряд двух классов);
  9. разбор ошибок с физической интерпретацией и стоимость ошибки.

Порог и гиперпараметры выбираются ТОЛЬКО внутри обучающей части (out-of-fold
по фолдам); тестовая часть используется один раз — для итоговой оценки.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (ABLATIONS, BATCH_SIZE, LR_GRID, MAX_EPOCHS, OOF_EPOCHS,
                    OOF_PATIENCE, PATIENCE, RANDOM_STATE, THRESHOLD_GRID,
                    TRAIN_SEEDS, WD_GRID)
from data import (aggregate_matrix, apply_scaler, audit, fit_scaler,
                  inner_split, load_data, physics_matrix)
from train import (TrainConfig, choose_threshold_by_f1, curves, make_model,
                   metrics_at_threshold, n_parameters, predict_proba,
                   sweep_thresholds, threshold_metrics, train_classifier)
from utils import save_json


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def _trunk_val(folds) -> tuple[np.ndarray, np.ndarray]:
    """Внутреннее разбиение обучающей части: 4/5 train — обучение, 1/5 — валидация.

    Первый OOF-фолд используется как валидация, остальные четыре — как
    обучение. Пересечения нет: fold[0][1] не входит в fold[k][1] для k>0.
    """
    va = folds[0][1]
    tr = np.sort(np.concatenate([folds[k][1] for k in range(1, len(folds))]))
    return tr, va


def _ms(values) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}


def _f1(y, p, thr) -> float:
    return float(f1_score(y, (p >= thr).astype(int), pos_label=1,
                          zero_division=0))


def oof_proba(make_est, X: np.ndarray, y: np.ndarray, folds) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        est = make_est()
        est.fit(X[tr], y[tr])
        oof[va] = est.predict_proba(X[va])[:, 1]
    if np.isnan(oof).any():
        raise RuntimeError("В OOF-вероятностях остались пропуски")
    return oof


def _mean_history(hist_list: list[dict]) -> dict:
    n = max(len(h["epoch"]) for h in hist_list)
    out = {"epoch": list(range(1, n + 1))}
    for k in ("train_loss", "val_loss", "val_pr_auc", "val_roc_auc"):
        mean, std = [], []
        for i in range(n):
            vals = [h[k][i] for h in hist_list if i < len(h[k])]
            mean.append(float(np.mean(vals)))
            std.append(float(np.std(vals)))
        out[k] = mean
        out[k + "_std"] = std
    out["train_seconds_mean"] = float(np.mean(
        [h["epoch_time"].__len__() and sum(h["epoch_time"]) for h in hist_list]))
    return out


def evaluate_final(Xtr, ytr, Xte, yte, folds, cfg: TrainConfig,
                   seeds: list[int], prototype: bool = False) -> dict:
    """Обучение при нескольких seed, порог по OOF на обучающей части.

    Если ``prototype`` — обучаем один «эталонный» прогон на trunk и возвращаем
    его вместе с кривыми обучения и усреднёнными OOF оценками.
    Возвращает словарь со сводкой; тест используется только для оценки после
    выбора порога.
    """
    trunk_tr, trunk_va = _trunk_val(folds)
    # OOF: обучение на остальных фолдах, порог — по OOF обучающей части.
    # Для 5 OOF-моделей берётся короткий бюджет (не более OOF_EPOCHS),
    # чтобы не растягивать подбор порога; плато достигается намного раньше.
    oof_cfg = replace(cfg, epochs=min(cfg.epochs, OOF_EPOCHS),
                      patience=min(cfg.patience, OOF_PATIENCE))
    oof = np.zeros(len(Xtr))
    for tr, va in folds:
        oof[va] = predict_proba(
            train_classifier(Xtr[tr], ytr[tr], Xtr[va], ytr[va],
                             replace(oof_cfg, seed=seeds[0]))["model"], Xtr[va])
    thr, oof_metrics = choose_threshold_by_f1(ytr, oof, THRESHOLD_GRID)

    hist_list, test_evals, rows = [], [], []
    proba_te, models = [], []
    curve_val = None
    for s in seeds:
        out = train_classifier(Xtr[trunk_tr], ytr[trunk_tr], Xtr[trunk_va],
                               ytr[trunk_va], replace(cfg, seed=s))
        p_te = predict_proba(out["model"], Xte)
        models.append(out["model"])
        proba_te.append(p_te)
        hist_list.append(out["history"])
        if prototype and s == seeds[0]:
            curve_val = out["history"]
        ev = threshold_metrics(yte, p_te, thr)
        test_evals.append(ev)
        rows.append({
            "seed": s, "best_epoch": out["best_epoch"],
            "stopped_epoch": out["stopped_epoch"],
            "train_seconds": out["train_seconds"],
            "n_parameters": out["n_parameters"],
            "val_pr_auc": float(out["best_val_score"]),
            "test": {k: ev[k] for k in ("pr_auc", "roc_auc", "f1_positive",
                                        "recall", "precision",
                                        "balanced_accuracy")},
        })

    p_ens = np.mean(proba_te, axis=0)
    ens_ev = threshold_metrics(yte, p_ens, thr)
    summary = {}
    for k in ("pr_auc", "roc_auc", "f1_positive", "f1_macro", "precision",
              "recall", "specificity", "balanced_accuracy", "accuracy"):
        summary[k] = _ms([e[k] for e in test_evals])
    summary["missed_defect"] = _ms([e["missed_defect"] for e in test_evals])
    summary["false_alarm"] = _ms([e["false_alarm"] for e in test_evals])
    summary["val_pr_auc"] = _ms([r["val_pr_auc"] for r in rows])
    summary["train_seconds"] = _ms([r["train_seconds"] for r in rows])
    summary["best_epoch"] = _ms([r["best_epoch"] for r in rows])
    summary["stopped_epoch"] = _ms([r["stopped_epoch"] for r in rows])
    summary["n_seeds"] = len(seeds)
    summary["n_parameters"] = int(rows[0]["n_parameters"])
    summary["threshold"] = float(thr)
    summary["oof_f1_at_thr"] = float(oof_metrics["f1_positive"])
    summary["oof_pr_auc"] = float(average_precision_score(ytr, oof))
    summary["rows"] = rows
    summary["ensemble"] = ens_ev
    summary["ensemble_curves"] = curves(yte, p_ens)
    summary["ensemble_threshold_sweep"] = sweep_thresholds(yte, p_ens,
                                                           THRESHOLD_GRID)
    summary["oof_threshold_sweep"] = sweep_thresholds(ytr, oof, THRESHOLD_GRID)
    summary["history_mean"] = _mean_history(hist_list)
    return {"summary": summary, "models": models, "prob_test": p_ens,
            "oof": oof, "threshold": thr, "curve_val": curve_val}


# ---------------------------------------------------------------------------
# Контрольные методы
# ---------------------------------------------------------------------------
def _logreg_estimator():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, C=1.0,
                                   class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ])


def run_logreg(Xtr, ytr, Xte, yte, pairs: dict, folds) -> dict:
    """Логистическая регрессия по ряду и по агрегатам.

    Стандартизация внутри Pipeline.fit — оценивается только на обучении.
    """
    results = {}
    for key, (A, B) in pairs.items():
        t0 = time.perf_counter()
        est = _logreg_estimator()
        est.fit(A, ytr)
        fit_time = time.perf_counter() - t0
        oof = oof_proba(_logreg_estimator, A, ytr, folds)
        thr, oof_metrics = choose_threshold_by_f1(ytr, oof, THRESHOLD_GRID)
        p_te = est.predict_proba(B)[:, 1]
        ev = threshold_metrics(yte, p_te, thr)
        ev["train_seconds"] = fit_time
        ev["n_parameters"] = int(est.named_steps["clf"].coef_.size +
                                 est.named_steps["clf"].intercept_.size)
        ev["oof_f1_at_thr"] = float(oof_metrics["f1_positive"])
        ev["oof_pr_auc"] = float(average_precision_score(ytr, oof))
        ev["curves"] = curves(yte, p_te)
        ev["threshold_sweep"] = sweep_thresholds(yte, p_te, THRESHOLD_GRID)
        ev["prob_test"] = p_te
        results[key] = ev
    return results


# ---------------------------------------------------------------------------
# Полный анализ
# ---------------------------------------------------------------------------
def run_analysis(smoke: bool = False) -> tuple[dict, dict]:
    t_all = time.perf_counter()
    data = load_data()
    Xtr_raw, ytr = data["X_train"], data["y_train"]
    Xte_raw, yte = data["X_test"], data["y_test"]

    mu, sd = fit_scaler(Xtr_raw)
    Xtr = apply_scaler(Xtr_raw, mu, sd)
    Xte = apply_scaler(Xte_raw, mu, sd)

    Xtr_agg, agg_names = aggregate_matrix(Xtr_raw)
    Xte_agg, _ = aggregate_matrix(Xte_raw)
    Xtr_phy, phy_names = physics_matrix(Xtr_raw)
    Xte_phy, _ = physics_matrix(Xte_raw)

    folds = inner_split(ytr, n_folds=5, seed=RANDOM_STATE)
    audit_res = audit(data)
    audit_res["fold_sizes"] = [int(len(v)) for _, v in folds]
    audit_res["fold_val_abnormal"] = [int(ytr[v].sum()) for _, v in folds]
    audit_res["aggregate_names"] = agg_names
    audit_res["physics_names"] = phy_names
    audit_res["n_aggregate"] = len(agg_names)
    audit_res["n_physics"] = len(phy_names)

    seeds = TRAIN_SEEDS[:2] if smoke else TRAIN_SEEDS[:3]
    epochs = 3 if smoke else MAX_EPOCHS
    patience = 2 if smoke else PATIENCE
    lr_grid = LR_GRID[:1] if smoke else LR_GRID
    wd_grid = WD_GRID[:1] if smoke else WD_GRID
    # в режиме smoke эпохи урезаны; терпение не может быть больше бюджета
    hp_patience_val = max(1, min(patience, epochs // 2))

    results: dict = {"audit": audit_res}
    trunk_tr, trunk_va = _trunk_val(folds)

    # 1. Контрольные методы ---------------------------------------------------
    print("Контрольный метод 1: логистическая регрессия")
    lr_pairs = {
        "raw": (Xtr, Xte),
        "aggregates": (Xtr_agg, Xte_agg),
        "physics": (np.hstack([Xtr_agg, Xtr_phy]),
                    np.hstack([Xte_agg, Xte_phy])),
    }
    results["logreg"] = run_logreg(Xtr, ytr, Xte, yte, lr_pairs, folds)

    # 2. Перебор lr и weight decay (одинаковый бюджет на тех же фолдах) ------
    print("Перебор гиперпараметров ResNet1D (OOF-фолды train)")
    hp_rows = []
    for lr in lr_grid:
        for wd in wd_grid:
            cfg = TrainConfig(variant="resnet", lr=lr, weight_decay=wd,
                              batch_size=BATCH_SIZE, epochs=epochs,
                              patience=patience, seed=RANDOM_STATE)
            out = train_classifier(Xtr[trunk_tr], ytr[trunk_tr],
                                   Xtr[trunk_va], ytr[trunk_va], cfg)
            hp_rows.append({
                "lr": lr, "weight_decay": wd,
                "val_pr_auc": float(out["best_val_score"]),
                "best_epoch": out["best_epoch"],
                "stopped_epoch": out["stopped_epoch"],
                "train_seconds": out["train_seconds"],
                "n_parameters": n_parameters(make_model("resnet")),
            })
            print(f"  lr={lr} wd={wd}: val PR-AUC={out['best_val_score']:.3f}")
    best_hp = max(hp_rows, key=lambda r: (r["val_pr_auc"],
                                          -abs(np.log10(r["lr"] / 2e-3))))
    results["hyper"] = {"rows": hp_rows, "selected": best_hp}

    base_cfg = TrainConfig(variant="resnet", lr=best_hp["lr"],
                           weight_decay=best_hp["weight_decay"],
                           batch_size=BATCH_SIZE, epochs=epochs,
                           patience=patience)

    # 3. Финальный ResNet1D ---------------------------------------------------
    print("Финальный ResNet1D (residual), несколько seed")
    fin = evaluate_final(Xtr, ytr, Xte, yte, folds, base_cfg, seeds,
                         prototype=True)
    results["resnet"] = fin["summary"]

    # 4. Контрольный метод 2: 1D CNN без остаточных связей --------------------
    print("Контрольный метод 2: 1D CNN без остаточных связей")
    cnn = evaluate_final(Xtr, ytr, Xte, yte, folds, replace(base_cfg,
                          variant="no_residual"), seeds)
    results["cnn_baseline"] = cnn["summary"]

    # 5. Отключение компонента: остаточные связи, ствол, SE -------------------
    print("Эксперименты с отключением компонента")
    abl: dict = {"resnet": fin["summary"],
                 "no_residual": cnn["summary"]}
    abl_ctx: dict = {"resnet": fin, "no_residual": cnn}
    for variant in ("no_stem", "no_se"):
        out = evaluate_final(Xtr, ytr, Xte, yte, folds,
                             replace(base_cfg, variant=variant), seeds)
        abl[variant] = out["summary"]
        abl_ctx[variant] = out
        print(f"  {variant}: test PR-AUC={out['summary']['pr_auc']['mean']:.3f}")
    results["ablation"] = abl

    # 6. class_weight: с весами и без ----------------------------------------
    print("Эффект весов классов")
    cw: dict = {}
    cw_ctx = {}
    for key, use in (("weighted", True), ("unweighted", False)):
        out = evaluate_final(Xtr, ytr, Xte, yte, folds,
                             replace(base_cfg, class_weight=use), seeds)
        cw[key] = out["summary"]
        cw_ctx[key] = out
        print(f"  {key}: test PR-AUC={out['summary']['pr_auc']['mean']:.3f}, "
              f"F1={out['summary']['f1_positive']['mean']:.3f}")
    results["class_weight"] = cw

    # 7. Контроль утечки: перемешанные метки ---------------------------------
    print("Контроль: перемешанные метки")
    rng = np.random.default_rng(RANDOM_STATE)
    y_shuf = ytr.copy()
    rng.shuffle(y_shuf)
    shuf = train_classifier(Xtr[trunk_tr], y_shuf[trunk_tr], Xtr[trunk_va],
                            y_shuf[trunk_va], replace(base_cfg, seed=RANDOM_STATE))
    p_shuf = predict_proba(shuf["model"], Xte)
    # порог тоже выбирается на перемешанных метках (по trunk), как в рабочем сценарии
    p_shuf_trunk = predict_proba(shuf["model"], Xtr[trunk_va])
    shuf_thr, _ = choose_threshold_by_f1(y_shuf[trunk_va], p_shuf_trunk,
                                         THRESHOLD_GRID)
    shuf_ev = threshold_metrics(yte, p_shuf, shuf_thr)
    results["sanity"] = {
        "shuffled": shuf_ev,
        "train_accuracy_shuffled": float(np.mean(
            (predict_proba(shuf["model"], Xtr[trunk_tr]) >= 0.5) ==
            y_shuf[trunk_tr])),
        "train_pr_auc_shuffled": float(shuf["best_val_score"]),
        "test_abnormal_share": float(yte.mean()),
        "majority_accuracy": float(max(yte.mean(), 1 - yte.mean())),
    }

    # 8. Обобщённые сигналы (для обязательного предметного графика) ----------
    mean_curves = _mean_curves(Xtr_raw, ytr, Xte_raw, yte)

    # 9. Разбор ошибок --------------------------------------------------------
    print("Разбор ошибок")
    p_ens = fin["prob_test"]
    thr = fin["threshold"]
    pred = (p_ens >= thr).astype(int)
    err = _pick_errors(yte, p_ens, thr, Xte_raw)
    results["error_cases"] = err["meta"]
    results["n_common_mistakes"] = int(np.sum(pred != yte))
    results["cost"] = _cost_analysis(yte, p_ens, thr)
    results["threshold_choice"] = _threshold_choice_info(fin)

    print(f"Расчёты завершены за {time.perf_counter() - t_all:.1f} c")
    ctx = {
        "data": data, "Xtr_raw": Xtr_raw, "Xte_raw": Xte_raw, "ytr": ytr,
        "yte": yte, "mu": mu, "sd": sd, "folds": folds,
        "agg_names": agg_names, "phy_names": phy_names,
        "Xtr_agg": Xtr_agg, "Xte_agg": Xte_agg,
        "Xtr_phy": Xtr_phy, "Xte_phy": Xte_phy,
        "fin": fin, "cnn": cnn, "logreg": results["logreg"], "abl": abl,
        "abl_ctx": abl_ctx, "cw": cw, "cw_ctx": cw_ctx,
        "error_idx": err["idx"], "mean_curves": mean_curves,
        "total_seconds": time.perf_counter() - t_all,
    }
    return results, ctx


def _mean_curves(Xtr, ytr, Xte, yte) -> dict:
    """Средний ряд каждого класса и его разброс (полоса ± СКО по точкам)."""
    out = {}
    for key, X, y in (("train", Xtr, ytr), ("test", Xte, yte)):
        for c in (0, 1):
            m = X[y == c]
            out[f"{key}_mean_{c}"] = m.mean(axis=0).tolist()
            out[f"{key}_std_{c}"] = m.std(axis=0).tolist()
            out[f"{key}_q25_{c}"] = np.percentile(m, 25, axis=0).tolist()
            out[f"{key}_q75_{c}"] = np.percentile(m, 75, axis=0).tolist()
    return out


def _threshold_choice_info(fin: dict) -> dict:
    s = fin["summary"]
    return {
        "chosen_threshold": s["threshold"],
        "oof_f1_at_thr": s["oof_f1_at_thr"],
        "default_0_5_f1": _f1_at_default(fin),
        "oof_pr_auc": s["oof_pr_auc"],
    }


def _f1_at_default(fin: dict) -> float:
    # оценка F1 при пороге 0.5 на тесте — только для сравнения, выбран порог OOF
    sweep = fin["summary"]["ensemble_threshold_sweep"]
    best = min(sweep, key=lambda r: abs(r["threshold"] - 0.5))
    return best["f1_positive"]


def _pick_errors(y, p, thr, X) -> dict:
    """Два типичных промаха: уверенный пропуск и уверенная ложная тревога."""
    pred = (p >= thr).astype(int)
    out = {"meta": [], "idx": {}}
    fn_idx = np.where((y == 1) & (pred == 0))[0]
    fp_idx = np.where((y == 0) & (pred == 1))[0]
    # если ошибок нет — берём граничные по вероятности случаи нужного класса
    if len(fn_idx):
        j = int(fn_idx[np.argmin(p[fn_idx])])
        kind = "missed_defect"
    else:
        j = int(np.where(y == 1)[0][np.argmin(p[y == 1])])
        kind = "weakest_defect"
    out["idx"]["missed"] = j
    out["meta"].append({"kind": kind, "index": j, "true": int(y[j]),
                        "prob": float(p[j]), "threshold": float(thr),
                        "signal": X[j].tolist()})
    if len(fp_idx):
        j = int(fp_idx[np.argmax(p[fp_idx])])
        kind = "false_alarm"
    else:
        j = int(np.where(y == 0)[0][np.argmax(p[y == 0])])
        kind = "weakest_normal"
    out["idx"]["alarm"] = j
    out["meta"].append({"kind": kind, "index": j, "true": int(y[j]),
                        "prob": float(p[j]), "threshold": float(thr),
                        "signal": X[j].tolist()})
    return out


def _cost_analysis(y, p, thr) -> dict:
    """Эксплуатационная цена ошибки: пропуск дефекта дороже ложной тревоги."""
    ev = metrics_at_threshold(y, p, thr)
    c_fn, c_fp = 10.0, 1.0
    return {
        "missed_defect": ev["missed_defect"],
        "false_alarm": ev["false_alarm"],
        "cost_ratio": c_fn / c_fp,
        "total_cost_at_thr": (ev["missed_defect"] * c_fn +
                              ev["false_alarm"] * c_fp),
        "cost_at_default": (metrics_at_threshold(y, p, 0.5)["missed_defect"]
                            * c_fn +
                            metrics_at_threshold(y, p, 0.5)["false_alarm"] * c_fp),
        "mean_score_abnormal": float(np.mean(p[y == 1])),
        "mean_score_normal": float(np.mean(p[y == 0])),
        "separation": float(np.mean(p[y == 1]) - np.mean(p[y == 0])),
    }


def main(smoke: bool = False) -> None:
    from config import FIG_DIR, PROC_DIR, RESULTS_JSON, TAB_DIR
    import figures
    import tables

    results, ctx = run_analysis(smoke=smoke)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    figures.make_figures(results, ctx)
    tables.make_tables(results, ctx)
    tables.make_macros(results, ctx)
    save_json(results, RESULTS_JSON)
    print(f"Готово: {RESULTS_JSON}")
