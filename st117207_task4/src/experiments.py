# -*- coding: utf-8 -*-
"""Эксперименты задачи 4: бейзлайны, переборы MLP, финалисты и контроль."""
from __future__ import annotations

import copy
import time
from dataclasses import replace

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import (ACTIVATIONS, ALL_BATCHES, BASE_ACTIVATION, BASE_BATCH,
                    BASE_HIDDEN, BASE_LR, BASE_OPTIMIZER, BASE_WD,
                    BATCH_SIZES, DEPTHS, LRS, N_CLASSES, OPTIMIZERS,
                    RANDOM_STATE, SEEDS, WEIGHT_DECAYS, WIDTHS)
from data import (audit, load_data, prior_matrix, split_indices,
                  split_sizes)
from train import (TrainConfig, batch_metric_table, metric_block,
                   predict_proba, train_classifier, train_regressor)
from utils import jsonable


def _masks(y: np.ndarray, batch: np.ndarray, tr, va, te) -> dict:
    return {
        "train": tr, "val": va, "test": te,
        "early": np.where(np.isin(batch, [1, 2, 3]))[0],
        "middle": np.where(np.isin(batch, [4, 5, 6]))[0],
        "late": np.where(np.isin(batch, [9, 10]))[0],
    }


def _eval(prob: np.ndarray, y: np.ndarray, batch: np.ndarray,
          tr, va, te) -> dict:
    masks = _masks(y, batch, tr, va, te)
    out = {k: metric_block(y[idx], prob[idx]) for k, idx in masks.items()}
    out["batch"] = batch_metric_table(y, batch, prob)
    return out


def _run_mlp(Xtr, ytr, Xval, yval, Xall, y, batch, tr, va, te,
             cfg: TrainConfig) -> dict:
    out = train_classifier(Xtr, ytr, Xval, yval, cfg)
    prob = predict_proba(out["model"], Xall)
    out["prob"] = prob
    out["eval"] = _eval(prob, y, batch, tr, va, te)
    return out


def _row(out: dict, **extra) -> dict:
    ev = out["eval"]
    return {
        "val_macro_f1": ev["val"]["macro_f1"],
        "val_balanced_accuracy": ev["val"]["balanced_accuracy"],
        "val_macro_auc": ev["val"]["macro_auc"],
        "test_macro_f1": ev["test"]["macro_f1"],
        "test_balanced_accuracy": ev["test"]["balanced_accuracy"],
        "test_macro_auc": ev["test"]["macro_auc"],
        "best_epoch": out["best_epoch"],
        "stopped_epoch": out["stopped_epoch"],
        "n_parameters": out["n_parameters"],
        **extra,
    }


def _compact(out: dict) -> dict:
    return {
        "seed": out["config"]["seed"],
        "config": out["config"],
        "eval": out["eval"],
        "best_epoch": out["best_epoch"],
        "stopped_epoch": out["stopped_epoch"],
        "n_parameters": out["n_parameters"],
    }


def _mean_std(values: list) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}


def _aggregate_seeds(rows: list[dict]) -> dict:
    splits = ["train", "val", "test", "early", "middle", "late"]
    keys = ["macro_f1", "balanced_accuracy", "macro_auc", "accuracy"]
    out = {s: {k: _mean_std([r["eval"][s][k] for r in rows])
               for k in keys} for s in splits}
    out["per_class_f1"] = {
        str(c): _mean_std([r["eval"]["test"]["per_class_f1"][c]
                           for r in rows]) for c in range(N_CLASSES)}
    out["batch"] = {
        str(b): {
            "macro_f1": _mean_std([r["eval"]["batch"][str(b)]["macro_f1"]
                                   for r in rows]),
            "balanced_accuracy": _mean_std(
                [r["eval"]["batch"][str(b)]["balanced_accuracy"]
                 for r in rows]),
            "macro_auc": _mean_std([r["eval"]["batch"][str(b)]["macro_auc"]
                                    for r in rows]),
        } for b in ALL_BATCHES}
    out["best_epoch"] = _mean_std([r["best_epoch"] for r in rows])
    out["stopped_epoch"] = _mean_std([r["stopped_epoch"] for r in rows])
    return out


def _norm_summary(rows: list[dict]) -> dict:
    return {
        "grad_start": _mean_std([r["history"]["grad_norm"][0] for r in rows]),
        "grad_end": _mean_std([r["history"]["grad_norm"][-1] for r in rows]),
        "weight_start": _mean_std([r["history"]["weight_norm"][0]
                                   for r in rows]),
        "weight_end": _mean_std([r["history"]["weight_norm"][-1]
                                 for r in rows]),
    }


def _baseline(name: str, model, Xtr, ytr, Xall, y, batch, tr, va, te,
              sample_weight=None) -> dict:
    t0 = time.perf_counter()
    if sample_weight is None:
        model.fit(Xtr, ytr)
    else:
        model.fit(Xtr, ytr, sample_weight=sample_weight)
    prob = model.predict_proba(Xall)
    fit_time = time.perf_counter() - t0
    ev = _eval(prob, y, batch, tr, va, te)
    return {"name": name, "model": model, "fit_time": fit_time,
            "eval": ev, "prob": prob}


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = np.where(cnt > 0, len(y) / (N_CLASSES * np.maximum(cnt, 1)), 0.0)
    return w[y]


def _sweep(Xtr, ytr, Xval, yval, Xall, y, batch, tr, va, te,
           base: TrainConfig, depth, width) -> dict:
    cfg = replace(base, hidden=tuple([width] * depth), seed=RANDOM_STATE)
    out = _run_mlp(Xtr, ytr, Xval, yval, Xall, y, batch, tr, va, te, cfg)
    return _row(out, depth=depth, width=width)


def _best(rows: list[dict], key: str = "val_macro_f1") -> dict:
    def rank(r):
        v = r.get(key)
        v = -np.inf if v is None else v
        return (v, -r.get("n_parameters", 0))
    return max(rows, key=rank)


def run_analysis(smoke: bool = False) -> tuple[dict, dict]:
    data = load_data()
    X, y, batch, conc = (data["X"], data["y"], data["batch"],
                         data["concentration"])
    tr, va, te = split_indices(y, batch)
    split = split_sizes(y, batch, tr, va, te)

    scaler = StandardScaler().fit(X[tr])
    Xs = scaler.transform(X).astype(np.float32)

    epochs = 12 if smoke else 150
    patience = 5 if smoke else 20
    base = TrainConfig(hidden=BASE_HIDDEN, activation=BASE_ACTIVATION,
                       optimizer=BASE_OPTIMIZER, lr=BASE_LR,
                       batch_size=BASE_BATCH, weight_decay=BASE_WD,
                       epochs=epochs, patience=patience,
                       seed=RANDOM_STATE)

    print("Бейзлайны")
    lr = _baseline(
        "logreg",
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           random_state=RANDOM_STATE),
        Xs[tr], y[tr], Xs, y, batch, tr, va, te)
    hgb = _baseline(
        "hgb",
        HistGradientBoostingClassifier(
            max_iter=60 if smoke else 300, learning_rate=0.1,
            max_leaf_nodes=31, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=15,
            random_state=RANDOM_STATE),
        Xs[tr], y[tr], Xs, y, batch, tr, va, te,
        sample_weight=_balanced_weights(y[tr]))

    print("Базовая MLP")
    base_out = _run_mlp(Xs[tr], y[tr], Xs[va], y[va], Xs, y, batch,
                        tr, va, te, base)
    base_row = _row(base_out, architecture="2x64")

    print("Сравнение активаций")
    act_rows, act_out = [], {}
    for act in ACTIVATIONS:
        cfg = replace(base, activation=act)
        out = _run_mlp(Xs[tr], y[tr], Xs[va], y[va], Xs, y, batch,
                       tr, va, te, cfg)
        act_out[act] = out
        act_rows.append(_row(out, activation=act))
        print(f"  {act}: val F1={out['eval']['val']['macro_f1']:.3f}")

    print("Перебор глубины и ширины")
    depths = [1, 2] if smoke else DEPTHS
    widths = [8, 32] if smoke else WIDTHS
    sweep_rows = []
    for d in depths:
        for w in widths:
            row = _sweep(Xs[tr], y[tr], Xs[va], y[va], Xs, y, batch,
                         tr, va, te, base, d, w)
            sweep_rows.append(row)
            print(f"  d={d} w={w}: val F1={row['val_macro_f1']:.3f}")
    best_arch = _best(sweep_rows)
    hidden = tuple([best_arch["width"]] * best_arch["depth"])

    print("Перебор гиперпараметров (OFAT)")
    hp_epochs = 10 if smoke else 120
    hp_patience = 4 if smoke else 16
    hp_base = replace(base, hidden=hidden, epochs=hp_epochs,
                      patience=hp_patience)

    def _hp(factor: str, value, cfg: TrainConfig) -> dict:
        out = _run_mlp(Xs[tr], y[tr], Xs[va], y[va], Xs, y, batch,
                       tr, va, te, cfg)
        return _row(out, factor=factor, value=value)

    opt_rows = []
    for opt in (["adam", "adamw"] if smoke else OPTIMIZERS):
        opt_rows.append(_hp("optimizer", opt,
                            replace(hp_base, optimizer=opt)))
    best_opt = _best(opt_rows)["value"]
    lr_rows = []
    for lr_v in ([1e-3, 3e-3] if smoke else LRS):
        lr_rows.append(_hp("lr", lr_v,
                           replace(hp_base, optimizer=best_opt, lr=lr_v)))
    best_lr = _best(lr_rows)["value"]
    bs_rows = []
    for bs in ([32, 128] if smoke else BATCH_SIZES):
        bs_rows.append(_hp("batch_size", bs,
                           replace(hp_base, optimizer=best_opt, lr=best_lr,
                                   batch_size=bs)))
    best_bs = _best(bs_rows)["value"]
    wd_rows = []
    for wd in ([0.0, 1e-3] if smoke else WEIGHT_DECAYS):
        wd_rows.append(_hp("weight_decay", wd,
                           replace(hp_base, optimizer=best_opt, lr=best_lr,
                                   batch_size=best_bs, weight_decay=wd)))
    best_wd = _best(wd_rows)["value"]

    final_cfg = replace(hp_base, optimizer=best_opt, lr=best_lr,
                        batch_size=best_bs, weight_decay=best_wd,
                        epochs=25 if smoke else 220,
                        patience=8 if smoke else 28)
    print(f"Финалист: {hidden}, {best_opt}, lr={best_lr}, "
          f"batch={best_bs}, wd={best_wd}")

    final_rows, final_probs = [], []
    for seed in (SEEDS[:2] if smoke else SEEDS):
        out = _run_mlp(Xs[tr], y[tr], Xs[va], y[va], Xs, y, batch,
                       tr, va, te, replace(final_cfg, seed=seed))
        final_rows.append(out)
        final_probs.append(out["prob"])
        print(f"  seed {seed}: test F1="
              f"{out['eval']['test']['macro_f1']:.3f}")
    final_ens = _eval(np.mean(final_probs, axis=0), y, batch, tr, va, te)

    print("Физическое априорное знание")
    prior_results = {}
    prior_probs = {}
    prior_full = {}
    for kind in ("ratio", "ratio_amp"):
        Xp, pnames = prior_matrix(X, kind)
        psc = StandardScaler().fit(Xp[tr])
        Xps = psc.transform(Xp).astype(np.float32)
        rows = []
        for seed in (SEEDS[:2] if smoke else SEEDS):
            out = _run_mlp(Xps[tr], y[tr], Xps[va], y[va], Xps, y,
                           batch, tr, va, te, replace(final_cfg, seed=seed))
            rows.append(out)
        compact = [_compact(r) for r in rows]
        prior_results[kind] = {
            "n_features": int(Xp.shape[1]),
            "features": pnames,
            "rows": compact,
            "aggregate": _aggregate_seeds(compact),
            "ensemble": _eval(np.mean([r["prob"] for r in rows], axis=0),
                              y, batch, tr, va, te),
        }
        prior_probs[kind] = np.mean([r["prob"] for r in rows], axis=0)
        prior_full[kind] = rows
    best_prior = max(prior_results,
                     key=lambda k: prior_results[k]["aggregate"]["val"][
                         "macro_f1"]["mean"] or -np.inf)

    print("Контрольные тесты")
    rng = np.random.default_rng(RANDOM_STATE)
    x_sin = rng.uniform(-2 * np.pi, 2 * np.pi, 2000)
    y_sin = np.sin(x_sin)
    perm = rng.permutation(len(x_sin))
    ntr = int(0.7 * len(x_sin))
    itr, ite = perm[:ntr], perm[ntr:]
    sin_tanh = train_regressor(x_sin[itr], y_sin[itr],
                               x_sin[ite], y_sin[ite],
                               activation="tanh", epochs=40 if smoke else 600,
                               patience=10 if smoke else 40)
    sin_id = train_regressor(x_sin[itr], y_sin[itr],
                             x_sin[ite], y_sin[ite],
                             activation="identity",
                             epochs=40 if smoke else 600,
                             patience=10 if smoke else 40)
    lin = LinearRegression().fit(x_sin[itr, None], y_sin[itr])
    pred_lin = lin.predict(x_sin[ite, None])
    ss_res = float(np.sum((y_sin[ite] - pred_lin) ** 2))
    ss_tot = float(np.sum((y_sin[ite] - y_sin[ite].mean()) ** 2))
    lin_r2 = 1 - ss_res / ss_tot
    lin_rmse = float(np.sqrt(np.mean((y_sin[ite] - pred_lin) ** 2)))

    grid = np.linspace(x_sin.min(), x_sin.max(), 400)
    def _pred(model, mu, sd):
        model.eval()
        with torch.no_grad():
            return model(torch.as_tensor(((grid - mu) / sd)[:, None],
                                         dtype=torch.float32)).numpy().ravel()

    shuffled_rows = []
    for seed in (SEEDS[:2] if smoke else SEEDS[:3]):
        rg = np.random.default_rng(seed)
        ytr_s = rg.permutation(y[tr])
        yva_s = rg.permutation(y[va])
        out = _run_mlp(Xs[tr], ytr_s, Xs[va], yva_s, Xs, y, batch,
                       tr, va, te, replace(final_cfg, seed=seed))
        pred_tr = out["prob"][tr].argmax(axis=1)
        ev = metric_block(y[te], out["prob"][te])
        shuffled_rows.append({
            "seed": seed,
            "train_accuracy_on_shuffled": float(np.mean(pred_tr == ytr_s)),
            "test_macro_f1": ev["macro_f1"],
            "test_balanced_accuracy": ev["balanced_accuracy"],
            "test_accuracy": ev["accuracy"],
            "confusion": ev["confusion"],
        })
        print(f"  shuffled seed {seed}: test bal acc="
              f"{ev['balanced_accuracy']:.3f}")

    majority = float(np.max(np.bincount(y[te], minlength=N_CLASSES)) / len(te))

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs[tr])
    Z = pca.transform(Xs)

    audit_res = audit(data)
    audit_res["split"] = split

    results = {
        "audit": audit_res,
        "split": split,
        "baselines": {
            "logreg": {
                "name": "Логистическая регрессия",
                "eval": lr["eval"],
                "fit_time": lr["fit_time"],
                "n_parameters": int(lr["model"].coef_.size +
                                    lr["model"].intercept_.size),
            },
            "hgb": {
                "name": "Гистограммный градиентный бустинг",
                "eval": hgb["eval"],
                "fit_time": hgb["fit_time"],
                "n_iter": int(hgb["model"].n_iter_),
            },
        },
        "activations": {"rows": act_rows, "best": _best(act_rows)},
        "depth_width": {"rows": sweep_rows, "best": best_arch,
                        "hidden": list(hidden)},
        "hyper": {
            "optimizer": opt_rows, "lr": lr_rows,
            "batch_size": bs_rows, "weight_decay": wd_rows,
            "selected": {"optimizer": best_opt, "lr": best_lr,
                         "batch_size": best_bs, "weight_decay": best_wd},
        },
        "final": {
            "config": final_cfg.to_dict(),
            "n_parameters": final_rows[0]["n_parameters"],
            "seeds": [r["config"]["seed"] for r in final_rows],
            "rows": [_compact(r) for r in final_rows],
            "aggregate": _aggregate_seeds([_compact(r) for r in final_rows]),
            "norm_summary": _norm_summary(final_rows),
            "ensemble": final_ens,
        },
        "prior": {
            "variants": prior_results,
            "best": best_prior,
        },
        "sanity": {
            "sin": {
                "tanh": {"r2": sin_tanh["r2"], "rmse": sin_tanh["rmse"],
                         "n_parameters": sin_tanh["n_parameters"],
                         "best_epoch": sin_tanh["best_epoch"]},
                "identity": {"r2": sin_id["r2"], "rmse": sin_id["rmse"],
                             "n_parameters": sin_id["n_parameters"],
                             "best_epoch": sin_id["best_epoch"]},
                "linear": {"r2": lin_r2, "rmse": lin_rmse},
                "n_train": int(ntr), "n_test": int(len(ite)),
            },
            "shuffled": {
                "rows": shuffled_rows,
                "train_accuracy": _mean_std(
                    [r["train_accuracy_on_shuffled"] for r in shuffled_rows]),
                "test_macro_f1": _mean_std(
                    [r["test_macro_f1"] for r in shuffled_rows]),
                "test_balanced_accuracy": _mean_std(
                    [r["test_balanced_accuracy"] for r in shuffled_rows]),
                "chance_balanced_accuracy": 1.0 / N_CLASSES,
                "majority_accuracy": majority,
            },
        },
        "n_features": int(X.shape[1]),
        "n_samples": int(len(y)),
        "class_names": {str(k): v for k, v in
                        zip(range(N_CLASSES),
                            ["Этанол", "Этилен", "Аммиак",
                             "Ацетальдегид", "Ацетон", "Толуол"])},
    }

    ctx = {
        "data": data, "X": X, "Xs": Xs, "y": y, "batch": batch,
        "conc": conc, "tr": tr, "va": va, "te": te,
        "pca": {"Z": Z, "evr": pca.explained_variance_ratio_},
        "base_out": base_out,
        "act_out": act_out,
        "final_rows": final_rows,
        "prior_results": prior_results,
        "prior_rows": {k: prior_full[k] for k in prior_full},
        "prior_probs": prior_probs,
        "sin": {"x_tr": x_sin[itr], "y_tr": y_sin[itr],
                "x_te": x_sin[ite], "y_te": y_sin[ite],
                "grid": grid,
                "pred_tanh": _pred(sin_tanh["model"], sin_tanh["mu"],
                                   sin_tanh["sd"]),
                "pred_identity": _pred(sin_id["model"], sin_id["mu"],
                                       sin_id["sd"]),
                "hist_tanh": sin_tanh["history"],
                "hist_identity": sin_id["history"]},
        "shuffled_rows": shuffled_rows,
    }
    return results, ctx


def main(smoke: bool = False) -> None:
    results, ctx = run_analysis(smoke=smoke)
    from figures import make_figures
    from tables import make_macros, make_tables
    make_figures(results, ctx)
    make_tables(results)
    make_macros(results)
    from config import FIG_DIR, PROC_DIR, RESULTS_JSON, TAB_DIR
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    import json
    RESULTS_JSON.write_text(
        json.dumps(jsonable(results), ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"Готово: {RESULTS_JSON}")
