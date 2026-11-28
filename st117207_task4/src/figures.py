# -*- coding: utf-8 -*-
"""Рисунки к отчёту задачи 4."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from config import (ALL_BATCHES, CLASS_NAMES, FEATURES, FEATURE_TYPE, FIG_DIR,
                    N_CLASSES, SENSOR_TYPES)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "axes.unicode_minus": True,
})

CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b"]
BATCH_COLORS = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, 10))
SHORT = ["Этанол", "Этилен", "Аммиак", "Ацетальд.", "Ацетон", "Толуол"]
MODEL_COLORS = {"mlp": "#1f77b4", "prior": "#2ca02c", "logreg": "#ff7f0e",
                "hgb": "#d62728"}
REGION_COLORS = {"train": "#dbe9f6", "val": "#fff2cc", "test": "#e2f0d9"}


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def _pad(curves: list[list[float]]) -> np.ndarray:
    n = max(len(c) for c in curves)
    out = np.full((len(curves), n), np.nan)
    for i, c in enumerate(curves):
        out[i, :len(c)] = c
    return out


def _val(v):
    return np.nan if v is None else v


def fig_batches(results, ctx):
    counts = results["audit"]["class_counts"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    bottom = np.zeros(10)
    for c in range(N_CLASSES):
        vals = np.array([counts[str(b)][str(c)] for b in ALL_BATCHES])
        axes[0].bar(ALL_BATCHES, vals, bottom=bottom, color=CLASS_COLORS[c],
                    width=0.72, label=CLASS_NAMES[c + 1])
        bottom += vals
    axes[0].set_xticks(ALL_BATCHES)
    axes[0].set_xlabel("Партия")
    axes[0].set_ylabel("Число измерений")
    axes[0].legend(fontsize=6.3, ncol=2, loc="upper left", framealpha=0.95)
    for x, lab, c in ((3.5, "обучение", "train"), (7.5, "вал.", "val"),
                      (9.5, "тест", "test")):
        axes[0].axvspan(x - 0.5, x + 0.5, color=REGION_COLORS[c], alpha=0.35,
                        zorder=0)
    axes[0].set_title("Состав партий по классам", fontsize=9.5)
    axes[0].tick_params(labelsize=8)

    X = ctx["data"]["X"]
    idx = np.random.default_rng(0).choice(len(X), size=min(3000, len(X)),
                                          replace=False)
    data = []
    for t in SENSOR_TYPES:
        cols = [j for j, f in enumerate(FEATURES) if FEATURE_TYPE[f] == t]
        data.append(np.log10(np.abs(X[idx][:, cols]) + 1).ravel())
    axes[1].boxplot(data, showfliers=False, patch_artist=True,
                    boxprops={"facecolor": "#9dc3e6", "lw": 0.7},
                    medianprops={"color": "#c00000", "lw": 0.9},
                    whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
    axes[1].set_xticks(range(1, len(SENSOR_TYPES) + 1))
    axes[1].set_xticklabels(["DR", "|DR|", "i.001", "i.01", "i.1",
                             "d.001", "d.01", "d.1"], rotation=45,
                            ha="right", fontsize=7)
    axes[1].set_ylabel(r"$\log_{10}(|x|+1)$")
    axes[1].set_title("Масштаб признаков сенсора", fontsize=9.5)
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig1_batches.pdf")


def fig_pca(ctx):
    Z = ctx["pca"]["Z"]
    y, batch = ctx["y"], ctx["batch"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharex=True, sharey=True)
    for b in ALL_BATCHES:
        m = batch == b
        axes[0].scatter(Z[m, 0], Z[m, 1], s=3.5, color=BATCH_COLORS[b - 1],
                        label=f"{b}")
    axes[0].set_title("Окраска по партиям (дрейф)", fontsize=9.5)
    axes[0].legend(fontsize=6.2, ncol=2, markerscale=2.0, framealpha=0.95)
    for c in range(N_CLASSES):
        m = y == c
        axes[1].scatter(Z[m, 0], Z[m, 1], s=3.5, color=CLASS_COLORS[c],
                        label=SHORT[c])
    axes[1].set_title("Окраска по газам", fontsize=9.5)
    axes[1].legend(fontsize=6.2, ncol=2, markerscale=2.0, framealpha=0.95)
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig2_pca.pdf")


def _batch_curve(eval_dict):
    return np.array([_val(eval_dict["batch"][str(b)]["macro_f1"])
                     for b in ALL_BATCHES], dtype=float)


def fig_batch_f1(results, ctx):
    fig, ax = plt.subplots(figsize=(6.9, 3.6))
    for x, lab, c in ((3.5, "обучение", "train"), (7.5, "валидация", "val"),
                      (9.5, "тест", "test")):
        ax.axvspan(x - 0.5, x + 0.5, color=REGION_COLORS[c], alpha=0.40,
                   zorder=0)
    base = results["baselines"]
    series = [
        ("MLP", results["final"]["aggregate"]["batch"],
         MODEL_COLORS["mlp"], "-", "o", True),
        ("MLP + априорные",
         results["prior"]["variants"][results["prior"]["best"]]["aggregate"]["batch"],
         MODEL_COLORS["prior"], "-", "s", True),
        ("Лог. регрессия", base["logreg"]["eval"]["batch"],
         MODEL_COLORS["logreg"], "--", "^", False),
        ("HGB", base["hgb"]["eval"]["batch"],
         MODEL_COLORS["hgb"], "--", "D", False),
    ]
    for name, curve, color, ls, marker, has_std in series:
        if has_std:
            vals = np.array([_val(curve[str(b)]["macro_f1"]["mean"])
                             for b in ALL_BATCHES], dtype=float)
            sd = np.array([_val(curve[str(b)]["macro_f1"]["std"])
                           for b in ALL_BATCHES], dtype=float)
            ax.errorbar(ALL_BATCHES, vals, yerr=sd, color=color, ls=ls,
                        marker=marker, ms=3.2, lw=1.3, capsize=2.0,
                        label=name)
        else:
            vals = np.array([_val(curve[str(b)]["macro_f1"])
                             for b in ALL_BATCHES], dtype=float)
            ax.plot(ALL_BATCHES, vals, color=color, ls=ls, marker=marker,
                    ms=3.2, lw=1.3, label=name)
    ax.set_xticks(ALL_BATCHES)
    ax.set_xlabel("Партия (время кампании)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.2, loc="lower left", ncol=2, framealpha=0.95)
    ax.tick_params(labelsize=8)
    ax.set_title("Качество по хронологическим партиям", fontsize=9.5)
    fig.tight_layout()
    _save(fig, "fig3_batch_f1.pdf")


def _conf(ax, conf, title):
    conf = np.asarray(conf, dtype=float)
    share = conf / np.maximum(conf.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(SHORT, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticklabels(SHORT, fontsize=6.5)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{int(conf[i, j])}", ha="center", va="center",
                    fontsize=6.2, color="w" if share[i, j] > 0.55 else "k")
    ax.set_xlabel("предсказание", fontsize=7.5)
    ax.set_ylabel("истинный класс", fontsize=7.5)
    ax.set_title(title, fontsize=8.8)
    ax.grid(False)
    return im


def fig_confusion(results):
    base = results["baselines"]
    items = [
        ("MLP (ансамбль)", results["final"]["ensemble"]["test"]["confusion"]),
        ("MLP + априорные", results["prior"]["variants"][
            results["prior"]["best"]]["ensemble"]["test"]["confusion"]),
        ("Логистическая регрессия", base["logreg"]["eval"]["test"]["confusion"]),
        ("HGB", base["hgb"]["eval"]["test"]["confusion"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
    im = None
    for ax, (title, conf) in zip(axes.ravel(), items):
        im = _conf(ax, conf, title)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03,
                 label="Доля строки")
    _save(fig, "fig4_confusion.pdf")


def fig_early_late(results):
    base = results["baselines"]
    best_prior = results["prior"]["variants"][results["prior"]["best"]]
    models = [
        ("MLP", results["final"]["ensemble"], MODEL_COLORS["mlp"]),
        ("MLP+апр.", best_prior["ensemble"], MODEL_COLORS["prior"]),
        ("Лог. регр.", base["logreg"]["eval"], MODEL_COLORS["logreg"]),
        ("HGB", base["hgb"]["eval"], MODEL_COLORS["hgb"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    x = np.arange(len(models))
    w = 0.36
    early = [m[1]["early"]["macro_f1"] for m in models]
    late = [m[1]["late"]["macro_f1"] for m in models]
    axes[0].bar(x - w / 2, early, width=w, color="#9dc3e6", label="партии 1–3")
    axes[0].bar(x + w / 2, late, width=w, color="#c00000", alpha=0.75,
                label="партии 9–10")
    for i, (a, b) in enumerate(zip(early, late)):
        axes[0].text(i, max(a or 0, b or 0) + 0.02,
                     f"$\\Delta$={fmt_drop(a, b)}", ha="center", fontsize=7.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[0] for m in models], fontsize=7.5,
                            rotation=15, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(fontsize=7)
    axes[0].set_title("Ранние и поздние партии", fontsize=9.3)

    val = [m[1]["val"]["macro_f1"] for m in models]
    test = [m[1]["test"]["macro_f1"] for m in models]
    axes[1].bar(x - w / 2, val, width=w, color="#ffe699", label="вал. 7–8")
    axes[1].bar(x + w / 2, test, width=w, color="#2ca02c", alpha=0.75,
                label="тест 9–10")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m[0] for m in models], fontsize=7.5,
                            rotation=15, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend(fontsize=7)
    axes[1].set_title("Отложенные партии", fontsize=9.3)
    fig.tight_layout()
    _save(fig, "fig5_early_late.pdf")


def fmt_drop(a, b, nd=2):
    if a is None or b is None:
        return "н/о"
    return f"{a - b:.{nd}f}".replace(".", ",")


def fig_activations(results):
    rows = results["activations"]["rows"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(rows))
    w = 0.36
    val = [r["val_macro_f1"] if r["val_macro_f1"] is not None else 0
           for r in rows]
    test = [r["test_macro_f1"] if r["test_macro_f1"] is not None else 0
            for r in rows]
    ax.bar(x - w / 2, val, width=w, color="#9dc3e6", label="валидация")
    ax.bar(x + w / 2, test, width=w, color="#c00000", alpha=0.75, label="тест")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['activation']}\n({r['n_parameters']})"
                        for r in rows], fontsize=7.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Сравнение активаций (2×64)", fontsize=9.5)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    _save(fig, "fig6_activations.pdf")


def fig_depth_width(results):
    rows = results["depth_width"]["rows"]
    depths = sorted({r["depth"] for r in rows})
    widths = sorted({r["width"] for r in rows})
    V = np.full((len(depths), len(widths)), np.nan)
    P = np.full_like(V, np.nan)
    for r in rows:
        i = depths.index(r["depth"])
        j = widths.index(r["width"])
        V[i, j] = np.nan if r["val_macro_f1"] is None else r["val_macro_f1"]
        P[i, j] = r["n_parameters"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, M, title, fmtv in (
            (axes[0], V, "Macro-F1 на валидации", ".3f"),
            (axes[1], np.log10(P), r"$\log_{10}$ числа параметров", ".2f")):
        im = ax.imshow(M, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(widths)))
        ax.set_xticklabels(widths, fontsize=7.5)
        ax.set_yticks(range(len(depths)))
        ax.set_yticklabels(depths, fontsize=7.5)
        ax.set_xlabel("Ширина слоя")
        ax.set_ylabel("Число слоёв")
        ax.set_title(title, fontsize=9)
        for i in range(len(depths)):
            for j in range(len(widths)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, format(M[i, j], fmtv).replace(".", ","),
                            ha="center", va="center", fontsize=6.5,
                            color="w" if M[i, j] > np.nanmean(M) else "k")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    _save(fig, "fig7_depth_width.pdf")


def fig_hyper(results):
    hp = results["hyper"]
    panels = [
        ("optimizer", "Оптимизатор", "optimizer"),
        ("lr", "Скорость обучения", "lr"),
        ("batch_size", "Размер батча", "batch_size"),
        ("weight_decay", "Weight decay", "weight_decay"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8))
    for ax, (key, title, _) in zip(axes.ravel(), panels):
        rows = hp[key]
        vals = [r["val_macro_f1"] if r["val_macro_f1"] is not None else np.nan
                for r in rows]
        labels = [str(r["value"]) for r in rows]
        x = np.arange(len(rows))
        ax.plot(x, vals, marker="o", color="#1f77b4", lw=1.3)
        best_i = int(np.nanargmax(vals))
        ax.scatter([x[best_i]], [vals[best_i]], marker="*", s=120,
                   color="#c00000", zorder=5, label="выбрано")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.2, rotation=20, ha="right")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Macro-F1 (вал.)")
        ax.set_ylim(max(0, np.nanmin(vals) - 0.08), 1.0)
        ax.legend(fontsize=6.5, loc="lower right")
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig8_hyper.pdf")


def _curve_panel(ax, rows, title):
    curves = [r["history"]["val_macro_f1"] for r in rows]
    A = _pad([[np.nan if v is None else v for v in c] for c in curves])
    x = np.arange(1, A.shape[1] + 1)
    for c in A:
        ax.plot(x, c, color="#1f77b4", lw=0.55, alpha=0.25)
    mean = np.nanmean(A, axis=0)
    std = np.nanstd(A, axis=0)
    ax.fill_between(x, mean - std, mean + std, color="#9dc3e6", alpha=0.55,
                    label=r"среднее $\pm$ СКО")
    ax.plot(x, mean, color="#1f4e79", lw=1.5)
    for r in rows:
        e = r["best_epoch"]
        if 1 <= e <= A.shape[1]:
            ax.scatter([e], [r["history"]["val_macro_f1"][e - 1]], s=16,
                       color="#c00000", zorder=5)
        st = r["stopped_epoch"]
        if 1 <= st <= A.shape[1]:
            ax.scatter([st], [0.02], marker="|", s=60, color="#c00000",
                       zorder=5)
    ax.axvline(np.mean([r["best_epoch"] for r in rows]), color="k", ls=":",
               lw=0.8)
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Macro-F1 (вал.)")
    ax.set_title(title, fontsize=9.3)
    ax.tick_params(labelsize=8)


def fig_learning_curves(results, ctx):
    best_prior = results["prior"]["best"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    _curve_panel(axes[0], ctx["final_rows"], "Обычная MLP")
    _curve_panel(axes[1], ctx["prior_rows"][best_prior],
                 "MLP с априорными признаками")
    axes[0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig9_learning_curves.pdf")


def fig_norms(results, ctx):
    rows = ctx["final_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, key, title in ((axes[0], "grad_norm", "Норма градиента"),
                           (axes[1], "weight_norm", "Норма весов")):
        A = _pad([[np.nan if v is None else v for v in r["history"][key]]
                  for r in rows])
        x = np.arange(1, A.shape[1] + 1)
        mean = np.nanmean(A, axis=0)
        std = np.nanstd(A, axis=0)
        ax.plot(x, mean, color="#1f4e79", lw=1.3)
        ax.fill_between(x, np.maximum(mean - std, 1e-8), mean + std,
                        color="#9dc3e6", alpha=0.5)
        ax.set_yscale("log")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel(title)
        ax.set_title(title + " по эпохам", fontsize=9.3)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig10_norms.pdf")


def fig_sin(results, ctx):
    s = ctx["sin"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    axes[0].scatter(s["x_te"], s["y_te"], s=5, color="#b0b0b0",
                    label="тест", zorder=1)
    axes[0].plot(s["grid"], np.sin(s["grid"]), color="k", lw=1.2,
                 label=r"$\sin x$")
    axes[0].plot(s["grid"], s["pred_tanh"], color="#1f77b4", lw=1.3,
                 label="MLP, tanh")
    axes[0].plot(s["grid"], s["pred_identity"], color="#c00000", lw=1.2,
                 ls="--", label="MLP, identity")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].legend(fontsize=6.5, loc="upper right")
    axes[0].set_title("Восстановление $y=\\sin x$", fontsize=9.3)
    axes[0].tick_params(labelsize=8)
    h = s["hist_tanh"]
    hi = s["hist_identity"]
    axes[1].plot(h["epoch"], h["train_mse"], color="#1f77b4", lw=1.1,
                 label="tanh, обучение")
    axes[1].plot(h["epoch"], h["val_mse"], color="#1f77b4", lw=1.1, ls="--",
                 label="tanh, валидация")
    axes[1].plot(hi["epoch"], hi["train_mse"], color="#c00000", lw=1.0,
                 label="identity, обучение")
    axes[1].plot(hi["epoch"], hi["val_mse"], color="#c00000", lw=1.0, ls="--",
                 label="identity, валидация")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("MSE")
    axes[1].legend(fontsize=6.2)
    axes[1].set_title("Кривые обучения", fontsize=9.3)
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig11_sin.pdf")


def fig_shuffled(results, ctx):
    sh = results["sanity"]["shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1),
                             gridspec_kw={"width_ratios": [1.1, 1]})
    names = ["обучение\n(перемешано)", "тест\n(истинные метки)", "случай",
             "мажоритарный\nкласс"]
    vals = [sh["train_accuracy"]["mean"], sh["test_balanced_accuracy"]["mean"],
            sh["chance_balanced_accuracy"], sh["majority_accuracy"]]
    errs = [sh["train_accuracy"]["std"], sh["test_balanced_accuracy"]["std"],
            0, 0]
    colors = ["#1f77b4", "#c00000", "#999999", "#ff7f0e"]
    axes[0].bar(range(4), vals, yerr=errs, color=colors, width=0.65,
                capsize=2.5)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(names, fontsize=7.2)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Доля / balanced accuracy")
    axes[0].set_title("Обучение на перемешанных метках", fontsize=9.0)
    axes[0].tick_params(labelsize=8)
    _conf(axes[1], ctx["shuffled_rows"][0]["confusion"],
          "Матрица ошибок на тесте")
    fig.tight_layout()
    _save(fig, "fig12_shuffled.pdf")


def fig_prior(results):
    best = results["prior"]["best"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3),
                             gridspec_kw={"width_ratios": [1.45, 1]})
    series = [("MLP", results["final"]["aggregate"], "#1f77b4"),
              ("MLP + ratio", results["prior"]["variants"]["ratio"]["aggregate"],
               "#ff7f0e"),
              ("MLP + ratio_amp",
               results["prior"]["variants"]["ratio_amp"]["aggregate"],
               "#2ca02c")]
    for name, agg, color in series:
        vals = np.array([_val(agg["batch"][str(b)]["macro_f1"]["mean"])
                         for b in ALL_BATCHES])
        sd = np.array([_val(agg["batch"][str(b)]["macro_f1"]["std"])
                       for b in ALL_BATCHES])
        axes[0].errorbar(ALL_BATCHES, vals, yerr=sd, marker="o", ms=3,
                         lw=1.2, capsize=2, color=color, label=name)
    axes[0].set_xticks(ALL_BATCHES)
    axes[0].set_xlabel("Партия")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=7)
    axes[0].set_title("Дрейф по партиям", fontsize=9.3)
    axes[0].tick_params(labelsize=8)

    x = np.arange(N_CLASSES)
    w = 0.27
    for i, (name, agg, color) in enumerate(series):
        vals = [agg["per_class_f1"][str(c)]["mean"] for c in range(N_CLASSES)]
        errs = [agg["per_class_f1"][str(c)]["std"] or 0
                for c in range(N_CLASSES)]
        axes[1].bar(x + (i - 1) * w, vals, width=w, yerr=errs, capsize=2,
                    color=color, label=name)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(SHORT, rotation=30, ha="right", fontsize=7)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_ylabel("F1 на тесте")
    axes[1].legend(fontsize=6.5)
    axes[1].set_title("F1 по классам", fontsize=9.3)
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig13_prior.pdf")


def fig_per_class(results):
    base = results["baselines"]
    best = results["prior"]["variants"][results["prior"]["best"]]
    series = [
        ("MLP", results["final"]["aggregate"]["per_class_f1"],
         MODEL_COLORS["mlp"], True),
        ("MLP+апр.", best["aggregate"]["per_class_f1"],
         MODEL_COLORS["prior"], True),
        ("Лог. регр.", base["logreg"]["eval"]["test"]["per_class_f1"],
         MODEL_COLORS["logreg"], False),
        ("HGB", base["hgb"]["eval"]["test"]["per_class_f1"],
         MODEL_COLORS["hgb"], False),
    ]
    fig, ax = plt.subplots(figsize=(6.9, 3.2))
    x = np.arange(N_CLASSES)
    w = 0.2
    for i, (name, d, color, has_err) in enumerate(series):
        if has_err:
            vals = [d[str(c)]["mean"] if d[str(c)]["mean"] is not None else 0
                    for c in range(N_CLASSES)]
            errs = [d[str(c)]["std"] or 0 for c in range(N_CLASSES)]
        else:
            vals = [d[c] if d[c] is not None else 0 for c in range(N_CLASSES)]
            errs = None
        ax.bar(x + (i - 1.5) * w, vals, width=w, yerr=errs, capsize=2,
               color=color, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=7.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1 на партиях 9–10")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("F1 по классам на позднем тесте", fontsize=9.3)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig14_per_class.pdf")


def make_figures(results, ctx) -> None:
    fig_batches(results, ctx)
    fig_pca(ctx)
    fig_batch_f1(results, ctx)
    fig_confusion(results)
    fig_early_late(results)
    fig_activations(results)
    fig_depth_width(results)
    fig_hyper(results)
    fig_learning_curves(results, ctx)
    fig_norms(results, ctx)
    fig_sin(results, ctx)
    fig_shuffled(results, ctx)
    fig_prior(results)
    fig_per_class(results)
