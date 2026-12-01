# -*- coding: utf-8 -*-
"""Рисунки к отчёту задачи 5 (вариант 23, UCR Wafer)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import CLASS_NAMES, FIG_DIR, N_CLASSES, SERIES_LENGTH

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "axes.unicode_minus": True,
    "savefig.format": "pdf",
})

C_NORMAL = "#1f77b4"
C_ABN = "#c00000"
C_MODEL = {"resnet": "#1f77b4", "no_residual": "#ff7f0e",
           "no_stem": "#2ca02c", "no_se": "#9467bd",
           "logreg_raw": "#8c564b", "logreg_agg": "#e377c2",
           "logreg_physics": "#17becf"}


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def _pad(curves):
    n = max(len(c) for c in curves)
    out = np.full((len(curves), n), np.nan)
    for i, c in enumerate(curves):
        out[i, :len(c)] = c
    return out


# ---------------------------------------------------------------------------
# 1. Средние сигналы исправных и дефектных пластин (обязательный график 1)
# ---------------------------------------------------------------------------
def fig_mean_signals(results, ctx):
    mc = ctx["mean_curves"]
    t = np.arange(SERIES_LENGTH)
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
    for ax, key, title in ((axes[0], "train", "Обучающая выборка UCR"),
                           (axes[1], "test", "Официальная тестовая выборка")):
        for c, color, lab in ((0, C_NORMAL, CLASS_NAMES[0]),
                              (1, C_ABN, CLASS_NAMES[1])):
            mean = np.array(mc[f"{key}_mean_{c}"])
            q25 = np.array(mc[f"{key}_q25_{c}"])
            q75 = np.array(mc[f"{key}_q75_{c}"])
            n = (results["audit"][f"{key}_normal" if c == 0 else f"{key}_abnormal"])
            ax.plot(t, mean, color=color, lw=1.4,
                    label=f"{lab} (n={n})")
            ax.fill_between(t, q25, q75, color=color, alpha=0.18, lw=0,
                            label=f"{lab}, квартили 25–75\\%")
        ax.set_ylabel("Нормированный сигнал сенсора")
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=6.6, ncol=2, loc="upper left", framealpha=0.95)
    axes[1].set_xlabel("Отсчёт (время обработки пластины)")
    fig.tight_layout()
    _save(fig, "fig1_mean_signals.pdf")


# ---------------------------------------------------------------------------
# 2. Отдельные ряды обоих классов
# ---------------------------------------------------------------------------
def fig_examples(ctx):
    Xtr, ytr = ctx["Xtr_raw"], ctx["ytr"]
    rng = np.random.default_rng(0)
    t = np.arange(SERIES_LENGTH)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, c, color, lab in ((axes[0], 0, C_NORMAL, "Нормальные пластины"),
                              (axes[1], 1, C_ABN, "Аномальные пластины")):
        idx = np.where(ytr == c)[0]
        pick = rng.choice(idx, size=min(15, len(idx)), replace=False)
        for j in pick:
            ax.plot(t, Xtr[j], color=color, lw=0.6, alpha=0.45)
        ax.plot(t, Xtr[idx].mean(axis=0), color="k", lw=1.6,
                label="средний ряд")
        ax.set_title(f"{lab} (n={len(idx)})", fontsize=9.5)
        ax.set_xlabel("Отсчёт")
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Сигнал сенсора")
    fig.tight_layout()
    _save(fig, "fig2_examples.pdf")


# ---------------------------------------------------------------------------
# 3. ROC и PR-кривые (обязательный график 2, часть 1)
# ---------------------------------------------------------------------------
def _curve_axes(ax_roc, ax_pr, series, title_extra=""):
    for name, curves, color, ls in series:
        roc = curves["roc"]
        pr = curves["pr"]
        if len(roc["fpr"]) > 0:
            ax_roc.plot(roc["fpr"], roc["tpr"], color=color, ls=ls, lw=1.3,
                        label=name)
            ax_pr.plot(pr["recall"], pr["precision"], color=color, ls=ls,
                       lw=1.3, label=name)
    ax_roc.plot([0, 1], [0, 1], color="grey", ls=":", lw=0.8,
                label="случайный уровень")
    ax_roc.set_xlabel("FPR (ложная тревога)")
    ax_roc.set_ylabel("TPR (найденные дефекты)")
    ax_roc.set_title("ROC-кривая" + title_extra, fontsize=9.5)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.legend(fontsize=6.5, loc="lower right")
    ax_roc.tick_params(labelsize=8)

    ax_pr.set_xlabel("Recall (полнота)")
    ax_pr.set_ylabel("Precision (точность)")
    ax_pr.set_title("PR-кривая" + title_extra, fontsize=9.5)
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(fontsize=6.5, loc="lower left")
    ax_pr.tick_params(labelsize=8)


def fig_pr_roc(results, ctx):
    fin = results["resnet"]
    lr = results["logreg"]
    cnn = results["cnn_baseline"]
    series = [
        ("ResNet1D (остаточные)", fin["ensemble_curves"], C_MODEL["resnet"], "-"),
        ("1D CNN без остаточных", cnn["ensemble_curves"],
         C_MODEL["no_residual"], "--"),
        ("Лог. регрессия (ряд)", lr["raw"]["curves"],
         C_MODEL["logreg_raw"], "-."),
        ("Лог. регрессия (агрегаты)", lr["aggregates"]["curves"],
         C_MODEL["logreg_agg"], ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    _curve_axes(axes[0], axes[1], series)
    prev = results["audit"]["test_abnormal_share"]
    axes[1].axhline(prev, color="grey", ls=":", lw=0.9,
                    label=f"случайный уровень ({prev:.3f})".replace(".", ","))
    axes[1].legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    _save(fig, "fig3_pr_roc.pdf")


# ---------------------------------------------------------------------------
# 4. F1 от порога (обязательный график 2, часть 2) и матрица ошибок
# ---------------------------------------------------------------------------
def _conf_ax(ax, conf, title):
    conf = np.asarray(conf, dtype=float)
    share = conf / np.maximum(conf.sum(axis=1, keepdims=True), 1)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    names = [CLASS_NAMES[0], CLASS_NAMES[1]]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["норм.", "аном."], fontsize=8)
    ax.set_yticklabels(["норм.", "аном."], fontsize=8)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(conf[i, j])}\n({share[i, j]*100:.0f}%)".replace(".", ","),
                    ha="center", va="center", fontsize=7.2,
                    color="w" if share[i, j] > 0.55 else "k")
    ax.set_xlabel("предсказано", fontsize=8)
    ax.set_ylabel("истинно", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.grid(False)


def fig_threshold_and_conf(results, ctx):
    fin = results["resnet"]
    sweep = fin["ensemble_threshold_sweep"]
    oof = fin["oof_threshold_sweep"]
    thr = fin["threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    ax = axes[0]
    th = [r["threshold"] for r in sweep]
    ax.plot(th, [r["f1_positive"] for r in sweep], color=C_MODEL["resnet"],
            lw=1.5, label="F1 аномалий (тест)")
    ax.plot(th, [r["precision"] for r in sweep], color="#2ca02c", lw=1.1,
            ls="--", label="Precision (тест)")
    ax.plot(th, [r["recall"] for r in sweep], color="#d62728", lw=1.1,
            ls="-.", label="Recall (тест)")
    ax.plot([r["threshold"] for r in oof], [r["f1_positive"] for r in oof],
            color="k", lw=1.2, ls=":", label="F1 аномалий (OOF train)")
    ax.axvline(thr, color="grey", lw=0.9, ls=":")
    ax.annotate(f"порог={thr:.2f}".replace(".", ","), xy=(thr, 0.02),
                xytext=(thr + 0.03, 0.06), fontsize=7)
    ax.set_xlabel("Порог вероятности аномалии")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.03)
    ax.set_title("Качество в зависимости от порога", fontsize=9.3)
    ax.legend(fontsize=6.3, loc="lower right")
    ax.tick_params(labelsize=8)
    _conf_ax(axes[1], fin["ensemble"]["confusion"],
             "Матрица ошибок ResNet1D на тесте")
    fig.tight_layout()
    _save(fig, "fig4_threshold_conf.pdf")


# ---------------------------------------------------------------------------
# 5. Кривые обучения (с отметкой early stopping)
# ---------------------------------------------------------------------------
def fig_learning(results, ctx):
    fin = ctx["fin"]
    h = fin["curve_val"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    ep = h["epoch"]
    axes[0].plot(ep, h["train_loss"], color="#1f77b4", lw=1.2,
                 label="потеря на обучении")
    axes[0].plot(ep, h["val_loss"], color="#c00000", lw=1.2,
                 label="потеря на валидации (trunk)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("BCE")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    axes[0].set_title("Кривые функции потерь", fontsize=9.3)
    axes[1].plot(ep, h["val_pr_auc"], color="#1f4e79", lw=1.4,
                 label="PR-AUC (trunk)")
    axes[1].plot(ep, h["val_roc_auc"], color="#2ca02c", lw=1.1, ls="--",
                 label="ROC-AUC (trunk)")
    be = h["epoch"][int(np.argmax(h["val_pr_auc"]))]
    axes[1].axvline(be, color="k", ls=":", lw=0.9)
    axes[1].scatter([be], [max(h["val_pr_auc"])], marker="o", color="#c00000",
                    zorder=5, label=f"лучшая эпоха {be}")
    axes[1].axvline(h["epoch"][-1], color="#c00000", ls="-", lw=0.7, alpha=0.6)
    axes[1].annotate("стоп", xy=(h["epoch"][-1], np.nanmin(h["val_pr_auc"])),
                     xytext=(h["epoch"][-1] - 3, np.nanmin(h["val_pr_auc"]) + 0.02),
                     fontsize=7, color="#c00000")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Метрика")
    axes[1].legend(fontsize=6.8, loc="lower right")
    axes[1].set_title("Валидационные метрики и early stopping", fontsize=9.3)
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig5_learning.pdf")


# ---------------------------------------------------------------------------
# 6. Отключение компонента: статистическая и «физическая» ошибка
# ---------------------------------------------------------------------------
def fig_ablation(results, ctx):
    abl = results["ablation"]
    order = [("resnet", "с остат.\nсвязями"),
             ("no_residual", "без остат.\nсвязей"),
             ("no_stem", "без\nствола"),
             ("no_se", "со SE-\nблоком")]
    names = [lbl for _, lbl in order]
    keys = [k for k, _ in order]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.5))
    panels = [
        ("pr_auc", "PR-AUC", 3),
        ("specificity", "Специфичность", 3),
        ("missed_defect", "Пропущено дефектов", 0),
    ]
    for ax, (key, ylabel, nd) in zip(axes, panels):
        vals = [abl[k][key]["mean"] for k in keys]
        errs = [abl[k][key]["std"] for k in keys]
        colors = [C_MODEL[k] for k in keys]
        ax.bar(range(len(keys)), vals, yerr=errs, capsize=2.5, color=colors,
               width=0.68)
        span = max(vals) if key != "missed_defect" else max(vals) * 1.25 + 1
        for i, v in enumerate(vals):
            txt = (f"{v:.{nd}f}".replace(".", ",") if nd
                   else f"{v:.0f}")
            ax.text(i, v + (errs[i] or 0) + 0.02 * span, txt, ha="center",
                    fontsize=6.8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(names, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        if key != "missed_defect":
            ax.set_ylim(max(0.0, min(vals) - 0.12), 1.06)
    fig.suptitle("Отключение компонентов ResNet1D (среднее по seed, тест)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    _save(fig, "fig6_ablation.pdf")


def fig_cost_curve(results, ctx):
    fin = results["resnet"]
    sweep = fin["ensemble_threshold_sweep"]
    th = [r["threshold"] for r in sweep]
    precision = np.array([r["precision"] for r in sweep])
    rec = np.array([r["recall"] for r in sweep])
    # восстанавливаем TP/FP из recall и precision на сетке порогов
    yte = ctx["yte"]
    n_pos = int((yte == 1).sum())
    tp = rec * n_pos
    fp = np.where(precision > 1e-9, tp / np.maximum(precision, 1e-9) - tp, 0.0)
    fn = n_pos - tp
    c_fn, c_fp = 10.0, 1.0
    total = c_fn * fn + c_fp * fp
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    ax.plot(th, c_fn * fn, color="#c00000", lw=1.3, ls="--",
            label="пропуски $\\times$10")
    ax.plot(th, c_fp * fp, color="#1f77b4", lw=1.3, ls="-.",
            label="тревоги $\\times$1")
    ax.plot(th, total, color="k", lw=1.5, label="сумма")
    best = int(np.argmin(total))
    ax.axvline(th[best], color="grey", ls=":", lw=0.9)
    ax.scatter([th[best]], [total[best]], color="#2ca02c", s=30, zorder=5,
               label=f"оптимум {th[best]:.2f}".replace(".", ","))
    ax.set_xlabel("Порог вероятности аномалии")
    ax.set_ylabel("Условная стоимость на тесте")
    ax.set_title("Стоимость ошибок в зависимости от порога", fontsize=9.2)
    ax.legend(fontsize=6.8)
    ax.tick_params(labelsize=8)

    cost = results["cost"]
    bars = ["выбранный\nпорог", "порог 0,5"]
    vals = [cost["total_cost_at_thr"], cost["cost_at_default"]]
    axes[1].bar(range(2), vals, color=["#1f77b4", "#ff7f0e"], width=0.6)
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.02 * max(vals), f"{v:.0f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(range(2))
    axes[1].set_xticklabels(bars, fontsize=8)
    axes[1].set_ylabel("Стоимость, ошибок / тест")
    axes[1].set_title("Выбранный порог и порог по умолчанию", fontsize=9.2)
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig7_cost.pdf")


# ---------------------------------------------------------------------------
# 7. Веса классов
# ---------------------------------------------------------------------------
def fig_class_weight(results):
    cw = results["class_weight"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    keys = [("weighted", "с весами"), ("unweighted", "без весов")]
    metrics = [("pr_auc", "PR-AUC"), ("f1_positive", "F1 аномалий"),
               ("recall", "Recall"), ("precision", "Precision"),
               ("specificity", "Specificity")]
    x = np.arange(len(metrics))
    w = 0.38
    for i, (k, lab) in enumerate(keys):
        vals = [cw[k][m]["mean"] for m, _ in metrics]
        errs = [cw[k][m]["std"] for m, _ in metrics]
        axes[0].bar(x + (i - 0.5) * w, vals, width=w, yerr=errs, capsize=2,
                    color=["#1f77b4", "#ff7f0e"][i], label=lab)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metrics], fontsize=7, rotation=20,
                            ha="right")
    axes[0].set_ylim(0.6, 1.02)
    axes[0].set_ylabel("Метрика на тесте")
    axes[0].legend(fontsize=7)
    axes[0].set_title("С весами и без весов классов", fontsize=9.3)
    axes[0].tick_params(labelsize=8)

    for i, (k, lab) in enumerate(keys):
        vals = [cw[k][m]["mean"] for m in ("missed_defect", "false_alarm")]
        axes[1].bar(np.arange(2) + (i - 0.5) * w, vals, width=w,
                    color=["#1f77b4", "#ff7f0e"][i], label=lab)
    axes[1].set_xticks(np.arange(2))
    axes[1].set_xticklabels(["пропуск\nдефекта", "ложная\nтревога"], fontsize=8)
    axes[1].set_ylabel("Число ошибок на тесте")
    axes[1].legend(fontsize=7)
    axes[1].set_title("Ошибки двух типов", fontsize=9.3)
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, "fig8_class_weight.pdf")


# ---------------------------------------------------------------------------
# 8. Контроль: перемешанные метки против истинных
# ---------------------------------------------------------------------------
def fig_sanity(results, ctx):
    san = results["sanity"]["shuffled"]
    fin = results["resnet"]["ensemble"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    names = ["истинные\nметки", "перемешанные\nметки", "доля аномалий\nв тесте"]
    vals = [fin["pr_auc"], san["pr_auc"],
            results["sanity"]["test_abnormal_share"]]
    colors = ["#2ca02c", "#c00000", "#999999"]
    axes[0].bar(range(3), vals, color=colors, width=0.6)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.02, f"{v:.3f}".replace(".", ","), ha="center",
                     fontsize=8)
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(names, fontsize=7.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("PR-AUC на тесте")
    axes[0].set_title("PR-AUC: контроль утечки", fontsize=9.3)
    _conf_ax(axes[1], san["confusion"], "Тест после обучения на шуме")
    fig.tight_layout()
    _save(fig, "fig9_sanity.pdf")


# ---------------------------------------------------------------------------
# 9. Разбор ошибок: два характерных случая
# ---------------------------------------------------------------------------
def fig_errors(results, ctx):
    cases = results["error_cases"]
    mc = ctx["mean_curves"]
    t = np.arange(SERIES_LENGTH)
    fig, axes = plt.subplots(1, len(cases), figsize=(7.0, 2.9), sharey=True)
    if len(cases) == 1:
        axes = [axes]
    titles = {
        "missed_defect": "Пропуск дефекта\n(аномальная как нормальная)",
        "false_alarm": "Ложная тревога\n(нормальная как аномальная)",
        "weakest_defect": "Самая слабая аномалия",
        "weakest_normal": "Нормальная с наибольшей оценкой",
    }
    for ax, case in zip(axes, cases):
        sig = np.array(case["signal"])
        ax.plot(t, sig, color="#333333", lw=1.4, label="данная пластина")
        ref = 0 if case["true"] == 0 else 1
        ax.plot(t, mc[f"test_mean_{ref}"], color=C_NORMAL if ref == 0 else C_ABN,
                lw=1.0, ls="--", label=f"средний ряд: {CLASS_NAMES[ref].lower()}")
        ax.plot(t, mc[f"test_mean_{1 - ref}"],
                color=C_ABN if ref == 0 else C_NORMAL, lw=1.0, ls=":",
                label=f"средний ряд: {CLASS_NAMES[1 - ref].lower()}")
        ax.set_title(f"{titles[case['kind']]}\n$p$={case['prob']:.3f}".replace(".", ","),
                     fontsize=8.5)
        ax.set_xlabel("Отсчёт")
        ax.tick_params(labelsize=7.5)
        ax.legend(fontsize=5.6, loc="upper left")
    axes[0].set_ylabel("Сигнал сенсора")
    fig.tight_layout()
    _save(fig, "fig10_errors.pdf")


# ---------------------------------------------------------------------------
# 10. Перебор гиперпараметров
# ---------------------------------------------------------------------------
def fig_hyper(results):
    rows = results["hyper"]["rows"]
    lrs = sorted({r["lr"] for r in rows})
    wds = sorted({r["weight_decay"] for r in rows})
    V = np.full((len(wds), len(lrs)), np.nan)
    for r in rows:
        V[wds.index(r["weight_decay"]), lrs.index(r["lr"])] = r["val_pr_auc"]
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    im = ax.imshow(V, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f"{x:g}" for x in lrs], fontsize=8)
    ax.set_yticks(range(len(wds)))
    ax.set_yticklabels([f"{x:g}" for x in wds], fontsize=8)
    ax.set_xlabel("Скорость обучения $\\eta$")
    ax.set_ylabel("Weight decay $\\lambda$")
    for i in range(len(wds)):
        for j in range(len(lrs)):
            if np.isfinite(V[i, j]):
                ax.text(j, i, f"{V[i, j]:.3f}".replace(".", ","), ha="center",
                        va="center", fontsize=8)
    ax.set_title("PR-AUC на валидации (trunk)", fontsize=9.3)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    _save(fig, "fig11_hyper.pdf")


def make_figures(results, ctx) -> None:
    fig_mean_signals(results, ctx)
    fig_examples(ctx)
    fig_pr_roc(results, ctx)
    fig_threshold_and_conf(results, ctx)
    fig_learning(results, ctx)
    fig_ablation(results, ctx)
    fig_cost_curve(results, ctx)
    fig_class_weight(results)
    fig_sanity(results, ctx)
    fig_errors(results, ctx)
    fig_hyper(results)
