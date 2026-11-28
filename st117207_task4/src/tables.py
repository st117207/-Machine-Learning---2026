# -*- coding: utf-8 -*-
"""Генерация LaTeX-таблиц и макросов из results.json."""
from __future__ import annotations

import json

from config import (ALL_BATCHES, CLASS_NAMES, FIG_DIR, N_CLASSES,
                    RESULTS_JSON, TAB_DIR)
from utils import fmt, fmt_pm, macro_name, tex_escape


def _table(name: str, lines: list[str]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rowval(mapping, c):
    v = mapping.get(str(c), mapping.get(c))
    if isinstance(v, dict):
        return v.get("mean")
    return v


def make_tables(r: dict) -> None:
    a, sp = r["audit"], r["split"]
    base = r["baselines"]
    fin, agg = r["final"], r["final"]["aggregate"]
    prior = r["prior"]
    pv = prior["variants"][prior["best"]]
    act = {x["activation"]: x for x in r["activations"]["rows"]}
    dw, best = r["depth_width"], r["depth_width"]["best"]
    hp, sel = r["hyper"], r["hyper"]["selected"]
    san = r["sanity"]
    cls = CLASS_NAMES

    # 1. Данные -------------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Характеристика набора данных и разбиение по партиям}"
        r"\label{tab:data}", r"\begin{tabular}{lr}", r"\toprule",
        r"Показатель & Значение \\", r"\midrule",
        f"Измерений & {a['n']} \\\\",
        f"Признаков (8 $\\times$ 16 сенсоров) & {a['n_features']} \\\\",
        f"Сенсоров & {a['n_sensors']} \\\\",
        f"Классов газов & {a['n_classes']} \\\\",
        f"Хронологических партий & 10 \\\\",
        f"Пропусков & {a['missing_values']} \\\\",
        f"Полных дубликатов строк & {a['duplicates']} \\\\",
        f"Постоянных признаков & {a['n_constant']} \\\\",
        f"Диапазон признаков & {fmt(a['feature_min'], 1)}--"
        f"{fmt(a['feature_max'], 0)} \\\\",
        f"Диапазон концентраций, ppmv & {fmt(a['concentration_min'], 1)}--"
        f"{fmt(a['concentration_max'], 0)} \\\\",
        r"\midrule",
        f"Обучение, партии 1--6 & {sp['train']} \\\\",
        f"Валидация, партии 7--8 & {sp['val']} \\\\",
        f"Тест, партии 9--10 & {sp['test']} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    _table("tab_data.tex", lines)

    # 2. Состав партий -------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize",
        r"\caption{Число измерений по партиям и классам; прочерк~--- класс "
        r"в партии отсутствует}\label{tab:batches}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{crrrrrrrl}", r"\toprule",
        r"Партия & Всего & " + " & ".join(cls[c] for c in range(1, 7)) +
        r" & Отсутствуют \\", r"\midrule",
    ]
    for b in ALL_BATCHES:
        counts = a["class_counts"][str(b)]
        cells = []
        for c in range(1, 7):
            v = counts[str(c - 1)]
            cells.append(str(v) if v else "---")
        miss = a["missing_classes"][str(b)]
        miss_txt = ", ".join(cls[c + 1] for c in miss) if miss else "---"
        lines.append(f"{b} & {a['batch_sizes'][str(b)]} & " +
                     " & ".join(cells) + f" & {miss_txt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_batches.tex", lines)

    # 3. Бейзлайны и финалисты ----------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Качество на валидации (7--8) и тесте (9--10)}"
        r"\label{tab:baselines}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Модель & Macro-F1 (вал.) & Macro-F1 (тест) & "
        r"Balanced acc. & Macro-AUC & Accuracy \\", r"\midrule",
    ]

    def _mline(name, ev, pm=False):
        if pm:
            f1 = fmt_pm(ev["test"]["macro_f1"]["mean"],
                        ev["test"]["macro_f1"]["std"])
            bal = fmt_pm(ev["test"]["balanced_accuracy"]["mean"],
                         ev["test"]["balanced_accuracy"]["std"])
            auc = fmt_pm(ev["test"]["macro_auc"]["mean"],
                         ev["test"]["macro_auc"]["std"])
            acc = fmt_pm(ev["test"]["accuracy"]["mean"],
                         ev["test"]["accuracy"]["std"])
            val = fmt_pm(ev["val"]["macro_f1"]["mean"],
                         ev["val"]["macro_f1"]["std"])
        else:
            f1 = fmt(ev["test"]["macro_f1"], 3)
            bal = fmt(ev["test"]["balanced_accuracy"], 3)
            auc = fmt(ev["test"]["macro_auc"], 3)
            acc = fmt(ev["test"]["accuracy"], 3)
            val = fmt(ev["val"]["macro_f1"], 3)
        lines.append(f"{name} & {val} & {f1} & {bal} & {auc} & {acc} \\\\")

    _mline("Логистическая регрессия", base["logreg"]["eval"])
    _mline("HGB", base["hgb"]["eval"])
    _mline("MLP", agg, pm=True)
    _mline("MLP + априорные", pv["aggregate"], pm=True)
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_baselines.tex", lines)

    # 4. F1 по классам -------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize",
        r"\caption{F1 по классам на тестовых партиях 9--10}"
        r"\label{tab:perclass}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "r" * N_CLASSES + r"r}", r"\toprule",
        "Модель & " + " & ".join(cls[c] for c in range(1, 7)) +
        r" & Macro \\", r"\midrule",
    ]
    for name, ev in (("MLP", agg["per_class_f1"]),
                     ("MLP + априорные", pv["aggregate"]["per_class_f1"]),
                     ("Лог. регрессия", base["logreg"]["eval"]["test"]["per_class_f1"]),
                     ("HGB", base["hgb"]["eval"]["test"]["per_class_f1"])):
        cells = []
        for c in range(N_CLASSES):
            v = _rowval(ev, c)
            cells.append(fmt(v, 3))
        if name in ("MLP", "MLP + априорные"):
            macro = fmt_pm(agg["test"]["macro_f1"]["mean"]
                           if name == "MLP" else pv["aggregate"]["test"]["macro_f1"]["mean"],
                           agg["test"]["macro_f1"]["std"]
                           if name == "MLP" else pv["aggregate"]["test"]["macro_f1"]["std"])
        else:
            macro = fmt((base["logreg"] if "регрессия" in name else base["hgb"])
                        ["eval"]["test"]["macro_f1"], 3)
        lines.append(f"{name} & " + " & ".join(cells) + f" & {macro} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_perclass.tex", lines)

    # 5. Активации -----------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Сравнение активаций при архитектуре 2 $\times$ 64}"
        r"\label{tab:activations}", r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Активация & Параметров & Macro-F1 (вал.) & Macro-F1 (тест) & "
        r"Balanced acc. & Macro-AUC \\", r"\midrule",
    ]
    for name in ("identity", "relu", "tanh"):
        x = act[name]
        lines.append(f"{name} & {x['n_parameters']} & "
                     f"{fmt(x['val_macro_f1'], 3)} & "
                     f"{fmt(x['test_macro_f1'], 3)} & "
                     f"{fmt(x['test_balanced_accuracy'], 3)} & "
                     f"{fmt(x['test_macro_auc'], 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _table("tab_activations.tex", lines)

    # 6. Глубина и ширина ----------------------------------------------------
    depths = sorted({x["depth"] for x in dw["rows"]})
    widths = sorted({x["width"] for x in dw["rows"]})
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize",
        r"\caption{Перебор глубины (число слоёв) и ширины: Macro-F1 на "
        r"валидации / число обучаемых параметров}\label{tab:depthwidth}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{c" + "r" * len(widths) + r"}", r"\toprule",
        r"Слоёв & " + " & ".join(str(w) for w in widths) + r" \\",
        r"\midrule",
    ]
    for d in depths:
        cells = []
        for w in widths:
            row = next(x for x in dw["rows"]
                       if x["depth"] == d and x["width"] == w)
            cells.append(f"{fmt(row['val_macro_f1'], 3)} / "
                         f"{row['n_parameters']}")
        lines.append(f"{d} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_depth_width.tex", lines)

    # 7. Гиперпараметры ------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Исследование гиперпараметров по одному фактору}"
        r"\label{tab:hyper}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Фактор & Значение & Macro-F1 (вал.) & Balanced acc. & "
        r"Macro-F1 (тест) & Эпоха \\", r"\midrule",
    ]
    groups = (("optimizer", "Оптимизатор"), ("lr", "Скорость обучения"),
              ("batch_size", "Размер батча"), ("weight_decay", "Weight decay"))
    for key, title in groups:
        for x in hp[key]:
            if key == "optimizer":
                v = {"sgd_momentum": "SGD с моментом", "adam": "Adam",
                     "adamw": "AdamW"}[x["value"]]
            elif key == "lr":
                v = fmt(x["value"], 4)
            elif key == "weight_decay":
                v = fmt(x["value"], 5)
            else:
                v = str(x["value"])
            lines.append(f"{title} & {v} & "
                         f"{fmt(x['val_macro_f1'], 3)} & "
                         f"{fmt(x['val_balanced_accuracy'], 3)} & "
                         f"{fmt(x['test_macro_f1'], 3)} & "
                         f"{x['best_epoch']} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}"]
    _table("tab_hyper.tex", lines)

    # 8. Финалисты по seed ---------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Финалисты: среднее $\pm$ стандартное отклонение по "
        r"независимым запускам}\label{tab:final}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Модель & Запусков & Macro-F1 (вал.) & Macro-F1 (тест) & "
        r"Balanced acc. & Macro-AUC \\", r"\midrule",
    ]
    lines.append(f"MLP & {len(fin['seeds'])} & "
                 f"{fmt_pm(agg['val']['macro_f1']['mean'], agg['val']['macro_f1']['std'])} & "
                 f"{fmt_pm(agg['test']['macro_f1']['mean'], agg['test']['macro_f1']['std'])} & "
                 f"{fmt_pm(agg['test']['balanced_accuracy']['mean'], agg['test']['balanced_accuracy']['std'])} & "
                 f"{fmt_pm(agg['test']['macro_auc']['mean'], agg['test']['macro_auc']['std'])} \\\\")
    pa = pv["aggregate"]
    lines.append(f"MLP + априорные & {len(pv['rows'])} & "
                 f"{fmt_pm(pa['val']['macro_f1']['mean'], pa['val']['macro_f1']['std'])} & "
                 f"{fmt_pm(pa['test']['macro_f1']['mean'], pa['test']['macro_f1']['std'])} & "
                 f"{fmt_pm(pa['test']['balanced_accuracy']['mean'], pa['test']['balanced_accuracy']['std'])} & "
                 f"{fmt_pm(pa['test']['macro_auc']['mean'], pa['test']['macro_auc']['std'])} \\\\")
    lines.append(r"\midrule")
    lines.append(f"Ансамбль MLP & {len(fin['seeds'])} & --- & "
                 f"{fmt(fin['ensemble']['test']['macro_f1'], 3)} & "
                 f"{fmt(fin['ensemble']['test']['balanced_accuracy'], 3)} & "
                 f"{fmt(fin['ensemble']['test']['macro_auc'], 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_final.tex", lines)

    # 9. Macro-F1 по партиям --------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Macro-F1 по партиям 1--10; «не определено»~--- метрика не "
        r"определена}\label{tab:batchmetrics}",
        r"\begin{tabular}{crrrr}", r"\toprule",
        r"Партия & MLP & MLP + априорные & Лог. регрессия & HGB \\",
        r"\midrule",
    ]
    for b in ALL_BATCHES:
        def val(aggd):
            return fmt(aggd["batch"][str(b)]["macro_f1"]["mean"]
                       if isinstance(aggd["batch"][str(b)]["macro_f1"], dict)
                       else aggd["batch"][str(b)]["macro_f1"], 3,
                       "не определено")
        lines.append(f"{b} & {val(agg)} & {val(pv['aggregate'])} & "
                     f"{fmt(base['logreg']['eval']['batch'][str(b)]['macro_f1'], 3, 'не определено')} & "
                     f"{fmt(base['hgb']['eval']['batch'][str(b)]['macro_f1'], 3, 'не определено')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _table("tab_batchmetrics.tex", lines)

    # 10. Контрольные тесты --------------------------------------------------
    s = san["sin"]
    sh = san["shuffled"]
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Контрольные тесты конвейера}\label{tab:sanity}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Тест & Модель & $R^2$ / accuracy & RMSE / balanced acc. \\",
        r"\midrule",
        f"$y=\\sin x$ & MLP, tanh & {fmt(s['tanh']['r2'], 3)} & "
        f"{fmt(s['tanh']['rmse'], 3)} \\\\",
        f"$y=\\sin x$ & MLP, identity & {fmt(s['identity']['r2'], 3)} & "
        f"{fmt(s['identity']['rmse'], 3)} \\\\",
        f"$y=\\sin x$ & линейная регрессия & {fmt(s['linear']['r2'], 3)} & "
        f"{fmt(s['linear']['rmse'], 3)} \\\\",
        r"\midrule",
        f"Перемешанные метки & обучение & "
        f"{fmt(sh['train_accuracy']['mean'], 3)} & --- \\\\",
        f"Перемешанные метки & тест, balanced acc. & --- & "
        f"{fmt_pm(sh['test_balanced_accuracy']['mean'], sh['test_balanced_accuracy']['std'])} \\\\",
        f"Перемешанные метки & случай & --- & "
        f"{fmt(sh['chance_balanced_accuracy'], 3)} \\\\",
        f"Перемешанные метки & мажоритарный класс & --- & "
        f"{fmt(sh['majority_accuracy'], 3)} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    _table("tab_sanity.tex", lines)

    # 11. Априорные признаки -------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Физическое априорное знание: безразмерные признаки "
        r"откликов сенсоров}\label{tab:prior}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Вариант & Признаков & Macro-F1 (вал.) & Macro-F1 (тест) & "
        r"Balanced acc. & Macro-AUC \\", r"\midrule",
    ]
    for key, name in (("ratio", "Отношения"), ("ratio_amp", "Отношения + амплитуды")):
        v = prior["variants"][key]
        ag = v["aggregate"]
        lines.append(f"{name} & {v['n_features']} & "
                     f"{fmt_pm(ag['val']['macro_f1']['mean'], ag['val']['macro_f1']['std'])} & "
                     f"{fmt_pm(ag['test']['macro_f1']['mean'], ag['test']['macro_f1']['std'])} & "
                     f"{fmt_pm(ag['test']['balanced_accuracy']['mean'], ag['test']['balanced_accuracy']['std'])} & "
                     f"{fmt_pm(ag['test']['macro_auc']['mean'], ag['test']['macro_auc']['std'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_prior.tex", lines)

    # 12. Матрица ошибок MLP -------------------------------------------------
    conf = fin["ensemble"]["test"]["confusion"]
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Матрица ошибок ансамбля MLP на партиях 9--10 (числа "
        r"измерений)}\label{tab:confusion}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "r" * N_CLASSES + r"r}", r"\toprule",
        "Истинный $\\backslash$ предсказанный & " +
        " & ".join(cls[c] for c in range(1, 7)) + r" & Всего \\",
        r"\midrule",
    ]
    for i in range(N_CLASSES):
        lines.append(f"{cls[i + 1]} & " + " & ".join(str(v) for v in conf[i]) +
                     f" & {sum(conf[i])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _table("tab_confusion.tex", lines)

    # 13. Нормы ---------------------------------------------------------------
    ns = fin["norm_summary"]
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Нормы градиентов и весов в начале и в конце обучения "
        r"(среднее $\pm$ СКО по запускам)}\label{tab:norms}",
        r"\begin{tabular}{lrr}", r"\toprule",
        r"Величина & Первая эпоха & Последняя эпоха \\", r"\midrule",
        f"Норма градиента & {fmt_pm(ns['grad_start']['mean'], ns['grad_start']['std'], 3)} & "
        f"{fmt_pm(ns['grad_end']['mean'], ns['grad_end']['std'], 3)} \\\\",
        f"Норма весов & {fmt_pm(ns['weight_start']['mean'], ns['weight_start']['std'], 3)} & "
        f"{fmt_pm(ns['weight_end']['mean'], ns['weight_end']['std'], 3)} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    _table("tab_norms.tex", lines)


def make_macros(r: dict) -> None:
    a, sp = r["audit"], r["split"]
    base = r["baselines"]
    fin, agg = r["final"], r["final"]["aggregate"]
    prior = r["prior"]
    pv = prior["variants"][prior["best"]]
    pa = pv["aggregate"]
    act = {x["activation"]: x for x in r["activations"]["rows"]}
    dw, best = r["depth_width"], r["depth_width"]["best"]
    hp, sel = r["hyper"], r["hyper"]["selected"]
    san = r["sanity"]
    ns = fin["norm_summary"]

    n_fig = len(list(FIG_DIR.glob("*.pdf")))
    n_tab = len([p for p in TAB_DIR.glob("*.tex") if p.name != "macros.tex"])
    m = [("NFig", str(n_fig)), ("NTab", str(n_tab)), ("NSrc", "10"),
         ("NApp", "2")]

    m += [
        ("DataN", str(a["n"])), ("DataFeatures", str(a["n_features"])),
        ("DataSensors", str(a["n_sensors"])),
        ("DataClasses", str(a["n_classes"])),
        ("DataMissing", str(a["missing_values"])),
        ("DataDuplicates", str(a["duplicates"])),
        ("DataConstant", str(a["n_constant"])),
        ("TrainN", str(sp["train"])), ("ValN", str(sp["val"])),
        ("TestN", str(sp["test"])), ("TrainMax", "8\\,000"),
        ("TrainBatches", "1--6"), ("ValBatches", "7--8"),
        ("TestBatches", "9--10"),
        ("DataFeatureMin", fmt(a["feature_min"], 1)),
        ("DataFeatureMax", fmt(a["feature_max"], 0)),
        ("DataConcMin", fmt(a["concentration_min"], 1)),
        ("DataConcMax", fmt(a["concentration_max"], 0)),
    ]

    for key, name in (("logreg", "Lr"), ("hgb", "Hgb")):
        ev = base[key]["eval"]
        m += [
            (f"{name}ValF", fmt(ev["val"]["macro_f1"], 3)),
            (f"{name}TestF", fmt(ev["test"]["macro_f1"], 3)),
            (f"{name}TestBal", fmt(ev["test"]["balanced_accuracy"], 3)),
            (f"{name}TestAuc", fmt(ev["test"]["macro_auc"], 3)),
            (f"{name}TestAcc", fmt(ev["test"]["accuracy"], 3)),
            (f"{name}EarlyF", fmt(ev["early"]["macro_f1"], 3)),
            (f"{name}LateF", fmt(ev["late"]["macro_f1"], 3)),
            (f"{name}Drop", fmt((ev["early"]["macro_f1"] or 0) -
                                (ev["late"]["macro_f1"] or 0), 3)),
        ]

    t, v, e = agg["test"], agg["val"], agg["early"]
    m += [
        ("MlpTestF", fmt(t["macro_f1"]["mean"], 3)),
        ("MlpTestFsd", fmt(t["macro_f1"]["std"], 3)),
        ("MlpTestBal", fmt(t["balanced_accuracy"]["mean"], 3)),
        ("MlpTestBalsd", fmt(t["balanced_accuracy"]["std"], 3)),
        ("MlpTestAuc", fmt(t["macro_auc"]["mean"], 3)),
        ("MlpTestAucsd", fmt(t["macro_auc"]["std"], 3)),
        ("MlpTestAcc", fmt(t["accuracy"]["mean"], 3)),
        ("MlpValF", fmt(v["macro_f1"]["mean"], 3)),
        ("MlpValFsd", fmt(v["macro_f1"]["std"], 3)),
        ("MlpTrainF", fmt(agg["train"]["macro_f1"]["mean"], 3)),
        ("MlpEarlyF", fmt(e["macro_f1"]["mean"], 3)),
        ("MlpLateF", fmt(agg["late"]["macro_f1"]["mean"], 3)),
        ("MlpDrop", fmt((e["macro_f1"]["mean"] or 0) -
                        (agg["late"]["macro_f1"]["mean"] or 0), 3)),
        ("MlpBestEpoch", fmt(agg["best_epoch"]["mean"], 1)),
        ("MlpStopEpoch", fmt(agg["stopped_epoch"]["mean"], 1)),
        ("MlpParams", str(fin["n_parameters"])),
        ("MlpSeedCount", str(len(fin["seeds"]))),
        ("MlpEnsTestF", fmt(fin["ensemble"]["test"]["macro_f1"], 3)),
        ("MlpEnsTestBal", fmt(fin["ensemble"]["test"]["balanced_accuracy"], 3)),
        ("MlpEnsTestAuc", fmt(fin["ensemble"]["test"]["macro_auc"], 3)),
        ("MlpGradStart", fmt(ns["grad_start"]["mean"], 3)),
        ("MlpGradEnd", fmt(ns["grad_end"]["mean"], 3)),
        ("MlpWeightStart", fmt(ns["weight_start"]["mean"], 3)),
        ("MlpWeightEnd", fmt(ns["weight_end"]["mean"], 3)),
    ]
    hidden = fin["config"]["hidden"]
    if len(set(hidden)) == 1:
        arch = f"{len(hidden)}$\\times${hidden[0]}"
    else:
        arch = "$\\times$".join(str(x) for x in hidden)
    m.append(("MlpArch", arch))
    opt_names = {"sgd_momentum": "SGD с моментом", "adam": "Adam",
                 "adamw": "AdamW"}
    m += [
        ("MlpOpt", opt_names.get(sel["optimizer"], sel["optimizer"])),
        ("MlpLr", fmt(sel["lr"], 4)),
        ("MlpBatch", str(sel["batch_size"])),
        ("MlpWd", fmt(sel["weight_decay"], 4)),
    ]

    m += [
        ("PriorBest", "отношения" if prior["best"] == "ratio"
         else "отношения и амплитуды"),
        ("PriorNFeatures", str(pv["n_features"])),
        ("PriorRatioN", str(prior["variants"]["ratio"]["n_features"])),
        ("PriorRatioAmpN", str(prior["variants"]["ratio_amp"]["n_features"])),
        ("PriorRatioTestF", fmt(prior["variants"]["ratio"]["aggregate"]
                                ["test"]["macro_f1"]["mean"], 3)),
        ("PriorAmpTestF", fmt(prior["variants"]["ratio_amp"]["aggregate"]
                              ["test"]["macro_f1"]["mean"], 3)),
        ("PriorRatioValF", fmt(prior["variants"]["ratio"]["aggregate"]
                               ["val"]["macro_f1"]["mean"], 3)),
        ("PriorAmpValF", fmt(prior["variants"]["ratio_amp"]["aggregate"]
                             ["val"]["macro_f1"]["mean"], 3)),
        ("PriorTestF", fmt(pa["test"]["macro_f1"]["mean"], 3)),
        ("PriorTestFsd", fmt(pa["test"]["macro_f1"]["std"], 3)),
        ("PriorTestBal", fmt(pa["test"]["balanced_accuracy"]["mean"], 3)),
        ("PriorTestAuc", fmt(pa["test"]["macro_auc"]["mean"], 3)),
        ("PriorValF", fmt(pa["val"]["macro_f1"]["mean"], 3)),
        ("PriorDelta", fmt((pa["test"]["macro_f1"]["mean"] or 0) -
                           (t["macro_f1"]["mean"] or 0), 3)),
        ("PriorEnsTestF", fmt(pv["ensemble"]["test"]["macro_f1"], 3)),
    ]

    for key, name in (("identity", "Identity"), ("relu", "Relu"),
                      ("tanh", "Tanh")):
        x = act[key]
        m += [(f"Act{name}F", fmt(x["test_macro_f1"], 3)),
              (f"Act{name}Val", fmt(x["val_macro_f1"], 3))]
    best_act = r["activations"]["best"]
    m.append(("ActBest", best_act["activation"]))
    m.append(("ActBestF", fmt(best_act["test_macro_f1"], 3)))

    m += [
        ("BestDepth", str(best["depth"])), ("BestWidth", str(best["width"])),
        ("BestParams", str(best["n_parameters"])),
        ("BestValF", fmt(best["val_macro_f1"], 3)),
        ("SweepN", str(len(dw["rows"]))),
        ("MinParams", str(min(x["n_parameters"] for x in dw["rows"]))),
        ("MaxParams", str(max(x["n_parameters"] for x in dw["rows"]))),
    ]

    def _hp_val(key, value):
        for x in hp[key]:
            if x["value"] == value:
                return fmt(x["val_macro_f1"], 3)
        return "---"

    m += [
        ("OptSgdF", _hp_val("optimizer", "sgd_momentum")),
        ("OptAdamF", _hp_val("optimizer", "adam")),
        ("OptAdamwF", _hp_val("optimizer", "adamw")),
        ("LrBest", fmt(sel["lr"], 4)),
        ("LrBestF", fmt(max(x["val_macro_f1"] for x in hp["lr"]), 3)),
        ("BatchBest", str(sel["batch_size"])),
        ("BatchBestF", fmt(max(x["val_macro_f1"] for x in hp["batch_size"]), 3)),
        ("WdBest", fmt(sel["weight_decay"], 4)),
        ("WdBestF", fmt(max(x["val_macro_f1"] for x in hp["weight_decay"]), 3)),
        ("HpRuns", str(sum(len(hp[k]) for k in
                           ("optimizer", "lr", "batch_size", "weight_decay")))),
    ]

    fb = agg["batch"]
    digit_words = ["Zero", "One", "Two", "Three", "Four", "Five", "Six",
                   "Seven", "Eight", "Nine"]
    for b in ALL_BATCHES:
        val = fb[str(b)]["macro_f1"]["mean"]
        word = "Ten" if b == 10 else digit_words[b]
        m.append((f"Batch{word}F", fmt(val, 3, "не определено")))
    m += [
        ("BatchEarlyF", fmt(agg["early"]["macro_f1"]["mean"], 3)),
        ("BatchLateF", fmt(agg["late"]["macro_f1"]["mean"], 3)),
        ("BatchValF", fmt(agg["val"]["macro_f1"]["mean"], 3)),
        ("BatchTestF", fmt(agg["test"]["macro_f1"]["mean"], 3)),
    ]

    s, sh = san["sin"], san["shuffled"]
    m += [
        ("SinTanhR", fmt(s["tanh"]["r2"], 3)),
        ("SinTanhRmse", fmt(s["tanh"]["rmse"], 3)),
        ("SinIdentityR", fmt(s["identity"]["r2"], 3)),
        ("SinLinearR", fmt(s["linear"]["r2"], 3)),
        ("SinN", str(s["n_train"] + s["n_test"])),
        ("ShufTrainAcc", fmt(sh["train_accuracy"]["mean"], 3)),
        ("ShufTestBal", fmt(sh["test_balanced_accuracy"]["mean"], 3)),
        ("ShufTestBalsd", fmt(sh["test_balanced_accuracy"]["std"], 3)),
        ("ShufTestF", fmt(sh["test_macro_f1"]["mean"], 3)),
        ("ShufChance", fmt(sh["chance_balanced_accuracy"], 3)),
        ("ShufMajority", fmt(sh["majority_accuracy"], 3)),
        ("ShufSeeds", str(len(sh["rows"]))),
    ]

    for c in range(N_CLASSES):
        m.append((f"MlpF{macro_name(str(c + 1))}",
                  fmt(agg["per_class_f1"][str(c)]["mean"], 3)))
    per_class = {c: agg["per_class_f1"][str(c)]["mean"]
                 for c in range(N_CLASSES)}
    hard = min(per_class, key=per_class.get)
    easy = max(per_class, key=per_class.get)
    m += [
        ("MlpHardest", CLASS_NAMES[hard + 1]),
        ("MlpHardestF", fmt(per_class[hard], 3)),
        ("MlpEasiest", CLASS_NAMES[easy + 1]),
        ("MlpEasiestF", fmt(per_class[easy], 3)),
        ("MlpFMin", fmt(per_class[hard], 3)),
        ("MlpFMax", fmt(per_class[easy], 3)),
    ]

    lines = ["% Автоматически сгенерировано src/tables.py; не редактировать.", ""]
    for name, value in m:
        lines.append(f"\\newcommand{{\\{macro_name(name)}}}{{{value}}}")
    (TAB_DIR / "macros.tex").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    make_tables(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    make_macros(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
