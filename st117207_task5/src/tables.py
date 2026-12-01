# -*- coding: utf-8 -*-
"""Генерация LaTeX-таблиц и макросов из results.json."""
from __future__ import annotations

from config import CLASS_NAMES, FIG_DIR, TAB_DIR
from utils import fmt, fmt_int, fmt_pm, fmt_pct, macro_name

ABL_NAMES = {
    "resnet": "ResNet1D (с остат. связями)",
    "no_residual": "1D CNN (без остат. связей)",
    "no_stem": "ResNet1D без ствола",
    "no_se": "ResNet1D со SE",
}
LR_NAMES = {
    "raw": "Лог. регрессия по ряду (152)",
    "aggregates": "Лог. регрессия по агрегатам (14)",
    "physics": "Лог. регрессия: агрегаты+физика (26)",
}


def _write(name: str, lines: list[str]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_tables(r: dict, ctx: dict | None = None) -> None:
    a = r["audit"]
    fin = r["resnet"]
    cnn = r["cnn_baseline"]
    lr = r["logreg"]
    abl = r["ablation"]
    cw = r["class_weight"]
    hp = r["hyper"]
    san = r["sanity"]

    # 1. Аудит набора -------------------------------------------------------
    _write("tab_data.tex", [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Характеристика набора UCR Wafer}"
        r"\label{tab:data}", r"\begin{tabular}{lrr}", r"\toprule",
        r"Показатель & Обучающая часть & Тестовая часть \\", r"\midrule",
        f"Пластин & {a['n_train']} & {a['n_test']} \\\\",
        f"Отсчётов на пластину & {a['series_length']} & {a['series_length']} \\\\",
        f"Нормальных (класс 0) & {a['train_normal']} & {a['test_normal']} \\\\",
        f"Аномальных (класс 1) & {a['train_abnormal']} & {a['test_abnormal']} \\\\",
        f"Доля аномальных & {fmt_pct(a['train_abnormal_share'])} & "
        f"{fmt_pct(a['test_abnormal_share'])} \\\\",
        f"Accuracy мажоритарного класса & "
        f"{fmt(a['train_majority_accuracy'], 3)} & "
        f"{fmt(a['test_majority_accuracy'], 3)} \\\\",
        f"Пропуски & {a['missing_values']} & {a['missing_values']} \\\\",
        f"Полные дубликаты рядов & {a['train_duplicates']} & "
        f"{a['test_duplicates']} \\\\",
        f"Диапазон сигнала & {fmt(a['train_min'], 2)} $\\dots$ "
        f"{fmt(a['train_max'], 2)} & {fmt(a['test_min'], 2)} $\\dots$ "
        f"{fmt(a['test_max'], 2)} \\\\",
        f"Размер файла, МБ & {fmt(a['train_total_size_mb'], 1)} & "
        f"{fmt(a['test_total_size_mb'], 1)} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])

    # 2. Бейзлайны и модель -------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize",
        r"\caption{Сравнение методов на официальной тестовой выборке}"
        r"\label{tab:baselines}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
        r"Метод & Парам. & PR-AUC & ROC-AUC & F1 аном. & Recall & "
        r"Precision & Spec. & Порог \\", r"\midrule",
    ]

    def row(name, s, params, pm=False):
        if pm:
            def c(k):
                return fmt_pm(s[k]["mean"], s[k]["std"])
        else:
            def c(k):
                return fmt(s[k], 3)
        lines.append(
            f"{name} & {params} & {c('pr_auc')} & {c('roc_auc')} & "
            f"{c('f1_positive')} & {c('recall')} & {c('precision')} & "
            f"{c('specificity')} & {fmt(s['threshold'] if not pm else s['threshold'], 2)} \\\\")

    for key, name in LR_NAMES.items():
        row(name, lr[key], str(lr[key]["n_parameters"]))
    row(ABL_NAMES["no_residual"], cnn, str(cnn["n_parameters"]), pm=True)
    row(ABL_NAMES["resnet"], fin, str(fin["n_parameters"]), pm=True)
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_baselines.tex", lines)

    # 3. Гиперпараметры ------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Перебор скорости обучения и weight decay (валидация trunk)}"
        r"\label{tab:hyper}", r"\begin{tabular}{rrrrr}", r"\toprule",
        r"$\eta$ & $\lambda$ & PR-AUC (вал.) & Лучшая эпоха & Время, с \\",
        r"\midrule",
    ]
    for x in hp["rows"]:
        lines.append(f"{fmt(x['lr'], 4)} & {fmt(x['weight_decay'], 4)} & "
                     f"{fmt(x['val_pr_auc'], 3)} & {x['best_epoch']} & "
                     f"{fmt(x['train_seconds'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("tab_hyper.tex", lines)

    # 4. Отключение компонента ----------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\scriptsize",
        r"\caption{Эксперимент с отключением компонента (среднее $\pm$ СКО по "
        r"запускам)}\label{tab:ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"Вариант & Парам. & PR-AUC & ROC-AUC & F1 аном. & Пропущ. & Ложн. \\",
        r"\midrule",
    ]
    for key in ("resnet", "no_residual", "no_stem", "no_se"):
        s = abl[key]
        lines.append(
            f"{ABL_NAMES[key]} & {s['n_parameters']} & "
            f"{fmt_pm(s['pr_auc']['mean'], s['pr_auc']['std'])} & "
            f"{fmt_pm(s['roc_auc']['mean'], s['roc_auc']['std'])} & "
            f"{fmt_pm(s['f1_positive']['mean'], s['f1_positive']['std'])} & "
            f"{fmt(s['missed_defect']['mean'], 1)} & "
            f"{fmt(s['false_alarm']['mean'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    _write("tab_ablation.tex", lines)

    # 5. Веса классов --------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Влияние весов классов (среднее $\pm$ СКО)}"
        r"\label{tab:class_weight}", r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Вариант & PR-AUC & F1 аном. & Recall & Precision & Специфичность \\",
        r"\midrule",
    ]
    for key, name in (("weighted", "С весами классов"),
                      ("unweighted", "Без весов")):
        s = cw[key]
        lines.append(f"{name} & "
                     f"{fmt_pm(s['pr_auc']['mean'], s['pr_auc']['std'])} & "
                     f"{fmt_pm(s['f1_positive']['mean'], s['f1_positive']['std'])} & "
                     f"{fmt(s['recall']['mean'], 3)} & "
                     f"{fmt(s['precision']['mean'], 3)} & "
                     f"{fmt(s['specificity']['mean'], 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("tab_class_weight.tex", lines)

    # 6. Контроль и цена ошибки ---------------------------------------------
    cost = r["cost"]
    _write("tab_sanity.tex", [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Контрольные проверки и цена ошибки}"
        r"\label{tab:sanity}", r"\begin{tabular}{lr}", r"\toprule",
        r"Проверка & Значение \\", r"\midrule",
        f"PR-AUC после перемешивания меток & "
        f"{fmt(san['shuffled']['pr_auc'], 3)} \\\\",
        f"PR-AUC на trunk при перемешанных метках & "
        f"{fmt(san['train_pr_auc_shuffled'], 3)} \\\\",
        f"Доля аномалий в тесте & {fmt_pct(san['test_abnormal_share'])} \\\\",
        f"Доля мажоритарного класса в тесте & "
        f"{fmt_pct(san['majority_accuracy'])} \\\\",
        f"Пропущено дефектов (ResNet1D) & {fmt_int(cost['missed_defect'])} \\\\",
        f"Ложных тревог (ResNet1D) & {fmt_int(cost['false_alarm'])} \\\\",
        f"Отношение цены пропуска к тревоге & "
        f"{fmt(cost['cost_ratio'], 1)} \\\\",
        f"Условная стоимость ошибок & {fmt(cost['total_cost_at_thr'], 0)} \\\\",
        f"Средняя оценка аномалии & {fmt(cost['mean_score_abnormal'], 3)} \\\\",
        f"Средняя оценка нормы & {fmt(cost['mean_score_normal'], 3)} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])

    # 7. Матрица ошибок ------------------------------------------------------
    conf = fin["ensemble"]["confusion"]
    _write("tab_confusion.tex", [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Матрица ошибок ResNet1D на тестовой выборке}"
        r"\label{tab:confusion}", r"\begin{tabular}{lrr}", r"\toprule",
        r"Истинно $\backslash$ предсказано & Нормальная & Аномальная \\",
        r"\midrule",
        f"Нормальная & {conf[0][0]} & {conf[0][1]} \\\\",
        f"Аномальная & {conf[1][0]} & {conf[1][1]} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])

    # 8. Кривая F1 от порога ------------------------------------------------
    sweep = fin["ensemble_threshold_sweep"]
    oof = fin["oof_threshold_sweep"]
    oof_by_thr = {round(x["threshold"], 3): x for x in oof}
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{F1, precision и recall на тесте при разных порогах}"
        r"\label{tab:thresholds}", r"\begin{tabular}{rrrrr}", r"\toprule",
        r"Порог & F1 (тест) & Precision & Recall & F1 (OOF) \\", r"\midrule",
    ]
    for x in sweep[::8]:
        o = oof_by_thr.get(round(x["threshold"], 3))
        lines.append(f"{fmt(x['threshold'], 2)} & "
                     f"{fmt(x['f1_positive'], 3)} & {fmt(x['precision'], 3)} & "
                     f"{fmt(x['recall'], 3)} & "
                     f"{fmt(o['f1_positive'], 3) if o else '---'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("tab_thresholds.tex", lines)

    # 9. Разбор ошибок ------------------------------------------------------
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\caption{Два характерных случая ошибки ResNet1D}"
        r"\label{tab:errors}", r"\begin{tabular}{llrr}", r"\toprule",
        r"Случай & Тип & Истина & Оценка $p$ \\", r"\midrule",
    ]
    kind_names = {"missed_defect": "Пропуск дефекта",
                  "false_alarm": "Ложная тревога",
                  "weakest_defect": "Слабая аномалия",
                  "weakest_normal": "Норма с высокой оценкой"}
    for case in r["error_cases"]:
        lines.append(f"№{case['index']} & {kind_names.get(case['kind'], case['kind'])} & "
                     f"{CLASS_NAMES[case['true']]} & {fmt(case['prob'], 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _write("tab_errors.tex", lines)


def make_macros(r: dict, ctx: dict | None = None) -> None:
    a = r["audit"]
    fin = r["resnet"]
    cnn = r["cnn_baseline"]
    lr = r["logreg"]
    abl = r["ablation"]
    cw = r["class_weight"]
    hp = r["hyper"]
    san = r["sanity"]
    cost = r["cost"]
    tc = r["threshold_choice"]

    m: list[tuple[str, str]] = []
    m += [
        ("NFig", str(len(list(FIG_DIR.glob("*.pdf"))))),
        ("NTab", str(len([p for p in TAB_DIR.glob("*.tex")
                          if p.name != "macros.tex"]))),
        ("NSrc", "9"), ("NApp", "0"),
    ]
    m += [
        ("DataTrainN", str(a["n_train"])), ("DataTestN", str(a["n_test"])),
        ("DataLen", str(a["series_length"])),
        ("DataTrainAbn", str(a["train_abnormal"])),
        ("DataTrainNorm", str(a["train_normal"])),
        ("DataTestAbn", str(a["test_abnormal"])),
        ("DataTestNorm", str(a["test_normal"])),
        ("DataTrainAbnShare", fmt_pct(a["train_abnormal_share"])),
        ("DataTestAbnShare", fmt_pct(a["test_abnormal_share"])),
        ("DataTrainMajority", fmt(a["train_majority_accuracy"], 3)),
        ("DataTestMajority", fmt(a["test_majority_accuracy"], 3)),
        ("DataMissing", str(a["missing_values"])),
        ("DataMin", fmt(a["train_min"], 2)), ("DataMax", fmt(a["train_max"], 2)),
        ("DataNAgg", str(a["n_aggregate"])),
        ("DataNPhys", str(a["n_physics"])),
        ("DataTotalMB", fmt(a["train_total_size_mb"] + a["test_total_size_mb"], 1)),
    ]

    # ResNet1D
    for k, name in (("pr_auc", "PrAuc"), ("roc_auc", "RocAuc"),
                    ("f1_positive", "FOne"), ("f1_macro", "FMacro"),
                    ("recall", "Recall"), ("precision", "Precision"),
                    ("specificity", "Spec"), ("balanced_accuracy", "BalAcc"),
                    ("accuracy", "Acc")):
        m.append((f"Res{name}", fmt(fin[k]["mean"], 3)))
        m.append((f"Res{name}sd", fmt(fin[k]["std"], 3)))
    m += [
        ("ResParams", str(fin["n_parameters"])),
        ("ResSeeds", str(fin["n_seeds"])),
        ("ResThreshold", fmt(fin["threshold"], 3)),
        ("ResMissed", fmt_int(fin["missed_defect"]["mean"])),
        ("ResAlarm", fmt_int(fin["false_alarm"]["mean"])),
        ("ResTrainSec", fmt(fin["train_seconds"]["mean"], 1)),
        ("ResTrainSecsd", fmt(fin["train_seconds"]["std"], 1)),
        ("ResBestEpoch", fmt(fin["best_epoch"]["mean"], 1)),
        ("ResStopEpoch", fmt(fin["stopped_epoch"]["mean"], 1)),
        ("ResOofPr", fmt(fin["oof_pr_auc"], 3)),
        ("ResOofF", fmt(fin["oof_f1_at_thr"], 3)),
        ("ResValPr", fmt(fin["val_pr_auc"]["mean"], 3)),
    ]

    # Контрольная 1D CNN
    m += [
        ("CnnPrAuc", fmt(cnn["pr_auc"]["mean"], 3)),
        ("CnnPrAucsd", fmt(cnn["pr_auc"]["std"], 3)),
        ("CnnRocAuc", fmt(cnn["roc_auc"]["mean"], 3)),
        ("CnnFOne", fmt(cnn["f1_positive"]["mean"], 3)),
        ("CnnRecall", fmt(cnn["recall"]["mean"], 3)),
        ("CnnSpec", fmt(cnn["specificity"]["mean"], 3)),
        ("CnnParams", str(cnn["n_parameters"])),
        ("CnnTrainSec", fmt(cnn["train_seconds"]["mean"], 1)),
        ("CnnMissed", fmt_int(cnn["missed_defect"]["mean"])),
        ("CnnAlarm", fmt_int(cnn["false_alarm"]["mean"])),
    ]

    # Логистическая регрессия
    for k, name in (("raw", "LrRaw"), ("aggregates", "LrAgg"), ("physics", "LrPhys")):
        m += [
            (f"{name}Pr", fmt(lr[k]["pr_auc"], 3)),
            (f"{name}Roc", fmt(lr[k]["roc_auc"], 3)),
            (f"{name}F", fmt(lr[k]["f1_positive"], 3)),
            (f"{name}Recall", fmt(lr[k]["recall"], 3)),
            (f"{name}Spec", fmt(lr[k]["specificity"], 3)),
            (f"{name}Param", str(lr[k]["n_parameters"])),
            (f"{name}Thr", fmt(lr[k]["threshold"], 3)),
        ]

    # Отключение компонента
    for k, name in (("resnet", "AblFull"), ("no_residual", "AblNoRes"),
                    ("no_stem", "AblNoStem"), ("no_se", "AblSe")):
        s = abl[k]
        m += [
            (f"{name}Pr", fmt(s["pr_auc"]["mean"], 3)),
            (f"{name}Prsd", fmt(s["pr_auc"]["std"], 3)),
            (f"{name}Roc", fmt(s["roc_auc"]["mean"], 3)),
            (f"{name}F", fmt(s["f1_positive"]["mean"], 3)),
            (f"{name}Recall", fmt(s["recall"]["mean"], 3)),
            (f"{name}Spec", fmt(s["specificity"]["mean"], 3)),
            (f"{name}Missed", fmt_int(s["missed_defect"]["mean"])),
            (f"{name}Alarm", fmt_int(s["false_alarm"]["mean"])),
            (f"{name}Params", str(s["n_parameters"])),
        ]

    # Веса классов
    for k, name in (("weighted", "CwOn"), ("unweighted", "CwOff")):
        s = cw[k]
        m += [
            (f"{name}Pr", fmt(s["pr_auc"]["mean"], 3)),
            (f"{name}F", fmt(s["f1_positive"]["mean"], 3)),
            (f"{name}Recall", fmt(s["recall"]["mean"], 3)),
            (f"{name}Prec", fmt(s["precision"]["mean"], 3)),
            (f"{name}Spec", fmt(s["specificity"]["mean"], 3)),
            (f"{name}Missed", fmt_int(s["missed_defect"]["mean"])),
            (f"{name}Alarm", fmt_int(s["false_alarm"]["mean"])),
        ]

    # Перебор гиперпараметров
    sel = hp["selected"]
    m += [
        ("HpBestLr", fmt(sel["lr"], 4)),
        ("HpBestWd", fmt(sel["weight_decay"], 5)),
        ("HpRuns", str(len(hp["rows"]))),
        ("HpBestPr", fmt(sel["val_pr_auc"], 3)),
        ("HpEpochs", str(max(x["best_epoch"] for x in hp["rows"]))),
    ]

    # Контроль и цена
    m += [
        ("ShufPr", fmt(san["shuffled"]["pr_auc"], 3)),
        ("ShufRoc", fmt(san["shuffled"]["roc_auc"], 3)),
        ("ShufTrainPr", fmt(san["train_pr_auc_shuffled"], 3)),
        ("ShufAcc", fmt(san["shuffled"]["accuracy"], 3)),
        ("ShufSpec", fmt(san["shuffled"]["specificity"], 3)),
        ("ShufMajority", fmt(san["majority_accuracy"], 3)),
        ("CostMissed", fmt_int(cost["missed_defect"])),
        ("CostAlarm", fmt_int(cost["false_alarm"])),
        ("CostRatio", fmt(cost["cost_ratio"], 0)),
        ("CostTotal", fmt(cost["total_cost_at_thr"], 0)),
        ("CostDefault", fmt(cost["cost_at_default"], 0)),
        ("CostMeanAbn", fmt(cost["mean_score_abnormal"], 3)),
        ("CostMeanNorm", fmt(cost["mean_score_normal"], 3)),
        ("CostSep", fmt(cost["separation"], 3)),
        ("ThrChosen", fmt(tc["chosen_threshold"], 3)),
        ("ThrOofF", fmt(tc["oof_f1_at_thr"], 3)),
        ("ThrDefaultF", fmt(tc["default_0_5_f1"], 3)),
    ]

    # Ансамбль по seed (при выбранном пороге)
    ens = fin["ensemble"]
    m += [
        ("EnsF", fmt(ens["f1_positive"], 3)),
        ("EnsPrec", fmt(ens["precision"], 3)),
        ("EnsRecall", fmt(ens["recall"], 3)),
        ("EnsSpec", fmt(ens["specificity"], 3)),
    ]

    # Сравнения (для текста)
    m += [
        ("DeltaResCnn", fmt(abs(fin["pr_auc"]["mean"] - cnn["pr_auc"]["mean"]), 4)),
        ("DeltaResLrRaw", fmt(fin["pr_auc"]["mean"] - lr["raw"]["pr_auc"], 3)),
        ("DeltaResLrPhys", fmt(fin["pr_auc"]["mean"] - lr["physics"]["pr_auc"], 3)),
    ]

    lines = ["% Автоматически сгенерировано src/tables.py; не редактировать.", ""]
    for name, value in m:
        lines.append(f"\\newcommand{{\\{macro_name(name)}}}{{{value}}}")
    (TAB_DIR / "macros.tex").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
