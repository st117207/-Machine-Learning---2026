# -*- coding: utf-8 -*-
"""Сборка проекта задачи 5 одной командой: python build.py

Этапы: данные -> эксперименты -> рисунки, таблицы, JSON -> report.pdf.
Режимы:
    python build.py            полная сборка (данные -> отчёт)
    python build.py data       скачать/проверить данные UCR Wafer
    python build.py experiments  только расчёты и артефакты
    python build.py smoke      быстрый прогон (урезанный бюджет)
    python build.py tables     таблицы и макросы из results.json
    python build.py report     только компиляция отчёта
    python build.py clean      удалить производные файлы
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
REPORT_DIR = ROOT / "report"
REPORT_TEX = REPORT_DIR / "report.tex"
REPORT_PDF_INTERNAL = REPORT_DIR / "report.pdf"
REPORT_PDF = ROOT / "report.pdf"
RESULTS_JSON = ROOT / "data" / "processed" / "results.json"
AUX = [".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".blg", ".bbl"]


def _run(cmd: list[str], cwd: Path) -> None:
    print(">>>", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"Команда завершилась с кодом {r.returncode}: {' '.join(cmd)}")


def compile_report() -> None:
    if not shutil.which("pdflatex"):
        sys.exit("pdflatex не найден: установите MiKTeX или TeX Live.")
    for _ in range(3):
        _run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
              "report.tex"], REPORT_DIR)
    if not REPORT_PDF_INTERNAL.exists():
        sys.exit("report/report.pdf не создан.")
    shutil.copyfile(REPORT_PDF_INTERNAL, REPORT_PDF)
    print(f"Готово: {REPORT_PDF}")


def main() -> None:
    sys.path.insert(0, str(SRC))
    from experiments import main as run_experiments
    run_experiments(smoke=False)
    compile_report()


def data_only() -> None:
    sys.path.insert(0, str(SRC))
    from data import ensure_data
    ensure_data()


def experiments_only(smoke: bool = False) -> None:
    sys.path.insert(0, str(SRC))
    from experiments import main as run_experiments
    run_experiments(smoke=smoke)


def tables_only() -> None:
    sys.path.insert(0, str(SRC))
    import tables
    r = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    tables.make_tables(r)
    tables.make_macros(r)
    print("Таблицы и макросы обновлены.")


def clean() -> None:
    for f in list((REPORT_DIR / "figures").glob("*.pdf")) + \
             list((REPORT_DIR / "tables").glob("*.tex")):
        f.unlink()
    for suf in AUX:
        f = REPORT_DIR / f"report{suf}"
        if f.exists():
            f.unlink()
    for pdf in (REPORT_PDF_INTERNAL, REPORT_PDF):
        if pdf.exists():
            pdf.unlink()
    if RESULTS_JSON.exists():
        RESULTS_JSON.unlink()
    print("Производные файлы удалены.")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "clean":
        clean()
    elif arg == "data":
        data_only()
    elif arg == "experiments":
        experiments_only()
    elif arg == "smoke":
        experiments_only(smoke=True)
    elif arg == "tables":
        tables_only()
    elif arg == "report":
        compile_report()
    else:
        main()
