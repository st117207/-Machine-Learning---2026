# -*- coding: utf-8 -*-
"""Форматирование чисел, сериализация результатов и мелкие утилиты."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def jsonable(obj):
    """Рекурсивно приводит объект к JSON-совместимому виду."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt(x, nd: int = 3, undef: str = "не определено") -> str:
    if x is None:
        return undef
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return undef
    if abs(v) < 0.5 * 10.0 ** (-nd):
        v = 0.0
    s = f"{v:.{nd}f}".replace(".", ",")
    if s.startswith("-"):
        s = r"\textminus{}" + s[1:]
    return s


def fmt_pct(x, nd: int = 1, undef: str = "не определено") -> str:
    if x is None:
        return undef
    return fmt(100.0 * float(x), nd) + r"\,\%"


def fmt_pm(mean, std, nd: int = 3) -> str:
    if mean is None:
        return "не определено"
    if std is None:
        return fmt(mean, nd)
    return f"{fmt(mean, nd)}~$\\pm$~{fmt(std, nd)}"


def fmt_int(x) -> str:
    if x is None:
        return "не определено"
    return f"{int(round(float(x)))}"


def fmt_sec(x, nd: int = 1) -> str:
    if x is None:
        return "не определено"
    return fmt(x, nd)


def tex_escape(s: str) -> str:
    repl = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in str(s))


DIGIT_WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three",
               "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
               "8": "Eight", "9": "Nine"}


def macro_name(name: str) -> str:
    """Имя LaTeX-макроса: цифры заменяются словами, остальное как есть."""
    return "".join(DIGIT_WORDS.get(ch, ch) for ch in name)
