# -*- coding: utf-8 -*-
"""Форматирование чисел и сериализация результатов."""
from __future__ import annotations

import math

import numpy as np


def jsonable(obj):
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
    return obj


def fmt(x, nd: int = 2, undef: str = "не определено") -> str:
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


def fmt_pm(mean, std, nd: int = 3) -> str:
    if mean is None:
        return "не определено"
    if std is None:
        return fmt(mean, nd)
    return f"{fmt(mean, nd)}~$\\pm$~{fmt(std, nd)}"


def tex_escape(s: str) -> str:
    repl = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in str(s))


DIGIT_WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three",
               "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
               "8": "Eight", "9": "Nine"}


def macro_name(name: str) -> str:
    return "".join(DIGIT_WORDS.get(ch, ch) for ch in name)
