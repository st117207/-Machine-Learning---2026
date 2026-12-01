# -*- coding: utf-8 -*-
"""PyTorch-модели (ResNet1D и отключения), явный цикл обучения и метрики.

Принцип архитектуры (ResNet1D, по мотивам Wang, Yan, Oates, 2017):
    ствол: Conv1d(k=7) -> BN -> ReLU -> MaxPool(2)          (152 -> 76)
    остаточный блок (две свёртки, как в ResNet):
        F(x) = W2 * ReLU(BN(W1 * ReLU(BN(x))))              (k=5, padding)
        y    = ReLU(F(x) + x)                               (связь identity)
    классификатор: GAP -> Dropout -> Linear(1)
В варианте без остаточных связей y = ReLU(F(x)): ствол ровно тот же, убрана
только тождественная связь. Это и есть «эксперимент с отключением компонента».
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

from config import (BASE_CHANNELS, CPU_TIME_LIMIT, KERNEL_SIZE, MAX_EPOCHS,
                    N_RES_BLOCKS, PATIENCE, SERIES_LENGTH, STEM_KERNEL)

torch.set_num_threads(4)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# Архитектуры
# ---------------------------------------------------------------------------
class SEBlock(torch.nn.Module):
    """Squeeze-and-Excitation: перевзвешивание каналов по глобальному среднему."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = torch.nn.Linear(channels, hidden)
        self.fc2 = torch.nn.Linear(hidden, channels)

    def forward(self, x):
        w = torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean(dim=2)))))
        return x * w[:, :, None]


class ResBlock1D(torch.nn.Module):
    def __init__(self, channels: int, k: int, residual: bool = True,
                 se: bool = False):
        super().__init__()
        pad = k // 2
        self.residual = residual
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.conv1 = torch.nn.Conv1d(channels, channels, k, padding=pad)
        self.bn2 = torch.nn.BatchNorm1d(channels)
        self.conv2 = torch.nn.Conv1d(channels, channels, k, padding=pad)
        self.se = SEBlock(channels) if se else None
        if residual:
            # «нулевая» инициализация предпоследней BN — только для ветви F(x):
            # блок стартует как тождественное отображение. Без остаточной
            # связи так делать нельзя (ветвь — единственный путь сигнала).
            torch.nn.init.zeros_(self.bn2.weight)
            torch.nn.init.zeros_(self.bn2.bias)

    def forward(self, x):
        out = self.conv2(torch.relu(self.bn1(x)))
        out = self.bn2(out)
        if self.se is not None:
            out = self.se(out)
        if self.residual:
            out = out + x
        return torch.relu(out)


class ResNet1D(torch.nn.Module):
    def __init__(self, channels: int = BASE_CHANNELS, n_blocks: int = N_RES_BLOCKS,
                 k: int = KERNEL_SIZE, stem: bool = True, residual: bool = True,
                 se: bool = False):
        super().__init__()
        self.stem = stem
        if stem:
            self.stem_block = torch.nn.Sequential(
                torch.nn.Conv1d(1, channels, STEM_KERNEL, padding=STEM_KERNEL // 2),
                torch.nn.BatchNorm1d(channels),
                torch.nn.ReLU(),
                torch.nn.MaxPool1d(2),
            )
        else:
            # без ствола: канал -> ширина через точечную свёртку, без
            # понижения размерности и без начального свёрточного слоя
            self.stem_block = torch.nn.Sequential(
                torch.nn.Conv1d(1, channels, 1),
                torch.nn.ReLU(),
            )
        self.blocks = torch.nn.ModuleList(
            [ResBlock1D(channels, k, residual=residual, se=se)
             for _ in range(n_blocks)])
        self.head_bn = torch.nn.BatchNorm1d(channels)
        self.dropout = torch.nn.Dropout(0.3)
        self.fc = torch.nn.Linear(channels, 1)

    def forward(self, x):
        x = self.stem_block(x.unsqueeze(1))
        for b in self.blocks:
            x = b(x)
        x = torch.relu(self.head_bn(x))
        x = x.mean(dim=2)                    # global average pooling
        return self.fc(self.dropout(x)).squeeze(1)


def make_model(variant: str = "resnet", channels: int = BASE_CHANNELS,
               n_blocks: int = N_RES_BLOCKS) -> torch.nn.Module:
    if variant == "resnet":
        return ResNet1D(channels, n_blocks, residual=True, stem=True, se=False)
    if variant == "no_residual":
        return ResNet1D(channels, n_blocks, residual=False, stem=True, se=False)
    if variant == "no_stem":
        return ResNet1D(channels, n_blocks, residual=True, stem=False, se=False)
    if variant == "no_se":
        return ResNet1D(channels, n_blocks, residual=True, stem=True, se=True)
    raise ValueError(f"Неизвестный вариант модели: {variant}")


def n_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------
def metrics_at_threshold(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    f1_pos = f1_score(y, pred, pos_label=1, zero_division=0)
    f1_macro = f1_score(y, pred, average="macro", zero_division=0)
    f1_neg = f1_score(y, pred, pos_label=0, zero_division=0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (recall + specificity)
    # цена ошибки в эксплуатации: пропуск дефекта дороже ложной тревоги
    fn_cost = int(fn)
    fp_cost = int(fp)
    return {
        "threshold": float(thr),
        "accuracy": float(np.mean(pred == y)),
        "f1_positive": float(f1_pos),
        "f1_macro": float(f1_macro),
        "f1_normal": float(f1_neg),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "balanced_accuracy": float(bal),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "missed_defect": fn_cost,
        "false_alarm": fp_cost,
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float,
                      by_class: bool = True) -> dict:
    out = metrics_at_threshold(y, p, thr)
    out["pr_auc"] = None if len(np.unique(y)) < 2 else float(
        average_precision_score(y, p))
    out["roc_auc"] = None if len(np.unique(y)) < 2 else float(
        roc_auc_score(y, p))
    if by_class:
        out["by_class"] = {str(c): float(f1_score(
            y, (p >= thr).astype(int), labels=[c], average="macro",
            zero_division=0)) for c in range(2)}
    return out


def curves(y: np.ndarray, p: np.ndarray) -> dict:
    """ROC- и PR-точки для рисунков."""
    if len(np.unique(y)) < 2:
        return {"roc": {"fpr": [], "tpr": []}, "pr": {"recall": [], "precision": []}}
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    return {
        "roc": {"fpr": fpr, "tpr": tpr},
        "pr": {"recall": rec, "precision": prec},
    }


def sweep_thresholds(y: np.ndarray, p: np.ndarray,
                     grid: list[float]) -> list[dict]:
    return [{"threshold": float(t), "f1_positive": float(
                f1_score(y, (p >= t).astype(int), pos_label=1, zero_division=0)),
             "precision": float(((p >= t) & (y == 1)).sum()
                                / max(((p >= t)).sum(), 1)),
             "recall": float(((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1)),
             "specificity": float(((p < t) & (y == 0)).sum() / max((y == 0).sum(), 1))}
            for t in grid]


def choose_threshold_by_f1(y: np.ndarray, p: np.ndarray,
                           grid: list[float]) -> tuple[float, dict]:
    """Порог максимизирует F1 по аномальному классу на валидации (не на тесте).

    Уточнение: сначала выбирается порог по грубой сетке ``grid``, затем он
    уточняется по всем наблюдаемым значениям вероятности (кандидаты —
    середины между соседними значениями на валидации). Без уточнения грубая
    сетка 0,05…0,95 пропускает узкое плато F1 и почти всё относит к аномалии.
    """
    def _best_thr(cands):
        best_t, best = float(cands[0]), -1.0
        for t in cands:
            f1 = f1_score(y, (p >= t).astype(int), pos_label=1, zero_division=0)
            if f1 > best + 1e-12:
                best, best_t = f1, float(t)
        return best_t, best

    coarse_t, _ = _best_thr(grid)
    uniq = np.unique(p)
    mids = (uniq[:-1] + uniq[1:]) / 2.0 if len(uniq) > 1 else np.array([0.5])
    # уточняем вокруг грубого порога в окне ±0,1
    local = mids[np.abs(mids - coarse_t) <= 0.1]
    cands = np.unique(np.concatenate([[coarse_t], local])) if len(local) else np.array([coarse_t])
    t, _ = _best_thr(cands)
    return float(t), metrics_at_threshold(y, p, t)


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    variant: str = "resnet"
    channels: int = BASE_CHANNELS
    n_blocks: int = N_RES_BLOCKS
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    class_weight: bool = True
    pos_weight: float | None = None   # None -> веса классов по частотам
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _tensor(X, y=None):
    xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    if y is None:
        return xt
    return xt, torch.as_tensor(np.asarray(y), dtype=torch.float32)


def predict_logit(model, X) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            xb = torch.as_tensor(X[i:i + 2048], dtype=torch.float32)
            out.append(model(xb).numpy())
    return np.concatenate(out)


def predict_proba(model, X) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-predict_logit(model, X)))


def _pos_weight(y: np.ndarray, cfg: TrainConfig) -> float | None:
    if not cfg.class_weight:
        return None
    if cfg.pos_weight is not None:
        return cfg.pos_weight
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    return float(n_neg / n_pos)


def train_classifier(Xtr, ytr, Xval, yval, cfg: TrainConfig,
                     time_limit: float = CPU_TIME_LIMIT) -> dict:
    set_seed(cfg.seed)
    Xt, yt = _tensor(Xtr, ytr)
    model = make_model(cfg.variant, cfg.channels, cfg.n_blocks)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    pw = _pos_weight(ytr, cfg)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=None if pw is None else torch.tensor(pw, dtype=torch.float32))
    gen = torch.Generator().manual_seed(cfg.seed)

    best_state = copy.deepcopy(model.state_dict())
    best_score, best_epoch, bad = -np.inf, 0, 0
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": [],
            "val_roc_auc": [], "epoch_time": [], "lr": []}
    t_start = time.perf_counter()
    stopped_reason = "patience"

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total = 0.0
        for i in range(0, len(Xt), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            logit = model(Xt[idx])
            loss = loss_fn(logit, yt[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)

        model.eval()
        with torch.no_grad():
            pv = 1.0 / (1.0 + np.exp(-model(torch.as_tensor(Xval, dtype=torch.float32)).numpy()))
        val_loss = float(-np.mean(
            yval * np.log(np.clip(pv, 1e-12, 1.0)) +
            (1 - yval) * np.log(np.clip(1 - pv, 1e-12, 1.0))))
        pr = float(average_precision_score(yval, pv)) if len(np.unique(yval)) > 1 else 0.5
        roc = float(roc_auc_score(yval, pv)) if len(np.unique(yval)) > 1 else 0.5
        score = pr

        hist["epoch"].append(epoch)
        hist["train_loss"].append(total / len(Xt))
        hist["val_loss"].append(val_loss)
        hist["val_pr_auc"].append(pr)
        hist["val_roc_auc"].append(roc)
        hist["epoch_time"].append(time.perf_counter() - t0)
        hist["lr"].append(cfg.lr)

        if score > best_score + 1e-6:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= cfg.patience:
            break
        if time.perf_counter() - t_start > time_limit:
            stopped_reason = "time_limit"
            break

    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t_start
    return {
        "model": model,
        "history": hist,
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(hist["epoch"][-1]),
        "best_val_score": float(best_score),
        "train_seconds": float(elapsed),
        "stopped_reason": stopped_reason,
        "n_parameters": n_parameters(model),
        "config": cfg.to_dict(),
        "pos_weight": pw,
    }
