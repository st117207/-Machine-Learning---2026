# -*- coding: utf-8 -*-
"""Явные циклы обучения PyTorch, метрики и контрольные тесты."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
from sklearn.metrics import (confusion_matrix, f1_score, recall_score,
                             roc_auc_score)

from config import N_CLASSES

torch.set_num_threads(4)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def metric_block(y_true: np.ndarray, prob: np.ndarray) -> dict:
    """Метрики только по классам, где есть и положительные, и отрицательные."""
    y_true = np.asarray(y_true, dtype=int)
    pred = np.asarray(prob).argmax(axis=1)
    cnt = np.bincount(y_true, minlength=N_CLASSES)
    defined = (cnt > 0) & (cnt < len(y_true))
    labels = np.where(defined)[0]
    per = f1_score(y_true, pred, labels=np.arange(N_CLASSES), average=None,
                   zero_division=0)
    per_class = {int(c): (float(per[c]) if defined[c] else None)
                 for c in range(N_CLASSES)}
    if len(labels) == 0:
        macro_f1 = bal_acc = macro_auc = None
    else:
        macro_f1 = float(f1_score(y_true, pred, labels=labels,
                                  average="macro", zero_division=0))
        bal_acc = float(recall_score(y_true, pred, labels=labels,
                                     average="macro", zero_division=0))
        aucs = []
        for c in labels:
            yb = (y_true == c).astype(int)
            if 0 < yb.sum() < len(yb):
                aucs.append(float(roc_auc_score(yb, prob[:, c])))
        macro_auc = float(np.mean(aucs)) if aucs else None
    return {
        "n": int(len(y_true)),
        "defined": [bool(v) for v in defined],
        "defined_classes": [int(c) for c in labels],
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "macro_auc": macro_auc,
        "per_class_f1": per_class,
        "accuracy": float(np.mean(pred == y_true)),
        "confusion": confusion_matrix(y_true, pred,
                                      labels=np.arange(N_CLASSES)).tolist(),
    }


def batch_metric_table(y: np.ndarray, batch: np.ndarray,
                       prob: np.ndarray) -> dict:
    out = {}
    for b in range(1, 11):
        m = batch == b
        out[str(b)] = metric_block(y[m], prob[m])
    return out


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (64, 64)
    activation: str = "relu"
    optimizer: str = "adam"
    lr: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 1e-4
    epochs: int = 150
    patience: int = 20
    min_delta: float = 1e-4
    seed: int = 42
    class_weights: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _activation(name: str) -> torch.nn.Module | None:
    if name == "relu":
        return torch.nn.ReLU()
    if name == "tanh":
        return torch.nn.Tanh()
    if name == "identity":
        return None
    raise ValueError(f"Неизвестная активация: {name}")


def make_mlp(input_dim: int, cfg: TrainConfig) -> torch.nn.Module:
    layers: list[torch.nn.Module] = []
    prev = input_dim
    for w in cfg.hidden:
        layers.append(torch.nn.Linear(prev, w))
        act = _activation(cfg.activation)
        if act is not None:
            layers.append(act)
        prev = w
    layers.append(torch.nn.Linear(prev, N_CLASSES))
    return torch.nn.Sequential(*layers)


def n_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _optimizer(model: torch.nn.Module, cfg: TrainConfig):
    if cfg.optimizer == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9,
                               weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
    raise ValueError(f"Неизвестный оптимизатор: {cfg.optimizer}")


def _class_weights(y: np.ndarray) -> torch.Tensor:
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = np.where(cnt > 0, len(y) / (N_CLASSES * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w / w[w > 0].mean(), dtype=torch.float32)


def predict_proba(model: torch.nn.Module, X: np.ndarray,
                  batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32)
            out.append(torch.softmax(model(xb), dim=1).numpy())
    return np.concatenate(out, axis=0)


def train_classifier(Xtr: np.ndarray, ytr: np.ndarray,
                     Xval: np.ndarray, yval: np.ndarray,
                     cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(ytr, dtype=torch.long)
    model = make_mlp(Xt.shape[1], cfg)
    opt = _optimizer(model, cfg)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=_class_weights(ytr) if cfg.class_weights else None)
    g = torch.Generator().manual_seed(cfg.seed)

    best_state = copy.deepcopy(model.state_dict())
    best_score, best_epoch = -np.inf, 0
    bad = 0
    hist = {"epoch": [], "train_loss": [], "val_loss": [],
            "val_macro_f1": [], "val_balanced_accuracy": [],
            "val_macro_auc": [], "grad_norm": [], "weight_norm": [],
            "epoch_time": [], "grad_norm_layers": [], "weight_norm_layers": []}

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        total_loss = 0.0
        grad_acc, weight_acc = 0.0, 0.0
        grad_layers: dict[str, float] = {}
        weight_layers: dict[str, float] = {}
        for i in range(0, len(Xt), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(Xt[idx])
            loss = loss_fn(out, yt[idx])
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is not None:
                    v = float(p.grad.detach().norm(2))
                    grad_acc += v * v
                    grad_layers[name] = grad_layers.get(name, 0.0) + v * v
            opt.step()
            for name, p in model.named_parameters():
                v = float(p.detach().norm(2))
                weight_acc += v * v
                weight_layers[name] = weight_layers.get(name, 0.0) + v * v
            total_loss += float(loss.item()) * len(idx)

        prob = predict_proba(model, Xval)
        met = metric_block(yval, prob)
        val_loss = float(-np.mean(np.log(
            np.clip(prob[np.arange(len(yval)), yval], 1e-12, 1.0))))
        score = met["macro_f1"] if met["macro_f1"] is not None else -np.inf

        hist["epoch"].append(epoch)
        hist["train_loss"].append(total_loss / len(Xt))
        hist["val_loss"].append(val_loss)
        hist["val_macro_f1"].append(met["macro_f1"])
        hist["val_balanced_accuracy"].append(met["balanced_accuracy"])
        hist["val_macro_auc"].append(met["macro_auc"])
        hist["grad_norm"].append(float(np.sqrt(grad_acc)))
        hist["weight_norm"].append(float(np.sqrt(weight_acc)))
        hist["epoch_time"].append(time.perf_counter() - t0)
        hist["grad_norm_layers"].append(
            {k: float(np.sqrt(v)) for k, v in grad_layers.items()})
        hist["weight_norm_layers"].append(
            {k: float(np.sqrt(v)) for k, v in weight_layers.items()})

        if score > best_score + cfg.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
        if bad >= cfg.patience:
            break

    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": hist,
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(hist["epoch"][-1]),
        "best_val_macro_f1": (None if not np.isfinite(best_score)
                              else float(best_score)),
        "n_parameters": n_parameters(model),
        "config": cfg.to_dict(),
    }


def train_regressor(x: np.ndarray, y: np.ndarray,
                    xval: np.ndarray, yval: np.ndarray,
                    hidden=(32, 32), activation="tanh", lr=1e-2,
                    batch_size=64, epochs=600, patience=40,
                    seed=42) -> dict:
    """Контрольный тест: восстановление y = sin(x) обычной MLP."""
    set_seed(seed)
    mu, sd = float(x.mean()), float(x.std() or 1.0)
    xt = torch.as_tensor(((x - mu) / sd)[:, None], dtype=torch.float32)
    yt = torch.as_tensor(y[:, None], dtype=torch.float32)
    xv = torch.as_tensor(((xval - mu) / sd)[:, None], dtype=torch.float32)
    yv = torch.as_tensor(yval[:, None], dtype=torch.float32)

    layers: list[torch.nn.Module] = []
    prev = 1
    for w in hidden:
        layers.append(torch.nn.Linear(prev, w))
        layers.append(torch.nn.Tanh() if activation == "tanh"
                      else torch.nn.Identity())
        prev = w
    layers.append(torch.nn.Linear(prev, 1))
    model = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val, best_epoch, bad = np.inf, 0, 0
    hist = {"epoch": [], "train_mse": [], "val_mse": []}

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        total = 0.0
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(xv), yv).item())
        hist["epoch"].append(epoch)
        hist["train_mse"].append(total / len(xt))
        hist["val_mse"].append(val)
        if val < best_val - 1e-7:
            best_val, best_epoch, bad = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(((xval - mu) / sd)[:, None],
                                     dtype=torch.float32)).numpy().ravel()
    ss_res = float(np.sum((yval - pred) ** 2))
    ss_tot = float(np.sum((yval - yval.mean()) ** 2))
    return {
        "model": model, "history": hist, "mu": mu, "sd": sd,
        "best_epoch": int(best_epoch), "stopped_epoch": int(hist["epoch"][-1]),
        "r2": 1.0 - ss_res / ss_tot,
        "rmse": float(np.sqrt(np.mean((yval - pred) ** 2))),
        "n_parameters": n_parameters(model),
    }
