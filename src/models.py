"""Neural models (PyTorch) and the improved loss (colloquium Eq. 1).

L_B = 1 / (|B| * s_bar) * sum_{j in B} s_j * sum_k w_k * q_jk * (1 - p_jk)^gamma * (-log p_jk)
w_k = (N / (K * n_k)) ** beta,  s_j = m_j ** alpha,  s_bar = mean of s over the whole fold.
With q one-hot, s = 1, w = 1, gamma = 0 this is ordinary cross-entropy.
"""
from __future__ import annotations

import copy
import os
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import f1_score

K = 10


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")  # MPS is not bit-reproducible; CPU is used locally


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden=(128, 128), dropout: float = 0.0, batchnorm: bool = True,
                 n_out: int = K):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h)]
            if batchnorm:
                layers += [nn.BatchNorm1d(h)]
            layers += [nn.ReLU()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            d = h
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def weighted_focal_loss(logits, q, s, w, gamma: float, s_bar: float):
    """Eq. (1). logits: B x K; q: B x K soft labels; s: B row weights; w: K class weights."""
    logp = Fn.log_softmax(logits, dim=1)
    term = q * (-logp) * w[None, :]
    if gamma > 0:
        term = term * (1.0 - logp.exp()).clamp_min(0).pow(gamma)
    return (s * term.sum(dim=1)).sum() / (logits.shape[0] * s_bar)


def class_weights(class_counts: np.ndarray, beta: float) -> np.ndarray:
    n = np.maximum(class_counts.astype(np.float64), 1.0)
    return (n.sum() / (len(n) * n)) ** beta


@torch.no_grad()
def predict_proba(model, X: np.ndarray, dev=None, batch: int = 65536) -> np.ndarray:
    dev = dev or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], device=dev)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y, yhat, k: int = K) -> float:
    return f1_score(y, yhat, average="macro", labels=list(range(k)), zero_division=0)


def train_mlp(X: np.ndarray, Q: np.ndarray, s: np.ndarray, Xva: np.ndarray, yva: np.ndarray, *,
              hidden=(128, 128), dropout=0.0, batchnorm=True, lr=3e-4, batch_size=1024,
              max_epochs=60, patience=10, gamma=0.0, w=None, seed=0, log=print, tag=""):
    """Train with mini-batch Adam; early stopping on validation macro-F1. Returns (model, history)."""
    set_seed(seed)
    dev = device()
    n_out = Q.shape[1]
    model = MLP(X.shape[1], hidden, dropout, batchnorm, n_out=n_out).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(X, device=dev)
    Qt = torch.as_tensor(Q.astype(np.float32), device=dev)
    St = torch.as_tensor(s.astype(np.float32), device=dev)
    Wt = torch.as_tensor((np.ones(n_out) if w is None else w).astype(np.float32), device=dev)
    s_bar = float(s.mean())
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(X)
    best, best_state, wait, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(dev)
        tot = 0.0
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            if len(b) < 2:
                continue
            loss = weighted_focal_loss(model(Xt[b]), Qt[b], St[b], Wt, gamma, s_bar)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        p = predict_proba(model, Xva, dev)
        f1 = macro_f1(yva, p.argmax(1), n_out)
        val_ce = float(-np.log(np.clip(p[np.arange(len(yva)), yva], 1e-12, 1)).mean())
        hist.append({"epoch": ep, "train_loss": tot / n, "val_ce": val_ce, "val_macro_f1": f1})
        if f1 > best:
            best, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if ep % 5 == 0 or ep == 1:
            log(f"  {tag} epoch {ep:3d} loss {tot / n:.4f} val-CE {val_ce:.4f} val-macroF1 {f1:.4f} "
                f"best {best:.4f} ({time.time() - t0:.0f}s)")
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, hist
