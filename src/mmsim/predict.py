"""Short-term mid-price direction prediction (10 / 50 / 100 events ahead).

Models: order-book-imbalance rule (baseline), multinomial logistic
regression, random forest and LightGBM.  DeepLOB is left as an optional
extension (no GPU is assumed).
Splits are chronological by trading day (train / validation / test), each
day is purged of its last h events so no label crosses a split boundary.
Metrics: balanced accuracy, multi-class Brier score (calibration),
reliability table, and markouts: the average realised mid move (ticks)
in the predicted direction -- the quantity a market maker can monetise.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from .config import TICK
from .features import FEATURES

CLASSES = np.array([-1.0, 0.0, 1.0])


def brier(proba: np.ndarray, y: np.ndarray) -> float:
    onehot = (y[:, None] == CLASSES[None, :]).astype(float)
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


class ImbalanceRule:
    """Predict the sign of level-1 imbalance when |imbalance| > threshold."""

    def fit(self, X, y):
        best = (-1, 0.3)
        for th in np.linspace(0.1, 0.9, 9):
            ba = balanced_accuracy_score(y, self._rule(X, th))
            if ba > best[0]:
                best = (ba, th)
        self.th = best[1]
        # empirical class frequencies per predicted class -> probabilities
        p = self._rule(X, self.th)
        self.table = {c: np.array([(y[p == c] == k).mean() if (p == c).any() else 1 / 3 for k in CLASSES])
                      for c in CLASSES}
        return self

    def _rule(self, X, th):
        imb = X[:, FEATURES.index("imb_l1")]
        return np.where(imb > th, 1.0, np.where(imb < -th, -1.0, 0.0))

    def predict(self, X):
        return self._rule(X, self.th)

    def predict_proba(self, X):
        p = self.predict(X)
        return np.vstack([self.table[c] for c in p])


def make_models():
    import lightgbm as lgb
    return {
        "imbalance_rule": ImbalanceRule(),
        "logistic": LogisticRegression(max_iter=500, C=1.0),
        "random_forest": RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=50,
                                                n_jobs=1, random_state=0),
        "lightgbm": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                       min_child_samples=100, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, verbose=-1, random_state=0),
    }


def fit_and_evaluate(day_frames: dict, cfg, h: int, sample_every: int = 3):
    """day_frames: {day: features DataFrame with 'mid'}.  Returns
    (metrics DataFrame, fitted models, scaler, test predictions dict)."""
    from .features import labels

    def stack(days, every):
        X, y, mv = [], [], []
        for d in days:
            f = day_frames[d]
            lab = labels(f["mid"].to_numpy(), h)
            fut = np.r_[f["mid"].to_numpy()[h:], np.full(h, np.nan)] - f["mid"].to_numpy()
            ok = ~np.isnan(lab)
            ok[:200] = False                              # warm-up of rolling features
            ok &= np.isfinite(f[FEATURES].to_numpy()).all(axis=1)   # e.g. one side of the book empty
            idx = np.where(ok)[0][::every]
            X.append(f[FEATURES].to_numpy()[idx])
            y.append(lab[idx])
            mv.append(fut[idx] / TICK)
        return np.vstack(X), np.concatenate(y), np.concatenate(mv)

    n_train = sum(len(day_frames[d]) for d in cfg.data.train_days)
    sample_every = max(sample_every, n_train // 400_000)     # cap training rows (real data: ~1M events/day)
    Xtr, ytr, _ = stack(cfg.data.train_days, sample_every)
    sc = StandardScaler().fit(Xtr)
    models = make_models()
    rows, test_pred = [], {}
    for name, m in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(Xtr if name == "imbalance_rule" else sc.transform(Xtr), ytr)
        for split, days in [("validation", cfg.data.valid_days), ("test", cfg.data.test_days)]:
            n_eval = sum(len(day_frames[d]) for d in days)
            X, y, mv = stack(days, max(1, n_eval // 600_000))     # evaluation sample cap (memory)
            Xs = X if name == "imbalance_rule" else sc.transform(X)
            proba = m.predict_proba(Xs)
            pred = CLASSES[np.argmax(proba, axis=1)]
            direction = proba[:, 2] - proba[:, 0]
            sig = np.sign(direction) * (np.abs(direction) > 0.1)
            rows.append({
                "model": name, "horizon": h, "split": split,
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "brier": brier(proba, y),
                "markout_ticks_per_signal": float(np.nanmean(mv[sig != 0] * sig[sig != 0])) if (sig != 0).any() else np.nan,
                "signal_rate": float((sig != 0).mean()),
                "corr_expected_vs_realised": float(np.corrcoef(direction, mv)[0, 1]),
            })
            if split == "test":
                test_pred[name] = (proba, y)
    return pd.DataFrame(rows), models, sc, test_pred


def reliability(proba: np.ndarray, y: np.ndarray, cls: float = 1.0, bins: int = 10) -> pd.DataFrame:
    k = list(CLASSES).index(cls)
    p = proba[:, k]
    hit = (y == cls).astype(float)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "hit": hit}).groupby("bin").agg(
        predicted=("p", "mean"), observed=("hit", "mean"), n=("hit", "size"))
    return df
