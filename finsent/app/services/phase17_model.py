"""Phase 17 models: walk-forward development, calibration, ablations, clustered statistics, test lock."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

NEWS = [
    "n_articles", "score_mean", "score_min", "score_max", "score_sum", "roundup_share",
    "ev_earnings", "ev_guidance", "ev_upgrade", "ev_downgrade", "ev_deal", "ev_legal", "ev_capital", "ev_product", "ev_price_recap", "ev_options",
]
NOVELTY = ["fresh_score", "novelty_max", "novelty_mean", "prior_7d", "burst", "targeted_score", "n_targeted"]
MOMENTUM = ["mom_1d", "mom_5d", "mom_20d", "abs_1d", "volume_ratio", "mkt_1d", "mkt_5d"]
VOLATILITY = ["vol_20d", "vol_60d", "mkt_vol"]
INTRADAY = ["since_close", "minute"]

FEATURE_SETS: dict[str, list[str]] = {
    "news_only": NEWS,
    "momentum_only": MOMENTUM + VOLATILITY,
    "news_plus_momentum": NEWS + MOMENTUM + VOLATILITY,
    "full": NEWS + NOVELTY + MOMENTUM + VOLATILITY,
}


class TestAlreadyEvaluatedError(RuntimeError):
    __test__ = False


class LinearModel:
    """Regularised logistic regression; optionally also reads the mean headline embedding."""

    def __init__(self, c: float, embedding_scale: float = 0.0) -> None:
        self.c, self.embedding_scale = c, embedding_scale

    def _matrix(self, x: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        scaled = np.clip(np.nan_to_num((x - self.center) / self.scale), -5, 5)
        return np.hstack([scaled, vectors * self.embedding_scale]) if self.embedding_scale else scaled

    def fit(self, x: np.ndarray, vectors: np.ndarray, y: np.ndarray) -> LinearModel:
        self.center, self.scale = np.nanmean(x, axis=0), np.nanstd(x, axis=0) + 1e-9
        self.model = LogisticRegression(C=self.c, max_iter=2000).fit(self._matrix(x, vectors), y)
        return self

    def predict(self, x: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._matrix(x, vectors))[:, 1]


class BoostedModel:
    def __init__(self, leaves: int, minimum_leaf: int) -> None:
        self.leaves, self.minimum_leaf = leaves, minimum_leaf

    def fit(self, x: np.ndarray, vectors: np.ndarray, y: np.ndarray) -> BoostedModel:
        self.model = HistGradientBoostingClassifier(
            learning_rate=0.04, max_iter=200, max_leaf_nodes=self.leaves, min_samples_leaf=self.minimum_leaf,
            l2_regularization=5.0, early_stopping=False, random_state=17,
        ).fit(x, y)
        return self

    def predict(self, x: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1]


CANDIDATES: dict[str, Any] = {
    "logistic": lambda: LinearModel(0.01),
    "logistic_text": lambda: LinearModel(0.01, embedding_scale=3.0),
    "boosted_small": lambda: BoostedModel(7, 200),
    "boosted_medium": lambda: BoostedModel(15, 400),
}


def matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return frame[features].astype(float).to_numpy()


def walk_forward(
    frame: pd.DataFrame, vectors: np.ndarray, y: np.ndarray, features: list[str], candidate: str,
    cuts: list[pd.Timestamp], end: pd.Timestamp, exit_column: str,
) -> np.ndarray:
    """Out-of-fold probabilities. Each fold trains only on rows whose outcome was known before the cut."""
    x = matrix(frame, features)
    entry, leave = frame["session"].to_numpy(), frame[exit_column].to_numpy()
    usable = np.isfinite(y)
    out = np.full(len(frame), np.nan)
    for index, cut in enumerate(cuts):
        stop = cuts[index + 1] if index + 1 < len(cuts) else end
        train = usable & (leave < np.datetime64(cut))
        valid = usable & (entry >= np.datetime64(cut)) & (entry < np.datetime64(stop))
        if train.sum() < 500 or not valid.any():
            continue
        out[valid] = CANDIDATES[candidate]().fit(x[train], vectors[train], y[train]).predict(x[valid], vectors[valid])
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt scaling, fitted on walk-forward development predictions only."""
    keep = np.isfinite(p) & np.isfinite(y)
    model = LogisticRegression(C=1e6).fit(_logit(p[keep])[:, None], y[keep])
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def apply_platt(p: np.ndarray, scaling: tuple[float, float]) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(scaling[0] * _logit(p) + scaling[1])))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    index = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((index == b).mean() * abs(y[index == b].mean() - p[index == b].mean()) for b in range(bins) if (index == b).any()))


def score(y: np.ndarray, p: np.ndarray, prior: float, threshold: float = 0.5) -> dict[str, float]:
    """``prior`` is the development base rate; the majority baseline uses it, not the test labels."""
    guess = (p >= threshold).astype(int)
    confidence = np.abs(p - 0.5)
    top = confidence >= np.quantile(confidence, 0.9)
    return {
        "n": int(len(y)), "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p)),
        "accuracy": float((guess == y).mean()),
        "majority_accuracy": float((y == int(prior >= 0.5)).mean()),
        "best_constant_accuracy": float(max(y.mean(), 1 - y.mean())),
        "balanced_accuracy": float(balanced_accuracy_score(y, guess)), "macro_f1": float(f1_score(y, guess, average="macro")),
        "brier": float(brier_score_loss(y, p)), "brier_prior": float(np.mean((y - prior) ** 2)),
        "ece": expected_calibration_error(y, p), "top_decile_accuracy": float((guess[top] == y[top]).mean()),
        "balanced_accuracy_at_prior": float(balanced_accuracy_score(y, p >= prior)),
        "top_decile_hit_rate": float(y[p >= np.quantile(p, 0.9)].mean()),
    }


def cluster_bootstrap(
    clusters: np.ndarray, statistic: Any, *, draws: int = 1000, seed: int = 17,
) -> tuple[float, float]:
    """95% interval resampling whole clusters (all stocks in a trading week stay together)."""
    codes, labels = pd.factorize(clusters)
    members = [np.flatnonzero(codes == code) for code in range(len(labels))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        try:
            values.append(statistic(rows))
        except ValueError:
            continue
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


@dataclass(frozen=True, slots=True)
class TestLock:
    """Write-once protocol. Test labels may only be scored against a matching, unused lock."""

    __test__ = False
    directory: Path

    @property
    def protocol_path(self) -> Path:
        return self.directory / "PROTOCOL_LOCK.json"

    @property
    def result_path(self) -> Path:
        return self.directory / "FINAL_RESULTS.json"

    def write(self, protocol: dict[str, Any]) -> str:
        if self.protocol_path.exists():
            raise TestAlreadyEvaluatedError(f"{self.protocol_path} already exists; the protocol is frozen.")
        digest = protocol_hash(protocol)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.protocol_path.write_text(json.dumps({"sha256": digest, "locked_at": datetime.now(timezone.utc).isoformat(), "protocol": protocol}, indent=2, sort_keys=True), encoding="utf-8")
        return digest

    def open_for_test(self) -> dict[str, Any]:
        if self.result_path.exists():
            raise TestAlreadyEvaluatedError("The locked test was already evaluated; it cannot be run again.")
        payload = json.loads(self.protocol_path.read_text(encoding="utf-8"))
        if protocol_hash(payload["protocol"]) != payload["sha256"]:
            raise TestAlreadyEvaluatedError("The protocol changed after it was locked.")
        return payload["protocol"]

    def finish(self, results: dict[str, Any]) -> None:
        if self.result_path.exists():
            raise TestAlreadyEvaluatedError("Results already exist.")
        self.result_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")


def protocol_hash(protocol: dict[str, Any]) -> str:
    return sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
