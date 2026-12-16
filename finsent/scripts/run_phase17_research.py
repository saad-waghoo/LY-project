"""Phase 17: large-scale, leakage-controlled re-evaluation.

    python -m finsent.scripts.run_phase17_research score    # FinBERT scores and headline embeddings
    python -m finsent.scripts.run_phase17_research build    # observations; test labels go to their own file
    python -m finsent.scripts.run_phase17_research develop  # walk-forward selection on development data
    python -m finsent.scripts.run_phase17_research lock     # freeze the protocol
    python -m finsent.scripts.run_phase17_research evaluate # score the locked test once
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finsent.app.config.settings import settings
from finsent.app.services import phase17_data as data
from finsent.app.services import phase17_model as model
from finsent.app.services.research_provenance import PROJECT_ROOT, file_digest, research_provenance
from finsent.app.services.symbol_registry import US_SYMBOLS

DATA_DIR = PROJECT_ROOT / "data" / "research_sources" / "phase17"
OUTPUT_DIR = PROJECT_ROOT / "output" / "research" / "phase17"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NAMES = {symbol.ticker: symbol.display_name for symbol in US_SYMBOLS}
SECTORS = {symbol.ticker: symbol.sector or "" for symbol in US_SYMBOLS}
IMPACT_MOVE = 0.02
STUDIES: dict[str, dict[str, Any]] = {
    "fnspid": {
        "dev": ("2016-07-01", "2023-03-31"), "test": ("2023-04-03", "2023-12-31"),
        "cuts": ["2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"],
        "horizons": ["1d", "3d", "5d"], "keys": ["ticker", "session"],
    },
    "alpaca": {
        "dev": ("2026-04-29", "2026-08-31"), "test": ("2026-09-01", "2026-12-15"),
        "cuts": ["2026-06-15", "2026-07-01", "2026-07-15", "2026-08-01", "2026-08-15"],
        "horizons": ["1h", "close", "1d", "3d"], "keys": ["ticker", "session", "entry_at"],
    },
}


def load_articles(study: str) -> pd.DataFrame:
    if study == "fnspid":
        raw = pd.read_parquet(DATA_DIR / "fnspid_raw.parquet")
        raw = raw[raw["published"] >= "2016-06-01"]
    else:
        news = pd.read_parquet(DATA_DIR / "alpaca_news.parquet")
        raw = news.assign(ticker=news["symbols"].str.split(",")).explode("ticker").rename(columns={"created_at": "published", "headline": "title"})
        raw = raw[raw["ticker"].isin(NAMES)]
    raw = raw[["ticker", "published", "title", "summary"]].copy()
    raw["title"] = raw["title"].fillna("").str.strip()
    raw["summary"] = raw["summary"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    raw["title_key"] = raw["title"].map(data.normalize_title)
    raw = raw[raw["title_key"].str.len() >= 10]
    raw["published"] = pd.to_datetime(raw["published"], utc=True, errors="coerce", format="mixed").dt.tz_localize(None)
    raw = raw.dropna(subset=["published"]).sort_values(["published", "ticker", "title_key"])
    raw["day"] = raw["published"].dt.normalize()
    # The same headline for the same stock on the same day is one article, whichever feed carried it.
    raw = raw.sort_values("summary", key=lambda value: value.str.len(), ascending=False, kind="stable").drop_duplicates(["ticker", "day", "title_key"])
    raw["text"] = (raw["title"] + ". " + raw["summary"].str.slice(0, 300)).str.strip()
    return raw.sort_values(["published", "ticker", "title_key"]).reset_index(drop=True)


def _encode(model_name: str, texts: list[str], *, classify: bool, batch: int = 256, max_length: int = 96) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    loader = AutoModelForSequenceClassification if classify else AutoModel
    network = loader.from_pretrained(model_name).to(device).eval()
    order = np.argsort([len(text) for text in texts])
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            inputs = tokenizer([texts[i] for i in order[start : start + batch]], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            output = network(**inputs)
            if classify:
                labels = {name.lower(): index for index, name in network.config.id2label.items()}
                values = torch.softmax(output.logits, dim=1)[:, [labels["positive"], labels["negative"], labels["neutral"]]]
            else:
                mask = inputs["attention_mask"].unsqueeze(-1)
                values = torch.nn.functional.normalize((output.last_hidden_state * mask).sum(1) / mask.sum(1), dim=1)
            rows.append(values.float().cpu().numpy())
            if start // batch % 200 == 0:
                print(f"  {model_name}: {start:,}/{len(order):,}", flush=True)
    result = np.empty((len(texts), rows[0].shape[1]), dtype=np.float32)
    result[order] = np.vstack(rows)
    return result


def score(study: str) -> None:
    articles = load_articles(study)
    texts, titles = articles["text"].drop_duplicates(), articles["title"].drop_duplicates()
    print(f"{study}: {len(articles):,} articles, {len(texts):,} unique texts", flush=True)
    probabilities = pd.DataFrame(_encode(settings.model_name, texts.tolist(), classify=True), columns=["positive", "negative", "neutral"])
    probabilities.insert(0, "text", texts.to_numpy())
    probabilities.to_parquet(DATA_DIR / f"{study}_finbert.parquet")
    np.savez_compressed(DATA_DIR / f"{study}_embeddings.npz", title=titles.to_numpy(dtype=str), vector=_encode(EMBEDDING_MODEL, titles.tolist(), classify=False, max_length=48).astype(np.float16))


def build(study: str) -> None:
    config = STUDIES[study]
    articles = load_articles(study)
    sentiment = pd.read_parquet(DATA_DIR / f"{study}_finbert.parquet").set_index("text")
    articles["score"] = articles["text"].map(sentiment["positive"] - sentiment["negative"]).to_numpy()
    stored = np.load(DATA_DIR / f"{study}_embeddings.npz")
    lookup = {title: index for index, title in enumerate(stored["title"])}
    vectors = stored["vector"].astype(np.float32)[articles["title"].map(lookup).to_numpy()]
    panel = data.daily_panel(pd.read_parquet(DATA_DIR / "bars_1d.parquet"))
    market = data.market_features(panel, SECTORS)

    if study == "fnspid":
        articles["session"] = data.date_only_entry_session(articles["published"], panel.sessions)
        articles["available_at"] = articles["session"]
    else:
        bars = data.regular_session_bars(pd.read_parquet(DATA_DIR / "bars_15m.parquet"))
        starts = pd.DatetimeIndex(np.sort(bars.loc[bars["ticker"] == "SPY", "start"].unique()))
        articles["entry_at"] = data.exact_entry_time(articles["published"], starts)
        articles["session"] = articles["entry_at"].dt.tz_localize("UTC").dt.tz_convert(data.NY).dt.tz_localize(None).dt.normalize()
        articles["available_at"] = articles["published"]
    keep = articles["session"].notna().to_numpy()
    articles, vectors = articles[keep].reset_index(drop=True), vectors[keep]
    articles = data.add_novelty(data.add_article_flags(articles, NAMES), vectors)
    frame, embedded = data.aggregate_news(articles, config["keys"], vectors)
    frame = data.attach_market(frame, market)
    if study == "fnspid":
        frame = data.daily_abnormal_returns(frame, panel, market)
        # Only observations whose news all carries one trading date have a well-defined news day.
        frame["abn_reaction"] = data.news_day_reaction(frame, panel, market, frame["last_day"]).where(frame["first_day"] == frame["last_day"])
    else:
        frame = data.intraday_outcomes(frame, bars, panel, market)
        frame["abn_reaction"] = data.news_day_reaction(frame, panel, market, frame["session"])
        local = frame["entry_at"].dt.tz_localize("UTC").dt.tz_convert(data.NY)
        frame["minute"] = local.dt.hour * 60 + local.dt.minute
        sessions = panel.sessions
        row = sessions.get_indexer(frame["session"])
        for name, ahead in {"1h": 0, "close": 0, "1d": 1, "3d": 3}.items():
            frame[f"exit_{name}"] = sessions.to_numpy()[np.minimum(row + ahead, len(sessions) - 1)]

    labels = [column for column in frame if column.startswith("abn_")]
    ready = (frame["beta"].notna() & frame["vol_20d"].notna()).to_numpy()
    dev = ready & frame["session"].between(*config["dev"]).to_numpy()
    test = ready & frame["session"].between(*config["test"]).to_numpy()
    frame[dev].to_parquet(DATA_DIR / f"{study}_dev.parquet", index=False)
    frame[test].drop(columns=labels).to_parquet(DATA_DIR / f"{study}_test_features.parquet", index=False)
    frame.loc[test, config["keys"] + labels].to_parquet(DATA_DIR / f"{study}_test_labels.parquet", index=False)
    np.save(DATA_DIR / f"{study}_dev_vectors.npy", embedded[dev])
    np.save(DATA_DIR / f"{study}_test_vectors.npy", embedded[test])

    used = frame[dev | test]
    audit = {
        "articles": int(len(articles)), "observations": int(len(used)), "development": int(dev.sum()), "test": int(test.sum()),
        "development_stocks": int(frame[dev]["ticker"].nunique()), "test_stocks": int(frame[test]["ticker"].nunique()),
        "development_sessions": int(frame[dev]["session"].nunique()), "test_sessions": int(frame[test]["session"].nunique()),
        "stocks_without_observations": sorted(set(NAMES) - set(used["ticker"])),
        "dropped_for_missing_price_history": {ticker: int(count) for ticker, count in frame[~ready]["ticker"].value_counts().items()},
        "articles_per_observation": float(used["n_articles"].mean()),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{study}_data_audit.json").write_text(json.dumps(audit, indent=2))
    print(study, json.dumps({key: value for key, value in audit.items() if not isinstance(value, (dict, list))}, indent=1))


def target(frame: pd.DataFrame, task: str, horizon: str) -> np.ndarray:
    value = frame[f"abn_{horizon}"].to_numpy()
    outcome = value > 0 if task == "direction" else np.abs(value) >= IMPACT_MOVE
    return np.where(np.isfinite(value), outcome.astype(float), np.nan)


def feature_sets(study: str) -> dict[str, list[str]]:
    extra = model.INTRADAY if study == "alpaca" else []
    sets = {name: columns + (extra if name in {"momentum_only", "news_plus_momentum", "full"} else []) for name, columns in model.FEATURE_SETS.items()}
    return {**sets, "volatility_only": model.VOLATILITY}


def text_for(name: str, vectors: np.ndarray) -> np.ndarray:
    """Market-only feature sets must not see headline text through the embedding."""
    return np.zeros_like(vectors) if name in {"momentum_only", "volatility_only"} else vectors


def weeks(frame: pd.DataFrame) -> np.ndarray:
    return frame["session"].dt.to_period("W").astype(str).to_numpy()


def reaction_agreement(frame: pd.DataFrame, *, intervals: bool) -> dict[str, Any]:
    """How often FinBERT's sign matches the same-day abnormal move. Nothing is fitted.

    Headlines that describe the price move itself, and roundups naming many stocks, are left out.
    """
    eligible = frame["abn_reaction"].notna() & (frame["abn_reaction"] != 0) & (frame["n_targeted"] > 0) & ~frame["ev_price_recap"].astype(bool) & (frame["roundup_share"] == 0)
    output: dict[str, Any] = {"eligible": int(eligible.sum())}
    for name, minimum in {"any_opinion": 0.15, "strong_opinion": 0.75}.items():
        rows = frame[eligible & (frame["targeted_score"].abs() >= minimum)]
        up, right = (rows["abn_reaction"] > 0).to_numpy(), ((rows["targeted_score"] > 0) == (rows["abn_reaction"] > 0)).to_numpy()
        output[name] = {
            "n": int(len(rows)), "accuracy": float(right.mean()), "best_constant_accuracy": float(max(up.mean(), 1 - up.mean())),
            "balanced_accuracy": float(model.balanced_accuracy_score(up, rows["targeted_score"] > 0)), "auc": float(model.roc_auc_score(up, rows["targeted_score"])),
            "big_move_accuracy": float(right[rows["abn_reaction"].abs() >= IMPACT_MOVE].mean()), "big_move_n": int((rows["abn_reaction"].abs() >= IMPACT_MOVE).sum()),
        }
        if intervals:
            output[name]["accuracy_ci"] = model.cluster_bootstrap(weeks(rows), lambda index, right=right: right[index].mean())
    return output


def develop(study: str) -> None:
    config = STUDIES[study]
    frame, vectors = pd.read_parquet(DATA_DIR / f"{study}_dev.parquet"), np.load(DATA_DIR / f"{study}_dev_vectors.npy")
    cuts, end = [pd.Timestamp(cut) for cut in config["cuts"]], pd.Timestamp(config["dev"][1]) + pd.Timedelta(days=1)
    sets = feature_sets(study)
    rows, choice = [], {}
    for task, horizons in {"direction": config["horizons"], "impact": ["1d"]}.items():
        best = None
        for horizon in horizons:
            y = target(frame, task, horizon)
            for candidate in model.CANDIDATES:
                p = model.walk_forward(frame, vectors, y, sets["full"], candidate, cuts, end, f"exit_{horizon}")
                done = np.isfinite(p)
                folds = [model.roc_auc_score(y[done & fold], p[done & fold]) for fold in _fold_masks(frame, cuts, end) if (done & fold).sum() > 50]
                rows.append({"task": task, "horizon": horizon, "candidate": candidate, "n": int(done.sum()), "mean_fold_auc": float(np.mean(folds)), "worst_fold_auc": float(np.min(folds)), "pooled_accuracy": float(((p[done] >= 0.5) == y[done]).mean()), "base_rate": float(y[done].mean())})
                print(rows[-1], flush=True)
                if best is None or rows[-1]["mean_fold_auc"] > best["mean_fold_auc"]:
                    best = rows[-1]
        y = target(frame, task, best["horizon"])
        p = model.walk_forward(frame, vectors, y, sets["full"], best["candidate"], cuts, end, f"exit_{best['horizon']}")
        ablation = {}
        for name, columns in sets.items():
            q = model.walk_forward(frame, text_for(name, vectors), y, columns, best["candidate"], cuts, end, f"exit_{best['horizon']}")
            done = np.isfinite(q)
            ablation[name] = float(model.roc_auc_score(y[done], q[done]))
        done = np.isfinite(p)
        choice[task] = {
            "horizon": best["horizon"], "candidate": best["candidate"], "platt": model.fit_platt(p, y),
            "development_base_rate": float(np.nanmean(y)), "development_auc": best["mean_fold_auc"], "development_ablation_auc": ablation,
        }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{study}_development_search.csv", index=False)
    (OUTPUT_DIR / f"{study}_selected.json").write_text(json.dumps(choice, indent=2))
    reaction = reaction_agreement(frame, intervals=False)
    (OUTPUT_DIR / f"{study}_development_reaction.json").write_text(json.dumps(reaction, indent=2))
    print(json.dumps({"selected": choice, "reaction": reaction}, indent=1))


def _fold_masks(frame: pd.DataFrame, cuts: list[pd.Timestamp], end: pd.Timestamp) -> list[np.ndarray]:
    session = frame["session"]
    return [((session >= cut) & (session < stop)).to_numpy() for cut, stop in zip(cuts, [*cuts[1:], end], strict=True)]


def lock(study: str) -> None:
    files = [Path(data.__file__), Path(model.__file__), Path(__file__)]
    protocol = {
        "study": study, "config": json.loads(json.dumps(STUDIES[study])), "selected": json.loads((OUTPUT_DIR / f"{study}_selected.json").read_text()),
        "impact_threshold": IMPACT_MOVE, "feature_sets": feature_sets(study),
        "primary_endpoints": {"direction": "AUC and accuracy minus development-majority accuracy", "impact": "AUC, and AUC gain over volatility_only", "reaction": "FinBERT sign vs same-day abnormal return; association, not a forecast"},
        "interval": "95% bootstrap over calendar weeks, 1000 draws", "evaluations_allowed": 1,
        "provenance": research_provenance(settings.model_name, files),
        "embedding_revision": research_provenance(EMBEDDING_MODEL)["model"],
        "data_sha256": {path.name: file_digest(path) for path in sorted(DATA_DIR.glob(f"{study}_*")) if path.suffix in {".parquet", ".npy"}},
    }
    print(study, "locked", model.TestLock(OUTPUT_DIR / study).write(protocol))


def evaluate(study: str) -> None:
    guard = model.TestLock(OUTPUT_DIR / study)
    protocol = guard.open_for_test()
    for name, digest in protocol["data_sha256"].items():
        if file_digest(DATA_DIR / name) != digest:
            raise RuntimeError(f"{name} changed after the protocol was locked.")
    for name, digest in protocol["provenance"]["code_sha256"].items():
        if file_digest(PROJECT_ROOT / name) != digest:
            raise RuntimeError(f"{name} changed after the protocol was locked.")
    dev, dev_vectors = pd.read_parquet(DATA_DIR / f"{study}_dev.parquet"), np.load(DATA_DIR / f"{study}_dev_vectors.npy")
    test = pd.read_parquet(DATA_DIR / f"{study}_test_features.parquet").merge(pd.read_parquet(DATA_DIR / f"{study}_test_labels.parquet"), on=STUDIES[study]["keys"], validate="one_to_one")
    test_vectors = np.load(DATA_DIR / f"{study}_test_vectors.npy")
    start = np.datetime64(STUDIES[study]["test"][0])
    results: dict[str, Any] = {"study": study, "protocol_sha256": json.loads(guard.protocol_path.read_text())["sha256"], "tasks": {}}
    predictions = test[STUDIES[study]["keys"] + ["n_articles", "score_mean"]].copy()
    for task, chosen in protocol["selected"].items():
        horizon = chosen["horizon"]
        y_dev, y_all = target(dev, task, horizon), target(test, task, horizon)
        train = np.isfinite(y_dev) & (dev[f"exit_{horizon}"].to_numpy() < start)
        rows = np.isfinite(y_all)
        y, cluster = y_all[rows].astype(int), weeks(test[rows])
        prior = float(y_dev[train].mean())
        output: dict[str, Any] = {"horizon": horizon, "candidate": chosen["candidate"], "weeks": int(len(set(cluster))), "stocks": int(test[rows]["ticker"].nunique()), "models": {}}
        stored: dict[str, np.ndarray] = {}
        for name, columns in protocol["feature_sets"].items():
            fitted = model.CANDIDATES[chosen["candidate"]]().fit(model.matrix(dev, columns)[train], text_for(name, dev_vectors)[train], y_dev[train])
            p = fitted.predict(model.matrix(test, columns)[rows], text_for(name, test_vectors)[rows])
            if name == "full":
                p = model.apply_platt(p, tuple(chosen["platt"]))
            stored[name] = p
            output["models"][name] = model.score(y, p, prior)
            output["models"][name]["auc_ci"] = model.cluster_bootstrap(cluster, lambda index, p=p: model.roc_auc_score(y[index], p[index]))
        full = stored["full"]
        majority = int(prior >= 0.5)
        right, base = (full >= 0.5) == y, y == majority
        output["accuracy_gain_over_majority"] = float(right.mean() - base.mean())
        output["accuracy_gain_ci"] = model.cluster_bootstrap(cluster, lambda index: right[index].mean() - base[index].mean())
        for other in ("volatility_only", "momentum_only", "news_only"):
            output[f"auc_gain_over_{other}"] = float(model.roc_auc_score(y, full) - model.roc_auc_score(y, stored[other]))
            output[f"auc_gain_over_{other}_ci"] = model.cluster_bootstrap(cluster, lambda index, other=other: model.roc_auc_score(y[index], full[index]) - model.roc_auc_score(y[index], stored[other][index]))
        if task == "direction":
            opinion = test["score_mean"].to_numpy()[rows]
            directional = np.abs(opinion) > 0.15
            output["finbert_only_rule"] = {"n_with_opinion": int(directional.sum()), "accuracy": float(((opinion > 0) == y)[directional].mean())}
        results["tasks"][task] = output
        predictions.loc[rows, f"{task}_probability"], predictions.loc[rows, f"{task}_outcome"] = full, y
    results["reaction_association"] = reaction_agreement(test, intervals=True)
    guard.finish(results)
    predictions.to_parquet(OUTPUT_DIR / study / "test_predictions.parquet", index=False)
    print(json.dumps(results, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["score", "build", "develop", "lock", "evaluate"])
    parser.add_argument("--study", choices=[*STUDIES, "all"], default="all")
    arguments = parser.parse_args()
    stages = {"score": score, "build": build, "develop": develop, "lock": lock, "evaluate": evaluate}
    for study in STUDIES if arguments.study == "all" else [arguments.study]:
        stages[arguments.stage](study)


if __name__ == "__main__":
    main()
