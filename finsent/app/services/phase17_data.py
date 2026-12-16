"""Phase 17 data: article cleaning, publication-time alignment, abnormal returns, features.

Two studies share this code:

* ``fnspid``  - full FNSPID coverage of the FinSent US universe. Its timestamps are
  date-only, so an article dated D is usable from the first session *after* D.
* ``alpaca`` - 2026 Alpaca news with exact publication times, matched to the first
  15-minute regular-session bar that starts at or after publication.

Every feature uses information available before the entry price is observed.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

NY = "America/New_York"
SECTOR_ETF = {
    "Technology": "XLK", "Financials": "XLF", "Finance": "XLF", "Health Care": "XLV", "Industrials": "XLI",
    "Consumer Discretionary": "XLY", "Consumer": "XLY", "Consumer Staples": "XLP", "Energy": "XLE",
    "Communication Services": "XLC", "Utilities": "XLU", "Real Estate": "XLRE", "Materials": "XLB",
}
EVENT_PATTERNS = {
    "earnings": r"earnings|\beps\b|quarter(?:ly)?\b|\bq[1-4]\b|results|revenue",
    "guidance": r"guidance|outlook|forecast|raises? (?:fy|full)|cuts? (?:fy|full)",
    "upgrade": r"upgrade|raises? (?:price )?target|initiat\w+ .*\b(?:buy|outperform|overweight)\b",
    "downgrade": r"downgrade|(?:cuts?|lowers?) (?:price )?target",
    "deal": r"acqui|merger|buyout|takeover|\bdeal\b|partnership|contract",
    "legal": r"lawsuit|\bsues?\b|probe|investigat|antitrust|settle|recall|\bfine[ds]?\b",
    "capital": r"dividend|buyback|repurchase|offering|\bsplit\b",
    "product": r"launch|unveil|approv|\bfda\b|trial",
    "price_recap": r"shares? (?:are|is|were)|stock (?:is|jumps?|falls?|rises?|drops?|sinks?|soars?)|trading (?:higher|lower)|movers|52-week|why .* (?:stock|shares)",
    "options": r"options?\b|\bputs?\b|\bcalls?\b",
}
_GENERIC_NAME = {"the", "inc", "corp", "company", "co", "group", "holdings", "international", "american", "general", "united", "first", "us", "global", "and", "&"}


@dataclass(frozen=True, slots=True)
class PricePanel:
    """Adjusted daily open/close/volume, one column per ticker, indexed by session date."""

    open: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    @property
    def sessions(self) -> pd.DatetimeIndex:
        return self.close.index


def daily_panel(bars: pd.DataFrame) -> PricePanel:
    work = bars.copy()
    work["session"] = pd.to_datetime(work["t"], utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    pivot = {name: work.pivot_table(index="session", columns="ticker", values=column, aggfunc="last").sort_index() for name, column in {"open": "o", "close": "c", "volume": "v"}.items()}
    sessions = pivot["close"]["SPY"].dropna().index
    return PricePanel(**{name: frame.reindex(sessions) for name, frame in pivot.items()})


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", str(title).lower()).strip()


def company_aliases(ticker: str, display_name: str) -> re.Pattern[str]:
    """Match the ticker symbol or the distinctive part of the company name."""
    words = [word for word in re.findall(r"[A-Za-z0-9&'.-]+", display_name) if word.lower().strip(".") not in _GENERIC_NAME]
    options = [re.escape(display_name)]
    if words and len(words[0]) > 2:
        options.append(re.escape(words[0]))
    pattern = r"(?i:\b(?:" + "|".join(options) + r")\b)"
    if len(ticker) >= 2:
        pattern += r"|\b" + re.escape(ticker) + r"\b"
    return re.compile(pattern)


def add_article_flags(articles: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Company targeting, event type and roundup flags. Uses only the article's own text."""
    out = articles.copy()
    patterns = {ticker: company_aliases(ticker, name) for ticker, name in names.items()}
    out["targeted"] = [bool(patterns[ticker].search(title)) if ticker in patterns else False for ticker, title in zip(out["ticker"], out["title"], strict=True)]
    lowered = out["title"].str.lower()
    for name, pattern in EVENT_PATTERNS.items():
        out[f"ev_{name}"] = lowered.str.contains(pattern, regex=True)
    out["n_tickers"] = out.groupby(["title_key", "day"])["ticker"].transform("nunique")
    return out


def add_novelty(articles: pd.DataFrame, embeddings: np.ndarray, *, window_days: int = 7) -> pd.DataFrame:
    """Novelty = 1 - highest cosine similarity to the same ticker's earlier articles in the window.

    ``embeddings`` is row-aligned and L2-normalised. ``available_at`` orders articles; ties never
    count as earlier, so an article cannot look at anything released with or after it.
    """
    out = articles.reset_index(drop=True).copy()
    novelty = np.ones(len(out))
    prior = np.zeros(len(out), dtype=int)
    stamps = out["available_at"].to_numpy("datetime64[ns]")
    window = np.timedelta64(window_days, "D")
    for _, positions in out.groupby("ticker", sort=False).indices.items():
        order = positions[np.argsort(stamps[positions], kind="stable")]
        times = stamps[order]
        starts = np.searchsorted(times, times - window, side="left")
        ends = np.searchsorted(times, times, side="left")
        vectors = embeddings[order]
        for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
            if end > start:
                novelty[order[index]] = 1.0 - float(np.max(vectors[start:end] @ vectors[index]))
                prior[order[index]] = end - start
    out["novelty"] = np.clip(novelty, 0.0, 1.0)
    out["prior_7d"] = prior
    return out


def date_only_entry_session(published: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """First session strictly after the publication date.

    FNSPID stamps are dates at midnight. The few intraday stamps carry a wrong UTC offset
    (off by up to eight hours), so a labelled time of 20:00 or later is pushed to the next day.
    """
    stamp = pd.to_datetime(published, utc=True).dt.tz_localize(None)
    day = stamp.dt.normalize() + pd.to_timedelta((stamp.dt.hour >= 20).astype(int), unit="D")
    position = np.searchsorted(sessions.to_numpy(), day.to_numpy(), side="right")
    values = np.where(position < len(sessions), sessions.to_numpy()[np.minimum(position, len(sessions) - 1)], np.datetime64("NaT"))
    return pd.Series(values, index=published.index)


def rolling_beta(stock: pd.DataFrame, benchmark: pd.DataFrame, window: int = 120, minimum: int = 60) -> pd.DataFrame:
    """Trailing beta per ticker, shifted one session so it never includes the entry session."""
    mean_xy = (stock * benchmark).rolling(window, min_periods=minimum).mean()
    mean_x = benchmark.where(stock.notna()).rolling(window, min_periods=minimum).mean()
    mean_y = stock.rolling(window, min_periods=minimum).mean()
    mean_xx = (benchmark.where(stock.notna()) ** 2).rolling(window, min_periods=minimum).mean()
    return ((mean_xy - mean_x * mean_y) / (mean_xx - mean_x**2)).clip(0.0, 3.0).shift(1)


@dataclass(frozen=True, slots=True)
class MarketFeatures:
    """Daily features indexed by session S, computed only from data up to the close of S-1."""

    frames: dict[str, pd.DataFrame]
    beta: pd.DataFrame
    benchmark: dict[str, str]


def market_features(panel: PricePanel, sectors: dict[str, str]) -> MarketFeatures:
    tickers = [ticker for ticker in sectors if ticker in panel.close.columns]
    benchmark = {ticker: SECTOR_ETF.get(sectors[ticker], "SPY") for ticker in tickers}
    returns = panel.close.pct_change(fill_method=None)
    stock = returns[tickers]
    bench = pd.DataFrame({ticker: returns[benchmark[ticker]].fillna(returns["SPY"]) for ticker in tickers})
    beta = rolling_beta(stock, bench)
    abnormal = stock - beta * bench
    volume = panel.volume[tickers]
    frames = {
        "mom_1d": abnormal, "mom_5d": abnormal.rolling(5).sum(), "mom_20d": abnormal.rolling(20).sum(),
        "vol_20d": abnormal.rolling(20).std(), "vol_60d": abnormal.rolling(60, min_periods=40).std(),
        "abs_1d": abnormal.abs(), "volume_ratio": np.log(volume / volume.rolling(20).median()),
    }
    spy = returns["SPY"]
    for name, series in {"mkt_1d": spy, "mkt_5d": spy.rolling(5).sum(), "mkt_vol": spy.rolling(20).std()}.items():
        frames[name] = pd.DataFrame({ticker: series for ticker in tickers})
    return MarketFeatures({name: frame.shift(1) for name, frame in frames.items()}, beta, benchmark)


def attach_market(observations: pd.DataFrame, market: MarketFeatures) -> pd.DataFrame:
    out = observations.copy()
    sessions = market.beta.index
    rows = sessions.get_indexer(out["session"])
    columns = market.beta.columns.get_indexer(out["ticker"])
    valid = (rows >= 0) & (columns >= 0)
    for name, frame in {**market.frames, "beta": market.beta}.items():
        values = np.full(len(out), np.nan)
        values[valid] = frame.to_numpy()[rows[valid], columns[valid]]
        out[name] = values
    return out


def daily_abnormal_returns(observations: pd.DataFrame, panel: PricePanel, market: MarketFeatures, horizons: tuple[int, ...] = (1, 3, 5)) -> pd.DataFrame:
    """Open of the entry session to the close ``h`` sessions later, minus beta times the sector ETF."""
    out = observations.copy()
    sessions = panel.sessions
    rows = sessions.get_indexer(out["session"])
    opens, closes = panel.open, panel.close
    stock = closes.columns.get_indexer(out["ticker"])
    bench = closes.columns.get_indexer(out["ticker"].map(market.benchmark).fillna("SPY"))
    open_values, close_values = opens[closes.columns].to_numpy(), closes.to_numpy()
    for horizon in horizons:
        exits = rows + horizon - 1
        valid = (rows >= 0) & (stock >= 0) & (exits < len(sessions))
        result = np.full(len(out), np.nan)
        entry, leave = rows[valid], exits[valid]
        own = close_values[leave, stock[valid]] / open_values[entry, stock[valid]] - 1.0
        reference = close_values[leave, bench[valid]] / open_values[entry, bench[valid]] - 1.0
        result[valid] = own - out["beta"].to_numpy()[valid] * reference
        out[f"abn_{horizon}d"] = result
        exit_session = np.full(len(out), np.datetime64("NaT"), dtype="datetime64[ns]")
        exit_session[valid] = sessions.to_numpy()[leave]
        out[f"exit_{horizon}d"] = exit_session
    return out


def news_day_reaction(observations: pd.DataFrame, panel: PricePanel, market: MarketFeatures, day: pd.Series) -> pd.Series:
    """Abnormal close-to-close return of the session the news came out in.

    This overlaps the news itself, so it measures whether sentiment agrees with the market's
    reaction. It is not a forecast and must never be reported as one.
    """
    returns = panel.close.pct_change(fill_method=None)
    rows = panel.sessions.get_indexer(day)
    own = returns.columns.get_indexer(observations["ticker"])
    bench = returns.columns.get_indexer(observations["ticker"].map(market.benchmark).fillna("SPY"))
    values = returns.to_numpy()
    valid = (rows >= 0) & (own >= 0)
    out = np.full(len(observations), np.nan)
    out[valid] = values[rows[valid], own[valid]] - observations["beta"].to_numpy()[valid] * values[rows[valid], bench[valid]]
    return pd.Series(out, index=observations.index)


def aggregate_news(articles: pd.DataFrame, keys: list[str], embeddings: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Collapse all articles that share one entry into a single observation.

    This removes the double counting of Phase 16, where one event covered by several
    outlets was scored as several independent test cases.
    """
    work = articles.reset_index(drop=True).copy()
    group = work.groupby(keys, sort=True)
    ids = group.ngroup().to_numpy()
    work["fresh_score"] = work["score"] * work["novelty"]
    work["targeted_score"] = work["score"].where(work["targeted"])
    out = group.agg(
        n_articles=("score", "size"), score_mean=("score", "mean"), score_min=("score", "min"), score_max=("score", "max"),
        score_sum=("score", "sum"), fresh_score=("fresh_score", "mean"), targeted_score=("targeted_score", "mean"),
        first_day=("day", "min"), last_day=("day", "max"), n_targeted=("targeted", "sum"), novelty_max=("novelty", "max"), novelty_mean=("novelty", "mean"),
        prior_7d=("prior_7d", "max"), roundup_share=("n_tickers", lambda value: float((value > 3).mean())),
        **{name: (name, "max") for name in work.columns if name.startswith("ev_")},
    )
    out["targeted_score"] = out["targeted_score"].fillna(0.0)
    out["burst"] = np.log1p(out["n_articles"]) - np.log1p(out["prior_7d"] / 5.0)
    count = np.bincount(ids)
    vectors = np.zeros((len(out), embeddings.shape[1]), dtype=np.float32)
    np.add.at(vectors, ids, embeddings)
    return out.reset_index(), vectors / count[:, None]


def intraday_outcomes(observations: pd.DataFrame, bars: pd.DataFrame, panel: PricePanel, market: MarketFeatures) -> pd.DataFrame:
    """Returns from the first regular 15-minute bar at or after publication.

    Exits: one hour later, that session's close, and the close one and three sessions on.
    ``since_close`` is the move from the previous close to the last price *before* entry.
    """
    out = observations.reset_index(drop=True).copy()
    for name in ("entry_price", "since_close", "abn_1h", "abn_close", "abn_1d", "abn_3d"):
        out[name] = np.nan
    stamps = out["entry_at"].to_numpy("datetime64[ns]")
    series = {ticker: frame.set_index("start").sort_index() for ticker, frame in bars.groupby("ticker")}
    sessions = panel.sessions
    for ticker, positions in out.groupby("ticker").indices.items():
        benchmark = market.benchmark.get(ticker, "SPY")
        if ticker not in series or benchmark not in series:
            continue
        own, ref = series[ticker], series[benchmark]
        own, ref = own.loc[own.index.intersection(ref.index)], ref.loc[ref.index.intersection(own.index)]
        starts = own.index.to_numpy("datetime64[ns]")
        session = own["session"].to_numpy("datetime64[ns]")
        for position in positions:
            entry = int(np.searchsorted(starts, stamps[position]))
            if entry >= len(starts) or starts[entry] != stamps[position]:
                continue
            row = sessions.get_indexer([pd.Timestamp(session[entry])])[0]
            beta = out.at[position, "beta"]
            if row < 1 or not np.isfinite(beta):
                continue
            own_entry, ref_entry = own["o"].iat[entry], ref["o"].iat[entry]
            out.at[position, "entry_price"] = own_entry

            def abnormal(own_exit: float, ref_exit: float) -> float:
                return (own_exit / own_entry - 1.0) - beta * (ref_exit / ref_entry - 1.0)

            last = entry + 3
            if last < len(starts) and session[last] == session[entry]:
                out.at[position, "abn_1h"] = abnormal(own["c"].iat[last], ref["c"].iat[last])
            day_end = int(np.searchsorted(session, session[entry], side="right")) - 1
            out.at[position, "abn_close"] = abnormal(own["c"].iat[day_end], ref["c"].iat[day_end])
            for ahead in (1, 3):
                if row + ahead < len(sessions):
                    target = np.datetime64(sessions[row + ahead])
                    stop = int(np.searchsorted(session, target, side="right")) - 1
                    if stop >= 0 and session[stop] == target:
                        out.at[position, f"abn_{ahead}d"] = abnormal(own["c"].iat[stop], ref["c"].iat[stop])
            if entry > 0:
                start = int(np.searchsorted(session, session[entry], side="left"))
                if entry > start:
                    out.at[position, "since_close"] = (own["c"].iat[entry - 1] / own["c"].iat[start - 1] - 1.0) - beta * (ref["c"].iat[entry - 1] / ref["c"].iat[start - 1] - 1.0) if start > 0 else np.nan
                else:
                    out.at[position, "since_close"] = 0.0
    return out


def regular_session_bars(bars: pd.DataFrame) -> pd.DataFrame:
    work = bars.copy()
    local = pd.to_datetime(work["t"], utc=True).dt.tz_convert(NY)
    minute = local.dt.hour * 60 + local.dt.minute
    work["start"] = local.dt.tz_convert("UTC").dt.tz_localize(None)
    work["session"] = local.dt.tz_localize(None).dt.normalize()
    return work[(minute >= 570) & (minute < 960)].reset_index(drop=True)


def exact_entry_time(published: pd.Series, bar_starts: pd.DatetimeIndex) -> pd.Series:
    """Start of the first regular-session bar that begins at or after publication."""
    stamp = pd.to_datetime(published, utc=True).dt.tz_localize(None)
    position = np.searchsorted(bar_starts.to_numpy("datetime64[ns]"), stamp.to_numpy("datetime64[ns]"), side="left")
    values = np.where(position < len(bar_starts), bar_starts.to_numpy("datetime64[ns]")[np.minimum(position, len(bar_starts) - 1)], np.datetime64("NaT"))
    return pd.Series(values, index=published.index)
