from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finsent.app.services import phase17_data as data
from finsent.app.services import phase17_model as model

SESSIONS = pd.bdate_range("2023-01-02", periods=200)


def _panel() -> data.PricePanel:
    rng = np.random.default_rng(3)
    spy = rng.normal(0, 0.01, len(SESSIONS))
    returns = pd.DataFrame({"SPY": spy, "XLK": spy, "AAPL": 1.5 * spy + rng.normal(0, 0.005, len(SESSIONS))}, index=SESSIONS)
    close = 100 * (1 + returns).cumprod()
    return data.PricePanel(open=close.shift(1).fillna(100.0), close=close, volume=pd.DataFrame(1e6, index=SESSIONS, columns=close.columns))


def test_date_only_articles_wait_for_the_next_session() -> None:
    published = pd.Series(["2023-01-05 00:00:00 UTC", "2023-01-06 00:00:00 UTC", "2023-01-05 21:30:00 UTC", "2023-01-07 00:00:00 UTC"])
    entry = data.date_only_entry_session(published, SESSIONS)
    assert entry.dt.strftime("%Y-%m-%d").tolist() == ["2023-01-06", "2023-01-09", "2023-01-09", "2023-01-09"]


def test_exact_articles_enter_at_first_bar_starting_after_publication() -> None:
    starts = pd.DatetimeIndex(["2026-06-01 13:30", "2026-06-01 13:45", "2026-06-02 13:30"])
    published = pd.Series(["2026-06-01T11:00:00Z", "2026-06-01T13:30:00Z", "2026-06-01T13:30:01Z", "2026-06-01T20:05:00Z"])
    assert data.exact_entry_time(published, starts).dt.strftime("%d %H:%M").tolist() == ["01 13:30", "01 13:30", "01 13:45", "02 13:30"]


def test_market_features_do_not_change_when_the_future_changes() -> None:
    panel = _panel()
    cut = 150
    altered = data.PricePanel(panel.open.copy(), panel.close.copy(), panel.volume.copy())
    altered.close.iloc[cut:] *= 3.0
    altered.volume.iloc[cut:] *= 9.0
    first, second = (data.market_features(value, {"AAPL": "Technology"}) for value in (panel, altered))
    for name in first.frames:
        pd.testing.assert_frame_equal(first.frames[name].iloc[: cut + 1], second.frames[name].iloc[: cut + 1])
    pd.testing.assert_frame_equal(first.beta.iloc[: cut + 1], second.beta.iloc[: cut + 1])


def test_abnormal_return_removes_the_sector_move() -> None:
    panel = _panel()
    market = data.market_features(panel, {"AAPL": "Technology"})
    observations = data.attach_market(pd.DataFrame({"ticker": ["AAPL"], "session": [SESSIONS[140]]}), market)
    result = data.daily_abnormal_returns(observations, panel, market, (1, 3))
    session, last = SESSIONS[140], SESSIONS[142]
    expected = panel.close.at[last, "AAPL"] / panel.open.at[session, "AAPL"] - 1 - observations["beta"][0] * (panel.close.at[last, "XLK"] / panel.open.at[session, "XLK"] - 1)
    assert result["abn_3d"][0] == pytest.approx(expected)
    assert result["exit_3d"][0] == last
    assert observations["beta"][0] == pytest.approx(1.5, abs=0.15)


def test_duplicate_coverage_is_one_observation_and_not_novel() -> None:
    articles = pd.DataFrame({
        "ticker": ["AAPL"] * 3, "title": ["Apple beats estimates", "Apple beats estimates again", "Oil rises"], "title_key": ["a", "b", "c"],
        "day": pd.to_datetime(["2023-01-05", "2023-01-06", "2023-01-06"]), "available_at": pd.to_datetime(["2023-01-06", "2023-01-09", "2023-01-09"]),
        "session": pd.to_datetime(["2023-01-06", "2023-01-09", "2023-01-09"]), "score": [0.9, 0.9, -0.1],
    })
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    flagged = data.add_novelty(data.add_article_flags(articles, {"AAPL": "Apple"}), vectors)
    assert flagged["novelty"].tolist() == pytest.approx([1.0, 0.0, 1.0])
    assert flagged["targeted"].tolist() == [True, True, False]
    frame, _ = data.aggregate_news(flagged, ["ticker", "session"], vectors)
    assert len(frame) == 2
    assert frame["fresh_score"].tolist() == pytest.approx([0.9, -0.05])


def test_walk_forward_never_trains_on_unknown_outcomes(monkeypatch) -> None:
    sessions = pd.DatetimeIndex(np.repeat(SESSIONS, 10))
    frame = pd.DataFrame({"session": sessions, "exit_3d": sessions + pd.Timedelta(days=4), "f": np.arange(len(sessions), dtype=float)})
    seen: list[float] = []

    class Spy:
        def fit(self, x, vectors, y):
            seen.append(x.max())
            return self

        def predict(self, x, vectors):
            return np.full(len(x), 0.5)

    monkeypatch.setitem(model.CANDIDATES, "spy", Spy)
    cut = SESSIONS[120]
    out = model.walk_forward(frame, np.zeros((len(frame), 1)), np.tile([0.0, 1.0], len(frame) // 2), ["f"], "spy", [cut], SESSIONS[-1], "exit_3d")
    assert frame.loc[int(seen[0]), "exit_3d"] < cut
    assert np.isnan(out[frame["session"] < cut]).all()


def test_platt_scaling_repairs_overconfidence() -> None:
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.35, 0.65, 20_000)
    y = (rng.uniform(size=truth.size) < truth).astype(float)
    overconfident = model.apply_platt(truth, (6.0, 0.0))
    fixed = model.apply_platt(overconfident, model.fit_platt(overconfident, y))
    assert model.expected_calibration_error(y, overconfident) > 0.15
    assert model.expected_calibration_error(y, fixed) < 0.02


def test_locked_test_runs_once_and_detects_edits(tmp_path) -> None:
    guard = model.TestLock(tmp_path)
    guard.write({"horizon": "1d"})
    with pytest.raises(model.TestAlreadyEvaluatedError):
        guard.write({"horizon": "3d"})
    assert guard.open_for_test() == {"horizon": "1d"}
    guard.protocol_path.write_text(guard.protocol_path.read_text().replace('"1d"', '"3d"'))
    with pytest.raises(model.TestAlreadyEvaluatedError):
        guard.open_for_test()
    guard.finish({"auc": 0.5})
    with pytest.raises(model.TestAlreadyEvaluatedError):
        guard.open_for_test()


def test_news_of_a_reused_ticker_is_not_given_to_the_new_company(tmp_path) -> None:
    from finsent.scripts.acquire_phase17_data import parse_blocks, wanted_symbols

    def record(symbol: str) -> str:
        return f"2015-01-05 00:00:00 UTC,Headline,{symbol},http://x,Pub,,text,,,,\n"

    block = tmp_path / "block"
    block.write_text("cut off\n" + record("COR") + record("ABC") + record("FB") + record("ZZZ"))
    rows = parse_blocks([block], wanted_symbols(["COR", "META"]), indexed=False)
    # The final record of a run may be cut off, so it is never kept.
    assert [row[2] for row in rows] == ["COR", "META"]
