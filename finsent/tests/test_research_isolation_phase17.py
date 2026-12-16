from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from finsent.app.database.base import Base
from finsent.app.database.entities import NewsArticle
from finsent.app.database.repository import DatasetCollisionError, PriceRepository
from finsent.app.services.research_dataset import ResearchCohortBuilder, ResearchCohortConfig
from finsent.app.services.research_provenance import git_state, research_provenance
from finsent.app.services.signal_engine_v2 import V2_0_CONFIG, V2_2_CONFIG, SignalEngineV2, SignalInputV2
from finsent.app.services.symbol_registry import registry


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as value:
        yield value


def _bars(start: str, periods: int, hour: int, minute: int = 0) -> pd.DataFrame:
    index = pd.bdate_range(start, periods=periods) + pd.Timedelta(hours=hour, minutes=minute)
    close = [100.0 + i for i in range(periods)]
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1_000.0}, index=index)


def _article(dataset_id: str, day: datetime) -> NewsArticle:
    return NewsArticle(
        ticker="AAPL", exchange="US", source="fixture", provider="fixture", title=f"Apple {dataset_id} {day:%d}",
        url=f"https://example.test/{dataset_id}/{day:%d}", dedupe_hash=f"{dataset_id}-{day:%d}", published_at=day, dataset_id=dataset_id,
    )


def test_overlapping_datasets_no_longer_exclude_a_symbol(session) -> None:
    """Regression: AAPL left the Phase 16 holdout because bars from three experiments were mixed."""
    prices = PriceRepository(session)
    prices.upsert_price_bars("AAPL", _bars("2023-01-02", 260, 21), dataset_id="phase11")
    prices.upsert_price_bars("AAPL", _bars("2022-12-01", 90, 14, 30), dataset_id="holdout")
    prices.upsert_price_bars("AAPL", _bars("2023-04-17", 180, 13, 30), dataset_id="phase14")
    session.add_all([_article("holdout", datetime(2023, 1, 10) + timedelta(days=i)) for i in range(3)])
    session.add(_article("phase11", datetime(2023, 1, 10)))
    session.commit()

    isolated = ResearchCohortBuilder(session).build(ResearchCohortConfig(symbols=["AAPL"], horizons=["1d"], dataset_id="holdout"))
    mixed = ResearchCohortBuilder(session).build(ResearchCohortConfig(symbols=["AAPL"], horizons=["1d"]))

    assert len(isolated.samples) == 3
    assert all(sample.coverage["1D"].valid for sample in isolated.samples)
    assert isolated.fully_excluded_symbols == []
    assert mixed.fully_excluded_symbols == ["AAPL"]
    assert mixed.exclusions_by_symbol["AAPL"]["INVALID_EVENT_STUDY:1D:UNSUPPORTED_GRANULARITY"] == 4


def test_import_cannot_relabel_another_datasets_bars(session) -> None:
    prices = PriceRepository(session)
    prices.upsert_price_bars("AAPL", _bars("2023-01-02", 5, 21), dataset_id="first")
    with pytest.raises(DatasetCollisionError):
        prices.upsert_price_bars("AAPL", _bars("2023-01-02", 5, 21), dataset_id="second")
    assert len(prices.list_price_df("AAPL", dataset_id="first")) == 5


def test_v2_2_skips_missing_reliability_inputs() -> None:
    frame = pd.DataFrame({"Close": [100.0, 102.0, 104.0, 106.0], "Volume": [1.0, 1.0, 1.0, 1.0]}, index=pd.bdate_range("2023-01-02", periods=4))
    signal_input = SignalInputV2(instrument=registry.get("US", "AAPL"), evaluation_timestamp=datetime(2023, 1, 9), price_bars=frame)
    old = SignalEngineV2(V2_0_CONFIG).evaluate(signal_input)
    new = SignalEngineV2(V2_2_CONFIG).evaluate(signal_input)
    assert old.final_score == pytest.approx(new.final_score * (0.50 + 0.60 + 0.65) / 3)
    assert (old.engine_version, new.engine_version) == ("2.0", "2.2")


def test_provenance_records_commit_and_model() -> None:
    record = research_provenance("ProsusAI/finbert")
    assert record["model"]["name"] == "ProsusAI/finbert"
    assert git_state()["commit"] is None or len(git_state()["commit"]) == 40
