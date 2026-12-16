"""Download the Phase 17 inputs: FNSPID news (pinned revision) and Alpaca news and prices.

FNSPID's 23 GB file is sorted by ticker, so only the blocks holding FinSent's US stocks are read.
Alpaca needs ALPACA_API_KEY and ALPACA_API_SECRET in .env.

    python -m finsent.scripts.acquire_phase17_data fnspid
    python -m finsent.scripts.acquire_phase17_data alpaca
"""

from __future__ import annotations

import argparse
import bisect
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import pandas as pd
import requests

from finsent.app.config.settings import settings
from finsent.app.services.phase17_data import SECTOR_ETF
from finsent.app.services.research_provenance import PROJECT_ROOT
from finsent.app.services.symbol_registry import US_SYMBOLS

DATA_DIR = PROJECT_ROOT / "data" / "research_sources" / "phase17"
REVISION = "bf9189c41527198897d1af3e17b1a0095279fc45"
BASE = f"https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/{REVISION}/Stock_news"
BLOCK = 25_000_000
NASDAQ_BYTES, EXTERNAL_TAGGED_BYTES = 23_232_979_597, 1_500_000_000
OLD_SYMBOLS = {"FB": "META", "GOOG": "GOOGL", "PCLN": "BKNG", "UTX": "RTX", "ANTM": "ELV", "ABC": "COR"}
# Before August 2023 COR belonged to another company; Cencora's news is filed under ABC.
REUSED_SYMBOLS = {"COR"}
STAMP = rb"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC,"
TICKERS = sorted({symbol.ticker for symbol in US_SYMBOLS})


def _range(url: str, start: int, stop: int) -> bytes:
    for attempt in range(8):
        try:
            response = requests.get(url, headers={"Range": f"bytes={start}-{stop}"}, timeout=600)
            if response.status_code == 206 and len(response.content) == stop - start + 1:
                return response.content
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not download bytes {start}-{stop} of {url}")


def needed_blocks(wanted: list[str]) -> list[int]:
    """Probe one record per block, then keep every block that can contain a wanted ticker."""
    record = re.compile(r"\n[\d.]+," + STAMP.decode() + r'(?:"(?:[^"]|"")*"|[^,\n]*),([A-Z.\-]{1,8}),http')
    url = f"{BASE}/nasdaq_exteral_data.csv"

    def probe(index: int) -> str | None:
        start = index * BLOCK
        match = record.search(_range(url, start, min(start + 90_000, NASDAQ_BYTES - 1)).decode("utf-8", "ignore"))
        return match.group(1) if match else None

    with ThreadPoolExecutor(12) as pool:
        found = list(pool.map(probe, range(-(-NASDAQ_BYTES // BLOCK))))
    known = [(index, symbol) for index, symbol in enumerate(found) if symbol]
    indexes, symbols = [item[0] for item in known], [item[1] for item in known]
    keep: set[int] = set()
    for ticker in wanted:
        low, high = max(bisect.bisect_left(symbols, ticker) - 1, 0), bisect.bisect_right(symbols, ticker)
        keep.update(range(indexes[low], (indexes[high] if high < len(indexes) else indexes[-1] + 1) + 1))
    return sorted(keep)


def parse_blocks(paths: list[Path], wanted: set[str], *, indexed: bool) -> list[tuple[str, ...]]:
    """Read consecutive blocks as one CSV stream. Partial first and last records are skipped."""
    boundary = re.compile(rb"\n[\d.]+," + STAMP if indexed else rb"\n" + STAMP)
    rows, carry, started = [], b"", False
    for path in paths:
        buffer = carry + path.read_bytes()
        marks = [match.start() + 1 for match in boundary.finditer(buffer)]
        if not marks:
            carry = buffer
            continue
        edges = marks if not started else [0, *[mark for mark in marks if mark > 0]]
        started = True
        for start, stop in zip(edges, edges[1:]):
            try:
                record = next(csv.reader(io.StringIO(buffer[start:stop].decode("utf-8", "ignore"))))
            except (csv.Error, StopIteration):
                continue
            record = record[1:] if indexed else record
            if len(record) >= 11 and record[2].strip() in wanted:
                symbol = record[2].strip()
                rows.append((record[0], record[1], OLD_SYMBOLS.get(symbol, symbol), record[3], record[4], (record[10] or record[6])[:600]))
        carry = buffer[edges[-1] :]
    return rows


def wanted_symbols(tickers: list[str]) -> set[str]:
    return (set(tickers) - REUSED_SYMBOLS) | {old for old, new in OLD_SYMBOLS.items() if new in tickers}


def acquire_fnspid(tickers: list[str], output: Path) -> int:
    csv.field_size_limit(10**9)
    wanted = wanted_symbols(tickers)
    with tempfile.TemporaryDirectory() as folder:
        jobs = [("nasdaq_exteral_data.csv", index, NASDAQ_BYTES) for index in needed_blocks(sorted(wanted))]
        jobs += [("All_external.csv", index, EXTERNAL_TAGGED_BYTES) for index in range(EXTERNAL_TAGGED_BYTES // BLOCK)]

        def fetch(job: tuple[str, int, int]) -> tuple[str, int, Path]:
            name, index, size = job
            path = Path(folder) / f"{name}.{index}"
            path.write_bytes(_range(f"{BASE}/{name}", index * BLOCK, min((index + 1) * BLOCK, size) - 1))
            return name, index, path

        with ThreadPoolExecutor(12) as pool:
            blocks = list(pool.map(fetch, jobs))
        rows: list[tuple[str, ...]] = []
        run: list[tuple[str, int, Path]] = []
        for block in [*blocks, ("", -1, Path())]:
            if run and (block[0] != run[-1][0] or block[1] != run[-1][1] + 1):
                rows += parse_blocks([item[2] for item in run], wanted, indexed=run[0][0].startswith("nasdaq"))
                run = []
            run.append(block)
    frame = pd.DataFrame(rows, columns=["published", "title", "ticker", "url", "publisher", "summary"])
    frame.to_parquet(output, index=False)
    return len(frame)


def _alpaca(path: str, parameters: dict[str, Any]) -> dict[str, Any]:
    headers = {"APCA-API-KEY-ID": settings.alpaca_api_key, "APCA-API-SECRET-KEY": settings.alpaca_api_secret}
    for attempt in range(8):
        try:
            response = requests.get(f"https://data.alpaca.markets/{path}", headers=headers, params=parameters, timeout=60)
            if response.status_code == 200:
                time.sleep(0.32)
                return response.json()
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Alpaca request failed for {path}")


def _pages(path: str, parameters: dict[str, Any]) -> Any:
    token = None
    while True:
        payload = _alpaca(path, {**parameters, **({"page_token": token} if token else {})})
        yield payload
        token = payload.get("next_page_token")
        if not token:
            return


def acquire_alpaca(end: str) -> None:
    news = [item for page in _pages("v1beta1/news", {"start": "2026-04-29", "end": end, "symbols": ",".join(TICKERS), "limit": 50, "sort": "asc"}) for item in page["news"]]
    pd.DataFrame([{**{key: item[key] for key in ("id", "created_at", "updated_at", "source", "headline", "summary", "url")}, "symbols": ",".join(item["symbols"])} for item in news]).to_parquet(DATA_DIR / "alpaca_news.parquet", index=False)
    symbols = [*TICKERS, "SPY", *sorted(set(SECTOR_ETF.values()))]
    for timeframe, start, name in (("15Min", "2026-04-20", "bars_15m.parquet"), ("1Day", "2016-01-01", "bars_1d.parquet")):
        rows = []
        for index in range(0, len(symbols), 10):
            query = {"symbols": ",".join(symbols[index : index + 10]), "timeframe": timeframe, "start": start, "end": end, "limit": 10_000, "adjustment": "all", "feed": "sip"}
            for page in _pages("v2/stocks/bars", query):
                rows += [(ticker, *(bar[key] for key in "tohlcv")) for ticker, bars in (page.get("bars") or {}).items() for bar in bars]
        pd.DataFrame(rows, columns=["ticker", *"tohlcv"]).to_parquet(DATA_DIR / name, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=["fnspid", "alpaca"])
    parser.add_argument("--end", default="2026-12-15T21:30:00Z")
    arguments = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if arguments.source == "fnspid":
        print(f"{acquire_fnspid(TICKERS, DATA_DIR / 'fnspid_raw.parquet'):,} articles")
    else:
        acquire_alpaca(arguments.end)


if __name__ == "__main__":
    main()
