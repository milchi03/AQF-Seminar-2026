"""Build processed/ and reference/ datasets from raw/ (pulling from WRDS only if needed).

python -m src.data.build --all             # everything: market, constituents, stocks, actions
python -m src.data.build market            # market_daily, market_daily_wide, nyse_calendar, QC reports
python -m src.data.build constituents      # sp500_constituents (reference)
python -m src.data.build stocks            # stock_daily (per year), sp500_rebuilt check against CRSP
python -m src.data.build actions           # distributions for the stock-download universe
python -m src.data.build --all --refresh   # re-query WRDS for all raw inputs
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.data.actions import fetch_distributions
from src.data.constituents import (
    build_segments,
    fetch_comp_names,
    fetch_links,
    fetch_membership,
    fetch_names,
    member_counts,
)
from src.data.io import data_root, dataset_parts, dataset_path, read_dataset, write_dataset, write_parts
from src.data.market import (
    DEFAULT_START,
    MARKET_UNITS,
    WrdsSession,
    build_market_long,
    fetch_crsp_trading_calendar,
    load_crosschecks,
    make_wide,
    nyse_calendar,
    resolve_wrds_username,
)
from src.data.market_qc import run_quality_checks
from src.data.stocks import DSF_UNITS, add_membership, fetch_dsf, sp500_returns

MARKET_INPUTS = [
    "raw/wrds_comp/idx_daily",
    "raw/wrds_crsp/dsp500_v2",
    "raw/wrds_crsp/tfz_dly_rf2",
    "raw/wrds_crsp/metaexchangecalendar",
    "raw/wrds_cboe/cboe",
    "raw/wrds_ds/ds2indexdata",
    "raw/wrds_ds/wrds_cmdy_data",
    "raw/wrds_frb/rates_daily",
]


def build_market(session: WrdsSession, start: str = DEFAULT_START) -> None:
    """market_daily (long), market_daily_wide (NYSE calendar, unfilled), nyse_calendar, QC reports."""
    long = build_market_long(session, start)
    checks = load_crosschecks(session, start)
    calendar = nyse_calendar(fetch_crsp_trading_calendar(session)["date"], long)
    wide = make_wide(long, calendar)

    write_dataset(
        calendar.to_frame(index=False, name="date"),
        "nyse_calendar",
        "reference",
        {
            "inputs": ["raw/wrds_crsp/metaexchangecalendar", "processed/market_daily (SP500.price dates)"],
            "units": {},
            "notes": "CRSP trading days; after CRSP's last date, S&P 500 observation dates from Compustat.",
        },
    )
    write_dataset(
        long,
        "market_daily",
        "processed",
        {
            "inputs": MARKET_INPUTS,
            "units": MARKET_UNITS,
            "notes": f"Long format, one row per date/series/field, from {start}. "
            "Each series keeps its own calendar.",
        },
    )
    write_dataset(
        wide,
        "market_daily_wide",
        "processed",
        {
            "inputs": ["processed/market_daily", "reference/nyse_calendar"],
            "units": {k.replace(".", "__"): v for k, v in MARKET_UNITS.items()},
            "notes": "Columns SERIES__field on the NYSE calendar. Not forward-filled; "
            "use src.data.market.make_wide(..., ffill=True) in analysis code if needed.",
        },
    )
    run_quality_checks(long, checks, calendar, dataset_path("market_daily_qc", "processed"))


def constituents_table(session: WrdsSession) -> pd.DataFrame:
    """The sp500_constituents table, built from the (cached) raw pulls."""
    return build_segments(
        fetch_membership(session), fetch_names(session), fetch_links(session), fetch_comp_names(session)
    )


def build_constituents(session: WrdsSession, start: str = DEFAULT_START) -> None:
    """sp500_constituents (full history); prints a member-count summary since `start`."""
    table = constituents_table(session)
    write_dataset(
        table,
        "sp500_constituents",
        "reference",
        {
            "inputs": [
                "raw/wrds_crsp/dsp500list_v2",
                "raw/wrds_crsp/stocknames_v2",
                "raw/wrds_crsp/ccmxpf_lnkhist",
                "raw/wrds_comp/names",
            ],
            "units": {
                "mbr_start": "date, first day of the membership spell",
                "mbr_end": "date, last day of the membership spell (CRSP's last date if still a member)",
                "seg_start": "date, first day of the segment",
                "seg_end": "date, last day of the segment",
            },
            "notes": "One row per segment: a maximal date range inside a membership spell with the same CRSP name "
            "record and Compustat link (LU/LC, primary). Members on day t: seg_start <= t <= seg_end "
            "(src.data.constituents.members_on). conm/cik/gind/gsubind/sic/naics are Compustat's current values.",
        },
    )
    # diagnostic only bc share classes and one day offsets mess up the count
    counts = member_counts(table, pd.date_range(start, table["mbr_end"].max(), freq="BME"))
    print(
        f"sp500_constituents: {len(table)} segments, {table['permno'].nunique()} permnos. "
        f"Month-ends since {start}: securities {counts['n_securities'].min()}-{counts['n_securities'].max()}, "
        f"companies {counts['n_companies'].value_counts().sort_index().to_dict()}"
    )


def build_stocks(session: WrdsSession, start: str = DEFAULT_START) -> None:
    """stock_daily (one part per year) and sp500_rebuilt: member returns re-aggregated and compared with CRSP."""
    constituents = constituents_table(session)
    fetch_dsf(session, start, list(range(int(start[:4]), constituents["mbr_end"].max().year + 1)))

    rebuilt = []

    def parts():
        for year in dataset_parts("dsf_v2", "raw", "wrds_crsp"):
            panel = add_membership(read_dataset("dsf_v2", "raw", "wrds_crsp", parts=[year]), constituents)
            rebuilt.append(sp500_returns(panel))
            yield year, panel

    write_parts(
        parts(),
        "stock_daily",
        "processed",
        {
            "inputs": ["raw/wrds_crsp/dsf_v2", "reference/sp500_constituents (built from its raw pulls)"],
            "units": {**DSF_UNITS, "in_sp500": "True on days the permno is an S&P 500 member"},
            "notes": f"Every permno in the S&P 500 at some point since {start}, all its trading days. "
            "Delisting returns are in dlyret on the row after the last trade (dlydelflg = 'Y').",
        },
    )

    rebuilt = pd.concat(rebuilt).sort_index()
    crsp = read_dataset("market_daily").query("series == 'SP500' and field in ['crsp_vwretd', 'crsp_ewretd']")
    rebuilt = rebuilt.join(crsp.pivot(index="date", columns="field", values="value"))
    rebuilt = rebuilt.rename_axis("date").reset_index()
    write_dataset(
        rebuilt,
        "sp500_rebuilt",
        "processed",
        {
            "inputs": ["processed/stock_daily", "processed/market_daily (SP500 crsp_vwretd, crsp_ewretd)"],
            "units": {
                "vw": "decimal total return (dlyret), members weighted by dlyprevcap",
                "vwx": "decimal price return (dlyretx), members weighted by dlyprevcap",
                "ew": "decimal return, equal-weighted members",
                "n": "members with a return that day",
            },
            "notes": "Check of stock_daily: vw/ew should match CRSP's crsp_vwretd/crsp_ewretd.",
        },
    )
    for ours, theirs in [("vw", "crsp_vwretd"), ("ew", "crsp_ewretd")]:
        both = rebuilt[[ours, theirs]].dropna()
        diff = (both[ours] - both[theirs]).abs()
        print(
            f"sp500_rebuilt {ours} vs {theirs}: {len(both):,} days, corr {both[ours].corr(both[theirs]):.6f}, "
            f"mean |diff| {diff.mean():.2e}, max |diff| {diff.max():.2e}, days with |diff| > 1e-4: {(diff > 1e-4).sum()}"
        )


def build_actions(session: WrdsSession, start: str = DEFAULT_START) -> None:
    """Cache distributions; panel configuration controls event settlement."""
    events = fetch_distributions(session, start)
    print(f"stock_distributions: {len(events):,} components, {events.permno.nunique():,} PERMNOs")


TARGETS = {
    "market": build_market,
    "constituents": build_constituents,
    "stocks": build_stocks,
    "actions": build_actions,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("targets", nargs="*", help=f"What to build: {', '.join(TARGETS)}.")
    parser.add_argument("--all", action="store_true", help="Build all targets.")
    parser.add_argument("--start-date", default=DEFAULT_START)
    parser.add_argument("--wrds-username", default=None)
    parser.add_argument("--refresh", action="store_true", help="Re-query WRDS even if raw data is cached.")
    args = parser.parse_args()
    if not args.all and not args.targets:
        parser.error("name a target or pass --all")
    unknown = set(args.targets) - set(TARGETS)
    if unknown:
        parser.error(f"unknown target(s): {', '.join(sorted(unknown))}")
    return args


def main():
    args = parse_args()
    targets = list(TARGETS) if args.all else args.targets
    session = WrdsSession(resolve_wrds_username(args.wrds_username), refresh=args.refresh)
    try:
        for target in targets:
            TARGETS[target](session, args.start_date)
    finally:
        session.close()
    print(f"\nBuilt: {', '.join(targets)}. Data root: {data_root()}")


if __name__ == "__main__":
    main()
