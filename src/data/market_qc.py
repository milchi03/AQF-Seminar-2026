"""Coverage report, cross-source comparison and quality checks for the market dataset.

Called from `python -m src.data.build` after market_daily is built. Reports are
CSV files in processed/market_daily_qc/ (for reading, not a dataset).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.market import RETURN_FIELDS

MAX_GAP_TRADING_DAYS = 5
OUTLIER_THRESHOLD = 0.15

# fields where the change is a return vs a difference
LEVEL_LIKE_FIELDS = {"price", "tr_level", "open", "high", "low", "close"}
RATE_LIKE_FIELDS = {"yield_ann_pct", "rate_daily"}


def _field(frame: pd.DataFrame, series: str, field: str) -> pd.Series:
    rows = frame[(frame["series"] == series) & (frame["field"] == field)]
    return rows.set_index("date")["value"].sort_index()


def _changes(values: pd.Series, field: str) -> pd.Series:
    if field in LEVEL_LIKE_FIELDS:
        return values.pct_change()
    if field in RATE_LIKE_FIELDS:
        return values.diff()
    return values


def coverage_report(long: pd.DataFrame, nyse: pd.DatetimeIndex) -> pd.DataFrame:
    """Per series/field: span, observation count, % missing and gaps on the NYSE calendar."""
    rows = []
    for (series, field), group in long.groupby(["series", "field"], sort=True):
        dates = pd.DatetimeIndex(group["date"]).sort_values()
        first, last = dates[0], dates[-1]
        calendar = nyse[(nyse >= first) & (nyse <= last)]
        missing = calendar.difference(dates)
        # unchanged values flag stale or carried data
        values = group.sort_values("date")["value"]
        n_zero_change = int((values.diff() == 0).sum()) if field in LEVEL_LIKE_FIELDS else np.nan

        # trading days strictly between obs
        between = nyse.searchsorted(dates[1:], side="left") - nyse.searchsorted(dates[:-1], side="right")
        gap_positions = np.flatnonzero(between > MAX_GAP_TRADING_DAYS)
        gaps = "; ".join(
            f"{dates[i].date()}..{dates[i + 1].date()} ({between[i]} days)" for i in gap_positions
        )

        rows.append(
            {
                "series": series,
                "field": field,
                "source": ", ".join(sorted(group["source"].unique())),
                "first_date": first.date(),
                "last_date": last.date(),
                "n_obs": len(dates),
                "pct_missing_nyse": round(100 * len(missing) / len(calendar), 2) if len(calendar) else np.nan,
                "n_missing_nyse": len(missing),
                "n_obs_off_nyse": len(dates.difference(nyse)),
                "n_zero_change": n_zero_change,
                "n_gaps_gt5": len(gap_positions),
                "gaps_gt5": gaps,
            }
        )
    return pd.DataFrame(rows)


def crosscheck_report(long: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Primary vs. secondary WRDS source on their common dates.

    Changes are simple returns for levels, differences for yields and the raw
    values for fields that already are returns. They are computed on the
    common dates only, so both sides always span the same interval.
    """
    rows = []
    for (series, field, check_source), check in checks.groupby(["series", "field", "source"], sort=True):
        primary = long[(long["series"] == series) & (long["field"] == field)]
        merged = (
            primary[["date", "value"]]
            .merge(check[["date", "value"]], on="date", suffixes=("_primary", "_check"))
            .set_index("date")
            .sort_index()
        )
        if merged.empty:
            continue
        window = (primary["date"] >= merged.index[0]) & (primary["date"] <= merged.index[-1])
        check_window = (check["date"] >= merged.index[0]) & (check["date"] <= merged.index[-1])

        change_primary = _changes(merged["value_primary"], field)
        change_check = _changes(merged["value_check"], field)
        change_diff = (change_primary - change_check).abs().dropna()

        row = {
            "series": series,
            "field": field,
            "primary_source": ", ".join(sorted(primary["source"].unique())),
            "check_source": check_source,
            "overlap_start": merged.index[0].date(),
            "overlap_end": merged.index[-1].date(),
            "n_common": len(merged),
            "n_primary_only": int(window.sum()) - len(merged),
            "n_check_only": int(check_window.sum()) - len(merged),
            "corr_level": np.nan,
            "corr_change": change_primary.corr(change_check),
            "max_abs_diff_change": change_diff.max(),
            "date_max_diff_change": change_diff.idxmax().date() if len(change_diff) else None,
            "p99_abs_diff_change": change_diff.quantile(0.99),
            "max_abs_diff_level": np.nan,
            "date_max_diff_level": None,
            "median_level_ratio": np.nan,
        }
        if field not in RETURN_FIELDS:
            level_diff = (merged["value_primary"] - merged["value_check"]).abs()
            row["max_abs_diff_level"] = level_diff.max()
            row["date_max_diff_level"] = level_diff.idxmax().date()
            row["median_level_ratio"] = (merged["value_primary"] / merged["value_check"]).median()
            row["corr_level"] = merged["value_primary"].corr(merged["value_check"])
        rows.append(row)
    return pd.DataFrame(rows)


def return_outliers(long: pd.DataFrame, threshold: float = OUTLIER_THRESHOLD) -> pd.DataFrame:
    """Daily returns above the threshold, listed for manual inspection (never dropped)."""
    returns = long[long["field"].isin(RETURN_FIELDS)]
    outliers = returns[returns["value"].abs() > threshold]
    return outliers.sort_values(["series", "field", "date"]).reset_index(drop=True)


def integrity_checks(long: pd.DataFrame) -> list[dict]:
    results = [
        {
            "check": "dates are timezone-naive datetime64",
            "scope": "all",
            "passed": pd.api.types.is_datetime64_dtype(long["date"]) and long["date"].dt.tz is None,
            "detail": str(long["date"].dtype),
        }
    ]
    for (series, field), group in long.groupby(["series", "field"], sort=True):
        n_dup = int(group["date"].duplicated().sum())
        results.append(
            {
                "check": "no duplicate dates",
                "scope": f"{series}.{field}",
                "passed": n_dup == 0,
                "detail": f"{n_dup} duplicates",
            }
        )
        results.append(
            {
                "check": "dates sorted",
                "scope": f"{series}.{field}",
                "passed": bool(group["date"].is_monotonic_increasing),
                "detail": "",
            }
        )
    return results


def sanity_checks(long: pd.DataFrame) -> list[dict]:
    results = []

    sp500 = _field(long, "SP500", "price")
    value = sp500.get(pd.Timestamp("2008-10-15"), np.nan)
    results.append(
        {
            "check": "S&P 500 on 2008-10-15 ~ 907.8",
            "scope": "SP500.price",
            "passed": bool(abs(value - 907.8) < 1),
            "detail": f"{value}",
        }
    )

    vix = _field(long, "VIX", "close")["2008-10-01":"2008-11-30"]
    results.append(
        {
            "check": "VIX peak Oct/Nov 2008 ~ 80",
            "scope": "VIX.close",
            "passed": bool(75 <= vix.max() <= 85),
            "detail": f"max {vix.max()} on {vix.idxmax().date()}",
        }
    )

    for series in ["TBILL_1M", "TBILL_3M"]:
        yields = _field(long, series, "yield_ann_pct")
        for start, end in [("2009-01-01", "2015-11-30"), ("2020-04-01", "2021-12-31")]:
            window = yields[start:end]
            results.append(
                {
                    "check": f"T-bill yield near zero {start[:4]}-{end[:4]}",
                    "scope": f"{series}.yield_ann_pct",
                    "passed": bool(window.max() < 0.6),
                    "detail": f"mean {window.mean():.3f}%, max {window.max():.3f}% ({window.idxmax().date()})",
                }
            )
    return results


def return_consistency_checks(long: pd.DataFrame, checks: pd.DataFrame, tol: float = 1e-4) -> list[dict]:
    """Returns recomputed from levels vs. the stored/provided returns."""
    results = []
    pairs = [("price", "ret"), ("tr_level", "tr_ret")]
    for series in sorted(long["series"].unique()):
        for level_field, return_field in pairs:
            level = _field(long, series, level_field)
            stored = _field(long, series, return_field)
            if level.empty or stored.empty:
                continue
            diff = (level.pct_change() - stored).abs().dropna()
            results.append(
                {
                    "check": f"{return_field} equals recomputed return of {level_field}",
                    "scope": series,
                    "passed": bool(diff.max() < tol),
                    "detail": f"max abs diff {diff.max():.2e} over {len(diff)} days",
                }
            )

    crsp = checks[checks["source"] == "wrds:crsp.dsp500_v2"]
    diff = (_field(crsp, "SP500", "price").pct_change() - _field(crsp, "SP500", "ret")).abs().dropna()
    results.append(
        {
            "check": "CRSP sprtrn equals recomputed return of spindx",
            "scope": "SP500 (crsp.dsp500_v2)",
            "passed": bool(diff.max() < tol),
            "detail": f"max abs diff {diff.max():.2e} on {diff.idxmax().date()}",
        }
    )
    return results


def _print_table(title: str, frame: pd.DataFrame):
    print(f"\n=== {title} ===")
    if frame.empty:
        print("(none)")
        return
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90):
        print(frame.to_string(index=False))


def run_quality_checks(
    long: pd.DataFrame, checks: pd.DataFrame, nyse: pd.DatetimeIndex, out_dir: Path
) -> pd.DataFrame:
    """Write the four QC reports to `out_dir`, print them, and return the pass/fail table."""
    coverage = coverage_report(long, nyse)
    crosscheck = crosscheck_report(long, checks)
    outliers = return_outliers(long)
    qc = pd.DataFrame(integrity_checks(long) + sanity_checks(long) + return_consistency_checks(long, checks))

    out_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(out_dir / "coverage_report.csv", index=False)
    crosscheck.to_csv(out_dir / "crosscheck_report.csv", index=False)
    outliers.to_csv(out_dir / "return_outliers.csv", index=False)
    qc.to_csv(out_dir / "qc_checks.csv", index=False)

    _print_table("Coverage (NYSE calendar)", coverage.drop(columns="gaps_gt5"))
    gaps = coverage.loc[coverage["n_gaps_gt5"] > 0, ["series", "field", "gaps_gt5"]]
    _print_table(f"Gaps > {MAX_GAP_TRADING_DAYS} NYSE trading days", gaps)
    _print_table("Cross-source comparison", crosscheck)
    _print_table(f"Return outliers (|r| > {OUTLIER_THRESHOLD:.0%})", outliers)
    failed = qc[~qc["passed"]]
    # dup and sort checks only print when they fail
    shown = qc[~qc["check"].isin(["no duplicate dates", "dates sorted"]) | ~qc["passed"]]
    _print_table("Quality checks", shown)
    print(f"\n{len(qc) - len(failed)}/{len(qc)} checks passed")
    return qc
