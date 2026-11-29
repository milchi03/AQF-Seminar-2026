"""Aligned experiment arrays from explicitly normalized, in-memory observations.

No downloads, filling or corporate-action inference. Select the training universe
with constituents.members_throughout before passing it to build_panel.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.data.actions import distribution_cash, prepare_panel_distributions
from src.data.constituents import members_throughout
from src.data.io import read_dataset, read_manifest


@dataclass(frozen=True)
class MarketPanel:
    """T price dates, N sorted assets; returns describe the T-1 daily intervals.

    Prices: executable USD/share; volumes: shares; split multipliers: new shares
    per old share. Cash dividends: USD per post-split share on that observation
    date. VIX/rates are optional state inputs, not cash-account returns.
    """

    dates: pd.DatetimeIndex
    permnos: NDArray[np.int64]
    prices: NDArray[np.float64]
    volumes: NDArray[np.float64]
    split_multipliers: NDArray[np.float64]
    cash_dividends: NDArray[np.float64]
    stock_returns: NDArray[np.float64]
    index_level: NDArray[np.float64]
    index_returns: NDArray[np.float64]
    vix: NDArray[np.float64] | None
    tbill_rate: NDArray[np.float64] | None
    stock_total_returns: NDArray[np.float64] | None = None
    metadata: dict = field(default_factory=dict)
    trading_allowed: NDArray[np.bool_] | None = None  # false means no trading that day


def training_prefix(panel: MarketPanel, end_index: int) -> MarketPanel:
    """Copy observations through the training endpoint, physically excluding test rows."""
    if not 1 <= end_index < len(panel.dates):
        raise ValueError("Training endpoint must be inside the panel")
    changes = {
        name: getattr(panel, name)[: end_index + 1].copy()
        for name in ("prices", "volumes", "split_multipliers", "cash_dividends", "index_level")
    }
    changes.update(
        {name: getattr(panel, name)[:end_index].copy() for name in ("stock_returns", "index_returns")}
    )
    for name in ("vix", "tbill_rate", "stock_total_returns", "trading_allowed"):
        values = getattr(panel, name)
        stop = end_index if name == "stock_total_returns" else end_index + 1
        changes[name] = None if values is None else values[:stop].copy()
    return replace(
        panel,
        dates=panel.dates[: end_index + 1].copy(),
        permnos=panel.permnos.copy(),
        metadata={**panel.metadata, "evaluation_end": str(panel.dates[end_index].date())},
        **changes,
    )


def build_panel(
    stocks: pd.DataFrame,
    market: pd.DataFrame,
    dates: pd.DatetimeIndex,
    permnos: list[int],
) -> MarketPanel:
    """Align normalized inputs to a complete calendar and an already selected universe.

    Stocks require date, permno, price, volume, split_multiplier, cash_dividend.
    Market requires date, index_level; optional vix/tbill_rate must be complete
    if supplied. The caller explicitly chooses price or total-return benchmark.
    Missing observations raise; no asset is dropped based on test-period data.
    """
    dates = pd.DatetimeIndex(dates)
    if len(dates) < 2 or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Panel dates must contain at least two sorted, unique observations")
    if dates.tz is not None:
        raise ValueError("Panel dates must be timezone-naive")
    if not permnos or len(set(permnos)) != len(permnos) or any(int(p) != p for p in permnos):
        raise ValueError("PERMNOs must be unique integer identifiers")
    assets = np.array(sorted(permnos), dtype=np.int64)
    required = {"date", "permno", "price", "volume", "split_multiplier", "cash_dividend"}
    if missing := required - set(stocks):
        raise ValueError(f"Missing normalized stock columns: {sorted(missing)}")
    if not {"date", "index_level"} <= set(market):
        raise ValueError("Market requires date and index_level")
    stocks = stocks.copy()
    market = market.copy()
    stocks["date"] = pd.to_datetime(stocks["date"])
    market["date"] = pd.to_datetime(market["date"])
    selected = stocks[stocks.permno.isin(assets) & stocks.date.isin(dates)]
    selected_market = market[market.date.isin(dates)]
    if selected.duplicated(["date", "permno"]).any() or selected_market.date.duplicated().any():
        raise ValueError("Duplicate stock/date or market/date observations")

    def stock_array(field: str) -> NDArray[np.float64]:
        values = selected.pivot(index="date", columns="permno", values=field)
        array = values.reindex(index=dates, columns=assets).to_numpy(dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"Missing or nonfinite stock observations: {field}")
        return array

    def market_array(field: str) -> NDArray[np.float64]:
        array = selected_market.set_index("date")[field].reindex(dates).to_numpy(dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"Missing or nonfinite market observations: {field}")
        return array

    prices, volumes, splits, dividends = map(
        stock_array, ["price", "volume", "split_multiplier", "cash_dividend"]
    )
    levels = market_array("index_level")
    if (prices <= 0).any() or (splits <= 0).any() or (levels <= 0).any():
        raise ValueError("Prices, split multipliers and index levels must be positive")
    if (volumes < 0).any() or (dividends < 0).any():
        raise ValueError("Volumes and cash dividends must be nonnegative")
    # split adjusted price return plus cash distributions
    returns = splits[1:] * (prices[1:] + dividends[1:]) / prices[:-1] - 1
    index_returns = levels[1:] / levels[:-1] - 1
    return MarketPanel(
        dates,
        assets,
        prices,
        volumes,
        splits,
        dividends,
        returns,
        levels,
        index_returns,
        market_array("vix") if "vix" in market else None,
        market_array("tbill_rate") if "tbill_rate" in market else None,
    )


def crsp_action_diagnostics(stocks: pd.DataFrame) -> pd.DataFrame:
    """Return unexplained factor/return rows for investigation, without correcting them.

    A residual is evidence of an accounting mismatch, not verification of a spin-off.
    Input rows must be sorted, unique and contain consecutive trading observations.
    """
    out = stocks.sort_values(["permno", "date"]).copy()
    grouped = out.groupby("permno")
    multiplier = grouped.dlycumfacshr.shift() / out.dlycumfacshr
    prices = out["price"] if "price" in out else out.dlyprc.abs()
    previous_price = prices.groupby(out.permno).shift()
    cash = out.get("cash_dividend", 0.0)
    out["reconstructed_return"] = multiplier * (prices + cash) / previous_price - 1
    out["return_residual"] = out.dlyretx - out.reconstructed_return
    first = grouped.cumcount().eq(0)
    invalid = ~first & (out.return_residual.isna() | out.return_residual.abs().gt(1e-6))
    return out.loc[invalid].copy()


def normalize_crsp(
    stocks: pd.DataFrame,
    *,
    distributions: pd.DataFrame | None = None,
    carry_missing_prices: bool = False,
    hold_parent_splitoffs: bool = False,
) -> pd.DataFrame:
    """Normalize executable prices and share factors for price-only accounting.

    Preserves source returns unless explicit missing-price carry is enabled. Checks against
    dlyretx; rejects delistings and events the current share-accounting model
    cannot reproduce. Optional source-backed nonordinary distributions are booked
    as cash equivalents; no payments are inferred from return differences.
    """
    required = {"date", "permno", "dlyprc", "dlyvol", "dlyret", "dlyretx", "dlycumfacshr", "dlydelflg"}
    if missing := required - set(stocks):
        raise ValueError(f"Missing CRSP columns: {sorted(missing)}")
    out = stocks.copy()
    out["date"] = pd.to_datetime(out.date)
    out = out.sort_values(["permno", "date"])
    if out.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate CRSP PERMNO/date observations")
    if out.dlydelflg.eq("Y").any():
        raise ValueError(
            "Delisting settlement unsupported; retain the universe and handle this event explicitly"
        )
    factors = out.dlycumfacshr.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Missing or invalid CRSP share adjustment factors")
    # new shares per old share from crsp cum factors
    previous = out.groupby("permno").dlycumfacshr.shift()
    first = out.groupby("permno").cumcount().eq(0)
    out["split_multiplier"] = (previous / out.dlycumfacshr).where(~first, 1.0)
    out["price"] = out.dlyprc.abs()  # crsp marks bid ask midpoints w a minus sign so take abs
    out["volume"] = out.dlyvol
    out["cash_dividend"] = 0.0  # price only on purpose not a fill
    out["valuation_carried"] = False
    if carry_missing_prices:
        if "dlyprcflg" not in out:
            raise ValueError("Carrying prices requires the source dlyprcflg")
        missing = out.price.isna() & out.dlyvol.isna() & out.dlyretx.isna() & out.dlyprcflg.eq("MP")
        if (missing & out.split_multiplier.ne(1)).any():
            raise ValueError("Cannot carry a missing price across an unvalued corporate action")
        carried = out.groupby("permno").price.ffill()
        if carried[missing].isna().any():
            raise ValueError("Cannot carry without a prior observed price")
        out["source_dlyretx"], out["source_dlyret"] = out.dlyretx, out.dlyret
        out.loc[missing, "price"] = carried[missing]
        out.loc[missing, ["volume", "dlyretx", "dlyret"]] = 0.0
        out.loc[missing, "valuation_carried"] = True
    out.attrs["zero_value_distributions"] = []
    if distributions is not None:
        distributions, assumptions = prepare_panel_distributions(distributions, out)
        out.attrs["zero_value_distributions"] = assumptions
        payments = distribution_cash(distributions).set_index(["permno", "date"]).disdivamt
        keys = pd.MultiIndex.from_frame(out[["permno", "date"]])
        amounts = payments.reindex(keys, fill_value=0.0).to_numpy(dtype=float)
        # source amounts are per pre event share so convert to usd per post split share
        out["cash_dividend"] = amounts / out.split_multiplier.to_numpy(dtype=float)
    out["return_overridden"] = False
    if hold_parent_splitoffs:
        if distributions is None:
            raise ValueError("Split-off treatment requires source distribution records")
        splitoffs = distributions.loc[
            distributions.distype.eq("SP") & distributions.disdetailtype.eq("SECDO"),
            ["permno", "date"],
        ].copy()
        splitoffs["date"] = pd.to_datetime(splitoffs.date)
        mask = pd.MultiIndex.from_frame(out[["permno", "date"]]).isin(pd.MultiIndex.from_frame(splitoffs))
        if out.loc[mask, "split_multiplier"].ne(1).any():
            raise ValueError("Split-off with simultaneous share adjustment needs separate handling")
        if "source_dlyretx" not in out:
            out["source_dlyretx"] = out.dlyretx
        previous_price = out.groupby("permno").price.shift()
        parent_return = out.price / previous_price - 1
        out.loc[mask, "dlyretx"] = parent_return[mask]
        out.loc[mask, "return_overridden"] = True
    unresolved = crsp_action_diagnostics(out)
    if not unresolved.empty:
        examples = unresolved[["date", "permno", "return_residual"]].head(5).to_dict("records")
        raise ValueError(
            f"CRSP price-return/factor mismatch or missing return: {len(unresolved)} rows "
            f"in {unresolved.permno.nunique()} stocks; verify corporate-action records: {examples}"
        )
    return out


def load_cached_panel(
    training_start: str,
    training_end: str,
    evaluation_end: str,
    *,
    return_convention: str,
    include_vix: bool = False,
    include_tbill: bool = False,
    settle_distributions: bool = False,
    carry_missing_prices: bool = False,
    hold_parent_splitoffs: bool = False,
    carry_market_features: bool = False,
) -> MarketPanel:
    """Read existing processed/reference caches only; never download or persist copies.

    Currently supports explicit 'price': dlyretx versus official SP500.price/ret.
    Preserves dlyret separately for analysis, without claiming total-return share
    accounting. Optional features must cover every requested date (no filling).
    The calendar starts at training_start; prepend lookback history separately
    when implementing the environment. Endpoints must be cached trading dates.
    """
    if return_convention != "price":
        raise ValueError(
            "Only price accounting is validated; total-return distributions need a separate adapter"
        )
    start, end, last = map(pd.Timestamp, [training_start, training_end, evaluation_end])
    if not start < end <= last:
        raise ValueError("Require training_start < training_end <= evaluation_end")
    calendar = pd.DatetimeIndex(read_dataset("nyse_calendar", "reference")["date"])
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("Cached calendar must be sorted and unique")
    if any(day not in calendar for day in (start, end, last)):
        raise ValueError("Window endpoints must be present in the cached trading calendar")
    dates = calendar[(calendar >= start) & (calendar <= last)]
    constituents = read_dataset("sp500_constituents", "reference")
    assets = members_throughout(constituents, dates[dates <= end])
    if not assets:
        raise ValueError("No stocks cover the full training window")
    columns = ["date", "permno", "dlyprc", "dlyvol", "dlyret", "dlyretx", "dlycumfacshr", "dlydelflg"]
    if carry_missing_prices:
        columns.append("dlyprcflg")
    stocks = read_dataset(
        "stock_daily",
        parts=[str(y) for y in range(start.year, last.year + 1)],
        columns=columns,
        filters=[("permno", "in", assets), ("date", ">=", start), ("date", "<=", last)],
    )
    distribution_dataset = "stock_distributions"
    distributions = None
    if settle_distributions:
        # backward compat w the old audit cache
        if read_manifest(distribution_dataset, "raw", "wrds_crsp") is None:
            distribution_dataset = "replication_distribution_review"
        if read_manifest(distribution_dataset, "raw", "wrds_crsp") is None:
            raise FileNotFoundError("Missing corporate-action cache; run python -m src.data.build actions")
        distributions = read_dataset(distribution_dataset, "raw", "wrds_crsp")
    normalized = normalize_crsp(
        stocks,
        distributions=distributions,
        carry_missing_prices=carry_missing_prices,
        hold_parent_splitoffs=hold_parent_splitoffs,
    )
    market_filters = [("date", "<=", last)]
    if not carry_market_features:
        market_filters.append(("date", ">=", start))
    market = read_dataset("market_daily", filters=market_filters)

    def series(name: str, source_field: str) -> pd.Series:
        rows = market[(market.series == name) & (market.field == source_field)]
        if rows.date.duplicated().any():
            raise ValueError(f"Duplicate market observations: {name}.{source_field}")
        return rows.set_index("date").value.reindex(dates)

    carried_features = {}

    def state_feature(name: str, field: str) -> pd.Series:
        observed = series(name, field)
        if not carry_market_features:
            return observed
        rows = market[(market.series == name) & (market.field == field)]
        quotes = rows.set_index("date").value.dropna().sort_index()
        values = quotes.reindex(dates, method="ffill")
        quote_dates = pd.Series(quotes.index, index=quotes.index).reindex(dates, method="ffill")
        carried_features[name] = [
            {"date": str(d.date()), "quote_date": str(pd.Timestamp(quote_dates.loc[d]).date())}
            for d in dates[observed.isna() & values.notna()]
        ]
        return values

    features = pd.DataFrame({"date": dates, "index_level": series("SP500", "price").to_numpy()})
    if include_vix:
        features["vix"] = state_feature("VIX", "close").to_numpy()
    if include_tbill:
        features["tbill_rate"] = state_feature("TBILL_1M", "rate_daily").to_numpy()
    panel = build_panel(normalized, features, dates, assets)

    def returns(column: str) -> NDArray[np.float64]:
        values = normalized.pivot(index="date", columns="permno", values=column)
        array = values.reindex(index=dates[1:], columns=assets).to_numpy(dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"Missing CRSP supplied returns: {column}")
        return array

    supplied = returns("dlyretx")
    if not np.allclose(panel.stock_returns, supplied, rtol=0, atol=1e-6):
        raise ValueError("Aligned intervals do not match CRSP price returns; check missing trading days")
    index_returns = series("SP500", "ret").iloc[1:].to_numpy(dtype=float)
    if not np.isfinite(index_returns).all() or not np.allclose(
        panel.index_returns, index_returns, rtol=0, atol=1e-6
    ):
        raise ValueError("Cached benchmark returns do not match daily aligned levels")
    return replace(
        panel,
        trading_allowed=~normalized.groupby("date")
        .valuation_carried.any()
        .reindex(dates)
        .to_numpy(dtype=bool),
        stock_returns=supplied,
        stock_total_returns=returns("dlyret"),
        index_returns=index_returns,
        metadata={
            "inputs": [
                "processed/stock_daily",
                "processed/market_daily",
                "reference/sp500_constituents",
                "reference/nyse_calendar",
            ],
            "universe_rule": "continuous_training_membership",
            "selection_cutoff": str(end.date()),
            "carried_market_features": carried_features,
            "return_overrides": normalized.loc[
                normalized.return_overridden, ["permno", "date", "source_dlyretx", "dlyretx"]
            ]
            .assign(date=lambda x: x.date.dt.strftime("%Y-%m-%d"))
            .to_dict("records")
            if hold_parent_splitoffs
            else [],
            "carried_valuation_dates": [
                str(pd.Timestamp(d).date())
                for d in normalized.loc[normalized.valuation_carried, "date"].unique()
            ],
            "zero_value_distributions": normalized.attrs.get("zero_value_distributions", []),
            "distribution_dataset": distribution_dataset if settle_distributions else None,
            "distribution_manifest": read_manifest(distribution_dataset, "raw", "wrds_crsp")
            if settle_distributions
            else None,
            "distribution_convention": "CRSP nonordinary cash-equivalent" if settle_distributions else "none",
            "training_window": [str(start.date()), str(end.date())],
            "evaluation_end": str(last.date()),
            "return_convention": "price",
            "stock_return_field": "dlyretx",
            "benchmark": "SP500.price/ret",
            "tbill_units": "decimal yield per calendar day" if include_tbill else None,
        },
    )
