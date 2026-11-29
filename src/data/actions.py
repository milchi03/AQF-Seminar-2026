"""Targeted CRSP event verification; source amounts, never return-implied payments."""

import pandas as pd

from src.data.market import WrdsSession


def fetch_distributions(session: WrdsSession, start: str) -> pd.DataFrame:
    """Cache all distribution components for the same universe as fetch_dsf."""
    start = str(pd.Timestamp(start).date())
    return session.pull(
        "wrds_crsp",
        "stock_distributions",
        f"""select d.permno, d.disexdt as date, d.disseqnbr, d.disordinaryflg,
        d.distype, d.dispaymenttype, d.disdetailtype, d.disdivamt, d.disfacpr,
        d.disfacshr, d.dispermno, d.disamountsourcetype
        from crsp.stkdistributions d
        where d.disexdt >= '{start}'
          and d.permno in (select permno from crsp.dsp500list_v2 where mbrenddt >= '{start}')
        order by d.permno, d.disexdt, d.disseqnbr""",
        {
            "disdivamt": "USD amount; interpretation depends on distribution type",
            "disfacpr": "CRSP price factor",
            "disfacshr": "CRSP share factor",
        },
        notes="All source components for the stock-download universe. Settlement remains an explicit panel option.",
    )


def fetch_distribution_review(session: WrdsSession, diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Cache CIZ distribution records only for flagged PERMNO/ex-date pairs."""
    if diagnostics.empty:
        raise ValueError("No flagged event dates")
    pairs = ", ".join(
        f"({int(row.permno)}, DATE '{pd.Timestamp(row.date):%Y-%m-%d}')"
        for row in diagnostics[["permno", "date"]].drop_duplicates().itertuples(index=False)
    )
    return session.pull(
        "wrds_crsp",
        "replication_distribution_review",
        f"""select d.permno, d.disexdt as date, d.disseqnbr, d.disordinaryflg,
        d.distype, d.dispaymenttype, d.disdetailtype, d.disdivamt, d.disfacpr,
        d.disfacshr, d.dispermno, d.disamountsourcetype
        from crsp.stkdistributions d join (values {pairs}) as e(permno, date)
        on d.permno=e.permno and d.disexdt=e.date
        order by d.permno,d.disexdt,d.disseqnbr""",
        {"disdivamt": "USD per pre-event parent share for supported distributions"},
        notes="Targeted event review; split-offs (SECDO) require separate amount verification.",
    )


def prepare_panel_distributions(
    events: pd.DataFrame, stock_rows: pd.DataFrame
) -> tuple[pd.DataFrame, list[dict]]:
    """Scope events to panel observations; flag the approved SECMWM zero-value exception.

    Raw records are never modified. Other missing/invalid payment amounts remain
    errors in distribution_cash, and return-reconciliation checks still apply.
    """
    required = {
        "permno",
        "date",
        "disseqnbr",
        "disordinaryflg",
        "distype",
        "dispaymenttype",
        "disdetailtype",
        "disdivamt",
    }
    if missing := required - set(events):
        raise ValueError(f"Missing distribution columns: {sorted(missing)}")
    scoped = events.copy()
    scoped["date"] = pd.to_datetime(scoped.date)
    keys = pd.MultiIndex.from_frame(stock_rows[["permno", "date"]])
    scoped = scoped.loc[pd.MultiIndex.from_frame(scoped[["permno", "date"]]).isin(keys)].copy()
    zero = (
        scoped.disordinaryflg.eq("N")
        & scoped.distype.eq("SP")
        & scoped.dispaymenttype.eq("OP")
        & scoped.disdetailtype.eq("SECMWM")
        & scoped.disdivamt.isna()
    )
    assumptions = scoped.loc[zero, ["permno", "date", "disseqnbr", "disdetailtype"]].copy()
    assumptions["date"] = assumptions.date.dt.strftime("%Y-%m-%d")
    assumptions["assumed_amount"] = 0.0
    assumptions["reason"] = "Missing SECMWM value treated as zero by explicit project convention"
    scoped.loc[zero, "disdivamt"] = 0.0
    return scoped, assumptions.to_dict("records")


def distribution_cash(events: pd.DataFrame) -> pd.DataFrame:
    """Sum supported nonordinary payments per pre-event parent share.

    Treat distributed securities as immediately monetized at CRSP's reported value,
    without liquidation fees. This is a stated accounting approximation. Optional
    split-offs (SECDO) are excluded: their disdivamt need not be a parent-share payout.
    """
    required = {
        "permno",
        "date",
        "disseqnbr",
        "disordinaryflg",
        "distype",
        "dispaymenttype",
        "disdetailtype",
        "disdivamt",
    }
    if missing := required - set(events):
        raise ValueError(f"Missing distribution columns: {sorted(missing)}")
    events = events.copy()
    events["date"] = pd.to_datetime(events.date)
    if events.duplicated(["permno", "date", "disseqnbr"]).any():
        raise ValueError("Duplicate distribution component")
    supported = events.disordinaryflg.eq("N") & (
        (
            events.distype.eq("SP")
            & events.dispaymenttype.isin(["OS", "OP"])
            & ~events.disdetailtype.eq("SECDO")
        )
        | (events.distype.eq("CP") & events.dispaymenttype.eq("USD"))
    )
    cash = events.loc[supported, ["permno", "date", "disdivamt"]].copy()
    cash["disdivamt"] = pd.to_numeric(cash.disdivamt, errors="raise")
    if (
        cash.disdivamt.isna().any()
        or not cash.disdivamt.ge(0).all()
        or cash.disdivamt.isin([float("inf")]).any()
    ):
        raise ValueError("Distribution amounts must be finite and nonnegative")
    return cash.groupby(["permno", "date"], as_index=False).disdivamt.sum()
