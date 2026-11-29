"""Daily CRSP stock data (CIZ `crsp.dsf_v2`) for every stock in the S&P 500 at some point since the start date.

raw/wrds_crsp/dsf_v2 and processed/stock_daily hold one part file per year. A stock's full history from the
start date is kept, not only its days in the index; `in_sp500` marks the days it was a member.
Delisting returns are part of CRSP's CIZ return series: the row after the last trade (dlydelflg = 'Y')
carries the delisting return in `dlyret`. Built via `python -m src.data.build stocks`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.market import WrdsSession

DSF_FIELDS = [
    "dlydelflg",
    "dlyprcflg",
    "dlyretmissflg",
    "dlyprc",
    "dlyret",
    "dlyretx",
    "dlycap",
    "dlyprevcap",
    "shrout",
    "dlyvol",
    "dlyprcvol",
    "dlyopen",
    "dlyhigh",
    "dlylow",
    "dlybid",
    "dlyask",
    "dlycumfacpr",
    "dlycumfacshr",
]
DSF_UNITS = {
    "dlyprc": "USD per share: last trade, or bid/ask average if no trade (see dlyprcflg)",
    "dlyret": "decimal simple return incl. distributions; delisting return on the delisting row",
    "dlyretx": "decimal simple return excl. distributions",
    "dlycap": "thousand USD (dlyprc x shrout)",
    "dlyprevcap": "thousand USD, market cap on the previous trading day",
    "shrout": "thousand shares",
    "dlyvol": "shares",
    "dlyprcvol": "USD (price x volume)",
    "dlyopen": "USD per share",
    "dlyhigh": "USD per share",
    "dlylow": "USD per share",
    "dlybid": "USD per share",
    "dlyask": "USD per share",
    "dlycumfacpr": "cumulative price adjustment factor (splits etc.)",
    "dlycumfacshr": "cumulative shares adjustment factor",
}


def fetch_dsf(session: WrdsSession, start: str, years: list[int]) -> None:
    """Pull dsf_v2 for every permno in the S&P 500 at some point since `start`, one query per year."""
    session.pull_by_year(
        "wrds_crsp",
        "dsf_v2",
        f"""
            select permno, dlycaldt as date, {", ".join(DSF_FIELDS)}
            from crsp.dsf_v2
            where dlycaldt between '{{start}}' and '{{end}}'
              and permno in (select permno from crsp.dsp500list_v2 where mbrenddt >= '{start}')
            order by permno, dlycaldt
        """,
        years,
        units=DSF_UNITS,
        notes=f"Every permno in crsp.dsp500list_v2 with a membership ending on or after {start}; "
        "all its trading days, members or not.",
    )


def add_membership(panel: pd.DataFrame, constituents: pd.DataFrame) -> pd.DataFrame:
    """Copy of `panel` (permno, date, ...) with int64 permno and `in_sp500`: True on days in the index."""
    panel = panel.assign(permno=panel["permno"].astype("int64")).reset_index(drop=True)
    spells = constituents[["permno", "mbr_start", "mbr_end"]].drop_duplicates()
    matched = panel[["permno", "date"]].reset_index().merge(spells, on="permno")
    inside = matched.loc[
        (matched["mbr_start"] <= matched["date"]) & (matched["date"] <= matched["mbr_end"]), "index"
    ]
    return panel.assign(in_sp500=np.isin(panel.index, inside))


def sp500_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily return of the members in `panel`, value-weighted by previous-day market cap and equal-weighted.

    Uses rows with in_sp500 and a non-missing dlyret, without delisting rows (dlydelflg = 'Y'): CRSP's
    index returns (vwretd, ewretd) leave delisting returns out. The value weights also need dlyprevcap.
    Returns columns vw (total return, dlyret), vwx (price return, dlyretx), ew, n (members with a
    return) indexed by date.
    """
    members = panel[panel["in_sp500"] & panel["dlyret"].notna() & (panel["dlydelflg"] != "Y")]
    weighted = members[members["dlyprevcap"].notna()]
    cap = weighted["dlyprevcap"]
    by_date = weighted.assign(
        ret_cap=weighted["dlyret"] * cap,
        retx_cap=weighted["dlyretx"] * cap,
        cap_x=cap.where(weighted["dlyretx"].notna()),
    ).groupby("date")
    return pd.DataFrame(
        {
            "vw": by_date["ret_cap"].sum() / by_date["dlyprevcap"].sum(),
            "vwx": by_date["retx_cap"].sum() / by_date["cap_x"].sum(),
            "ew": members.groupby("date")["dlyret"].mean(),
            "n": members.groupby("date").size(),
        }
    )
