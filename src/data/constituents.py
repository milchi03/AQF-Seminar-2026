"""S&P 500 constituents from CRSP (CIZ), with identifiers as of each date.

Output `reference/sp500_constituents`: one row per segment, i.e. a maximal date range inside a
membership spell over which the stock's CRSP name record and Compustat link stay the same.
The members on day t are the rows with seg_start <= t <= seg_end (see `members_on`).
Built via `python -m src.data.build constituents`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.market import WrdsSession

ONE_DAY = np.timedelta64(1, "D")
OPEN_END = pd.Timestamp("2099-12-31")  # placeholder end date for active links

MEMBER_PERMNOS = "select permno from crsp.dsp500list_v2"
# ls means link for this security only eg etn and j means second share class eg goog
LINK_FILTER = "linktype in ('LU', 'LC', 'LS') and linkprim in ('P', 'C', 'J')"

NAME_FIELDS = ["permco", "ticker", "issuernm", "cusip", "primaryexch", "shareclass", "siccd"]
LINK_FIELDS = ["gvkey"]
COMP_FIELDS = ["conm", "cik", "gind", "gsubind", "sic", "naics"]
SEGMENT_KEYS = ["permno", "mbr_start", "mbr_end"]


# raw pulls cached in raw and filtered in sql


def fetch_membership(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_crsp",
        "dsp500list_v2",
        "select permno, indno, mbrstartdt, mbrenddt, mbrflg from crsp.dsp500list_v2 order by permno, mbrstartdt",
        units={
            "mbrstartdt": "date, first day in the index",
            "mbrenddt": "date, last day in the index (CRSP's last date if still a member)",
        },
        date_cols=["mbrstartdt", "mbrenddt"],
    )


def fetch_names(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_crsp",
        "stocknames_v2",
        f"""
            select permno, namedt, nameenddt, {", ".join(NAME_FIELDS)}
            from crsp.stocknames_v2
            where permno in ({MEMBER_PERMNOS})
            order by permno, namedt
        """,
        units={
            "namedt": "date, first day of the name record",
            "nameenddt": "date, last day of the name record",
        },
        notes="S&P 500 members only (any time).",
        date_cols=["namedt", "nameenddt"],
    )


def fetch_links(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_crsp",
        "ccmxpf_lnkhist",
        f"""
            select lpermno as permno, gvkey, linktype, linkprim, linkdt, linkenddt
            from crsp.ccmxpf_lnkhist
            where lpermno in ({MEMBER_PERMNOS}) and {LINK_FILTER}
            order by lpermno, linkdt
        """,
        units={"linkdt": "date, first day of the link", "linkenddt": "date, last day of the link"},
        notes="S&P 500 members only (any time). linkenddt is NULL while the link is active.",
        date_cols=["linkdt", "linkenddt"],
    )


def fetch_comp_names(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_comp",
        "names",
        f"""
            select gvkey, {", ".join(COMP_FIELDS)}
            from comp.names
            where gvkey in (select gvkey from crsp.ccmxpf_lnkhist where lpermno in ({MEMBER_PERMNOS}) and {LINK_FILTER})
            order by gvkey
        """,
        units={},
        notes="Compustat header: today's values, not as of a date.",
        date_cols=[],
    )


# segments cut membership spells wherever name record or link changes


def _cut_points(records: pd.DataFrame) -> pd.DataFrame:
    """Dates on which a record starts, or the day after it ends: `permno, cut`."""
    starts = records[["permno", "start"]].rename(columns={"start": "cut"})
    ends = records[["permno", "end"]].rename(columns={"end": "cut"})
    ends = ends.assign(cut=ends["cut"] + ONE_DAY)
    return pd.concat([starts, ends], ignore_index=True)


def _as_of(segments: pd.DataFrame, records: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Add `fields` from the record covering each segment's seg_start (NA if none covers it)."""
    matched = segments[["permno", "seg_start"]].reset_index().merge(records, on="permno")
    matched = matched[(matched["start"] <= matched["seg_start"]) & (matched["seg_start"] <= matched["end"])]
    if matched["index"].duplicated().any():
        raise ValueError(f"Overlapping records for fields {fields}")
    return segments.join(matched.set_index("index")[fields])


def build_segments(
    membership: pd.DataFrame, names: pd.DataFrame, links: pd.DataFrame, comp_names: pd.DataFrame
) -> pd.DataFrame:
    """Constituents table from the four raw pulls (columns as returned by the fetch_* functions)."""
    if membership["indno"].nunique() != 1:
        raise ValueError(f"Expected one index in dsp500list_v2, got {sorted(membership['indno'].unique())}")
    spells = membership.rename(columns={"mbrstartdt": "mbr_start", "mbrenddt": "mbr_end"})[SEGMENT_KEYS]
    names = names.rename(columns={"namedt": "start", "nameenddt": "end"}).assign(
        end=names["nameenddt"].fillna(OPEN_END)
    )
    links = links.rename(columns={"linkdt": "start", "linkenddt": "end"}).assign(
        permno=links["permno"].astype("int64"), end=links["linkenddt"].fillna(OPEN_END)
    )

    # segments start at the spell start or at a cut inside the spell
    cuts = spells.merge(
        _cut_points(pd.concat([names[["permno", "start", "end"]], links[["permno", "start", "end"]]])),
        on="permno",
    )
    cuts = cuts[(cuts["cut"] > cuts["mbr_start"]) & (cuts["cut"] <= cuts["mbr_end"])]
    parts = [
        spells.assign(seg_start=spells["mbr_start"]),
        cuts.drop(columns="cut").assign(seg_start=cuts["cut"]),
    ]
    segments = pd.concat([part for part in parts if len(part)])  # skip empty bc pandas warns
    segments = segments.drop_duplicates().sort_values([*SEGMENT_KEYS, "seg_start"], ignore_index=True)
    next_start = segments.groupby(SEGMENT_KEYS)["seg_start"].shift(-1)
    segments["seg_end"] = (next_start - ONE_DAY).fillna(segments["mbr_end"])

    segments = _as_of(segments, names, NAME_FIELDS)
    segments = _as_of(segments, links, LINK_FIELDS)

    # merge neighbours w same ids bc the cut came from a field we drop
    attributes = segments[[*SEGMENT_KEYS, *NAME_FIELDS, *LINK_FIELDS]].astype(str)
    block = attributes.ne(attributes.shift()).any(axis=1).cumsum()
    segments = segments.groupby(block).agg({**{c: "first" for c in segments.columns}, "seg_end": "last"})

    out = segments.reset_index(drop=True).merge(comp_names, on="gvkey", how="left")
    out["permno"] = out["permno"].astype("int64")
    out[["permco", "siccd"]] = out[["permco", "siccd"]].astype("Int64")
    return out[[*SEGMENT_KEYS, "seg_start", "seg_end", *NAME_FIELDS, *LINK_FIELDS, *COMP_FIELDS]]


# queries on the built table


def members_on(constituents: pd.DataFrame, date) -> pd.DataFrame:
    """Rows of reference/sp500_constituents valid on `date`: one row per index member."""
    day = pd.Timestamp(date)
    return constituents[(constituents["seg_start"] <= day) & (day <= constituents["seg_end"])]


def member_counts(constituents: pd.DataFrame, dates) -> pd.DataFrame:
    """Index members on each of `dates`: securities (permnos) and companies (permcos).

    The S&P 500 has 500 companies; a company with several share classes in the index
    (e.g. Alphabet GOOGL and GOOG since 2014) counts once as a company.
    """
    counts = {}
    for d in dates:
        members = members_on(constituents, d)
        counts[pd.Timestamp(d)] = {"n_securities": len(members), "n_companies": members["permco"].nunique()}
    return pd.DataFrame.from_dict(counts, orient="index")


def members_throughout(constituents: pd.DataFrame, trading_dates: pd.DatetimeIndex) -> list[int]:
    """Section 4.1: sorted PERMNOs present on every supplied training trading date.

    Supply the complete training calendar, including the chosen endpoints. Name
    segments are deduplicated to membership spells. Test-period survival is unused.
    """
    dates = pd.DatetimeIndex(trading_dates)
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Training dates must be nonempty, sorted and unique")
    if dates.tz is not None:
        raise ValueError("Trading dates must be timezone-naive")
    spells = constituents[["permno", "mbr_start", "mbr_end"]].drop_duplicates()
    if spells.isna().any().any() or (spells.mbr_start > spells.mbr_end).any():
        raise ValueError("Membership spells must have valid identifiers and endpoints")
    eligible = []
    for permno, group in spells.groupby("permno", sort=True):
        covered = np.zeros(len(dates), dtype=bool)
        for row in group.itertuples(index=False):
            covered |= (dates >= row.mbr_start) & (dates <= row.mbr_end)
        if covered.all():
            eligible.append(int(permno))
    return eligible
