"""Daily market-level series (indices, VIX, T-bills, gold) from WRDS.

One loader per series, each returning a tidy frame `date, series, field, value, source`.
Built via `python -m src.data.build`.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import read_dataset, read_manifest, write_dataset, write_parts

DEFAULT_START = "1990-01-01"
PGPASS_HOST = "wrds-pgdata.wharton.upenn.edu"
TIDY_COLUMNS = ["date", "series", "field", "value", "source"]

# already returns so never recompute or ffill
RETURN_FIELDS = {"ret", "tr_ret", "crsp_vwretd", "crsp_ewretd"}

# compustat index keys
GVKEYX_SP500 = "000003"
GVKEYX_SP500EW = "187811"
GVKEYX_DJIA = "000005"
GVKEYX_RUSSELL2000 = "156765"  # rebased level w clean returns
GVKEYX_RUSSELL2000_OFFICIAL = "050095"  # official level w bad prints so cross check only
GVKEYX_VIX = "181915"  # cross check only
COMP_GVKEYX = [
    GVKEYX_SP500,
    GVKEYX_SP500EW,
    GVKEYX_DJIA,
    GVKEYX_RUSSELL2000,
    GVKEYX_RUSSELL2000_OFFICIAL,
    GVKEYX_VIX,
]

# datastream index codes
DS_WIG20 = 41310
DS_SP500 = 41620  # cross check only
DS_SP500EW = 41623  # cross check only
DS_DJIA = 13387  # cross check only
DS_RUSSELL2000 = 35327  # same rebased level as compustat so cross check only
DS_INDEX_CODES = [DS_WIG20, DS_SP500, DS_SP500EW, DS_DJIA, DS_RUSSELL2000]

# datastream commodity codes
DS_GOLD_LBM = 1865
DS_GOLD_HH = 1869  # cross check only

# crsp risk free series
CRSP_RF_4WEEK = 2000061
CRSP_RF_13WEEK = 2000062

# units per series field also go into the manifest
MARKET_UNITS = {
    "SP500.price": "index points",
    "SP500.ret": "decimal simple return",
    "SP500.tr_level": "total-return index points (dividends reinvested)",
    "SP500.tr_ret": "decimal simple return",
    "SP500.crsp_vwretd": "decimal return incl. distributions, value-weighted S&P 500 constituents",
    "SP500.crsp_ewretd": "decimal return incl. distributions, equal-weighted S&P 500 constituents",
    "SP500EW.price": "index points",
    "SP500EW.ret": "decimal simple return",
    "DJIA.price": "index points",
    "DJIA.ret": "decimal simple return",
    "RUSSELL2000.price": "rebased index points (official level x 2.4853)",
    "RUSSELL2000.ret": "decimal simple return",
    "WIG20.price": "index points (PLN)",
    "WIG20.ret": "decimal simple return (Warsaw calendar)",
    "VIX.open": "volatility points (annualized %)",
    "VIX.high": "volatility points (annualized %)",
    "VIX.low": "volatility points (annualized %)",
    "VIX.close": "volatility points (annualized %)",
    "TBILL_1M.yield_ann_pct": "% p.a., nominal act/365 (365 * CRSP tdyld * 100), 4-week bill",
    "TBILL_1M.rate_daily": "decimal yield per calendar day (CRSP tdyld), 4-week bill",
    "TBILL_3M.yield_ann_pct": "% p.a., nominal act/365 (365 * CRSP tdyld * 100), 13-week bill",
    "TBILL_3M.rate_daily": "decimal yield per calendar day (CRSP tdyld), 13-week bill",
    "GOLD.price": "USD per troy ounce",
    "GOLD.ret": "decimal simple return (London calendar)",
}


class WrdsSession:
    """Lazy WRDS connection plus the raw-layer cache.

    A raw dataset is re-queried only if it is missing, if its manifest records a
    different query (e.g. a key was added), or if refresh is set. A fully cached
    run therefore needs neither the network nor a Duo approval.
    """

    def __init__(self, username: str | None, refresh: bool = False):
        self.username = username
        self.refresh = refresh
        self._db = None

    @property
    def db(self):
        if self._db is None:
            import wrds  # lazy import bc a fully cached build never needs wrds

            kwargs = {"wrds_username": self.username} if self.username else {}
            self._db = wrds.Connection(**kwargs)
        return self._db

    def pull(
        self,
        source: str,
        dataset: str,
        sql: str,
        units: dict,
        notes: str = "",
        date_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Cached query into raw/<source>/<dataset>.

        `date_cols` are parsed as dates (default: the `date` column). In `sql`, write a
        literal % as %% (the driver treats % as a parameter marker).
        """
        query = " ".join(sql.split())
        manifest = read_manifest(dataset, "raw", source)
        if not self.refresh and manifest and manifest.get("query") == query:
            return read_dataset(dataset, "raw", source)
        df = self.db.raw_sql(query, date_cols=date_cols or ["date"])
        write_dataset(
            df,
            dataset,
            "raw",
            {"query": query, "pulled_by": self.username, "units": units, "notes": notes},
            source=source,
        )
        return df

    def pull_by_year(
        self, source: str, dataset: str, sql_template: str, years: list[int], units: dict, notes: str = ""
    ) -> None:
        """Cached query into raw/<source>/<dataset>, one query and one part file per year.

        `sql_template` contains {start} and {end} (first and last day of the year) and must return a
        `date` column. Read the result with read_dataset(dataset, "raw", source, parts=[...]).
        """
        query = " ".join(sql_template.split()) + f" -- years {years[0]}-{years[-1]}"
        manifest = read_manifest(dataset, "raw", source)
        if not self.refresh and manifest and manifest.get("query") == query:
            return

        def parts():
            for year in years:
                sql = " ".join(sql_template.format(start=f"{year}-01-01", end=f"{year}-12-31").split())
                df = self.db.raw_sql(sql, date_cols=["date"])
                print(f"  {source}/{dataset} {year}: {len(df):,} rows", flush=True)
                yield str(year), df

        write_parts(
            parts(),
            dataset,
            "raw",
            {"query": query, "pulled_by": self.username, "units": units, "notes": notes},
            source=source,
        )

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None


def resolve_wrds_username(cli_username: str | None) -> str | None:
    """CLI flag, then $WRDS_USERNAME, then the user field of the WRDS line in ~/.pgpass."""
    if cli_username:
        return cli_username
    if os.environ.get("WRDS_USERNAME"):
        return os.environ["WRDS_USERNAME"]
    pgpass = Path.home() / ".pgpass"
    if pgpass.exists():
        for line in pgpass.read_text().splitlines():
            parts = line.split(":")
            if len(parts) >= 4 and parts[0] == PGPASS_HOST:
                return parts[3]
    return None


def _sql_list(values: list) -> str:
    return ", ".join(f"'{value}'" if isinstance(value, str) else str(value) for value in values)


# raw pulls one dataset per wrds table


def fetch_comp_idx_daily(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_comp",
        "idx_daily",
        f"""
            select gvkeyx, datadate as date, prccd, prccddiv, prchd, prcld
            from comp.idx_daily
            where gvkeyx in ({_sql_list(COMP_GVKEYX)})
            order by gvkeyx, datadate
        """,
        units={
            "prccd": "index points (close)",
            "prccddiv": "total-return index points",
            "prchd": "index points (high)",
            "prcld": "index points (low)",
        },
    )


def fetch_ds_index(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_ds",
        "ds2indexdata",
        f"""
            select dsindexcode, valuedate as date, pi_ as pi, ri
            from tr_ds_equities.ds2indexdata
            where dsindexcode in ({_sql_list(DS_INDEX_CODES)})
            order by dsindexcode, valuedate
        """,
        units={"pi": "price index points (local currency)", "ri": "total-return index points"},
        notes="Datastream carries values forward on some exchange holidays.",
    )


def fetch_ds_commodity(session: WrdsSession) -> pd.DataFrame:
    """Gold prices. wrds_cmdy_data repeats each date once per auxiliary data type
    with identical OHLC, so DISTINCT collapses the repeats; true conflicts raise."""
    df = session.pull(
        "wrds_ds",
        "wrds_cmdy_data",
        f"""
            select distinct comcode, date_ as date, open_ as open, high, low, close_ as close
            from tr_ds_comds.wrds_cmdy_data
            where comcode in ({_sql_list([DS_GOLD_LBM, DS_GOLD_HH])})
            order by comcode, date_
        """,
        units={
            "open": "USD per troy ounce",
            "high": "USD per troy ounce",
            "low": "USD per troy ounce",
            "close": "USD per troy ounce",
        },
    )
    conflicting = df[df.duplicated(["comcode", "date"], keep=False)]
    if len(conflicting):
        raise ValueError(f"Conflicting Datastream commodity values on {len(conflicting)} rows")
    return df


def fetch_crsp_dsp500(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_crsp",
        "dsp500_v2",
        "select caldt as date, spindx, sprtrn, vwretd, ewretd from crsp.dsp500_v2 order by caldt",
        units={
            "spindx": "index points",
            "sprtrn": "decimal price return",
            "vwretd": "decimal return incl. distributions",
            "ewretd": "decimal return incl. distributions",
        },
    )


def fetch_crsp_riskfree(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_crsp",
        "tfz_dly_rf2",
        f"""
            select kytreasnox, caldt as date, tdyld, tdduratn
            from crsp.tfz_dly_rf2
            where kytreasnox in ({_sql_list([CRSP_RF_4WEEK, CRSP_RF_13WEEK])})
            order by kytreasnox, caldt
        """,
        units={"tdyld": "decimal yield per calendar day", "tdduratn": "days to maturity"},
    )


def fetch_crsp_trading_calendar(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_crsp",
        "metaexchangecalendar",
        "select caldt as date from crsp.metaexchangecalendar where tradingflg = 'Y' order by caldt",
        units={},
        notes="Trading days of the CRSP universe (NYSE calendar); ends with the annual CRSP update.",
    )


def fetch_cboe(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_cboe",
        "cboe",
        "select date, vixo, vixh, vixl, vix from cboe.cboe order by date",
        units={
            "vixo": "volatility points",
            "vixh": "volatility points",
            "vixl": "volatility points",
            "vix": "volatility points",
        },
        notes="Most 1990-1991 dates appear twice; see clean_cboe.",
    )


def fetch_frb_rates(session: WrdsSession) -> pd.DataFrame:
    return session.pull(
        "wrds_frb",
        "rates_daily",
        "select date, dgs1mo, dgs3mo from frb.rates_daily order by date",
        units={"dgs1mo": "% p.a. constant maturity", "dgs3mo": "% p.a. constant maturity"},
    )


# cleaning and tidy helpers


def tidy(df: pd.DataFrame, value_col: str, series: str, field: str, source: str) -> pd.DataFrame:
    """One column of `df` as tidy rows; NaN values are dropped."""
    out = df[["date", value_col]].rename(columns={value_col: "value"})
    out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
    out = out.dropna(subset=["value"])
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["series"] = series
    out["field"] = field
    out["source"] = source
    return out[TIDY_COLUMNS]


def tidy_level_and_return(
    df: pd.DataFrame,
    value_col: str,
    series: str,
    source: str,
    level_field: str = "price",
    return_field: str = "ret",
) -> pd.DataFrame:
    """Level plus the simple return (decimal) between consecutive observations of that level."""
    level = tidy(df, value_col, series, level_field, source).sort_values("date")
    ret = level.copy()
    ret["field"] = return_field
    ret["value"] = level["value"].pct_change()
    return pd.concat([level, ret.dropna(subset=["value"])], ignore_index=True)


def clean_cboe(cboe: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate dates and blank placeholder open/high/low values.

    cboe.cboe stores most 1990-1991 dates twice (close only, and a bar with
    open = high = low = close); two 2003 dates carry conflicting open/high.
    Values that disagree between duplicates are set to NaN. Bars where open,
    high and low all equal the close carry no intraday information, so their
    open/high/low are set to NaN too.
    """
    columns = ["vixo", "vixh", "vixl", "vix"]
    grouped = cboe.groupby("date")[columns]
    clean = grouped.first().mask(grouped.nunique() > 1)
    flat = clean[["vixo", "vixh", "vixl"]].eq(clean["vix"], axis=0).all(axis=1)
    clean.loc[flat, ["vixo", "vixh", "vixl"]] = np.nan
    return clean.reset_index()


def drop_padded_closures(df: pd.DataFrame, value_col: str, trading_dates: pd.Series) -> pd.DataFrame:
    """Drop rows that repeat the previous value on a date missing from `trading_dates`.

    Used for Compustat Russell 2000 (156765), which carries the last value
    forward on market closures (2001-09-11..14, 2012-10-29/30, some Saturdays).
    """
    df = df.sort_values("date")
    padded = (df[value_col].diff() == 0) & ~df["date"].isin(set(trading_dates))
    return df[~padded]


def _comp(session: WrdsSession, gvkeyx: str) -> pd.DataFrame:
    comp = fetch_comp_idx_daily(session)
    return comp[comp["gvkeyx"] == gvkeyx]


def _ds(session: WrdsSession, dsindexcode: int) -> pd.DataFrame:
    ds = fetch_ds_index(session)
    return ds[ds["dsindexcode"] == dsindexcode]


def _gold(session: WrdsSession, comcode: int) -> pd.DataFrame:
    gold = fetch_ds_commodity(session)
    return gold[gold["comcode"] == comcode]


# one loader per series


def load_sp500(session: WrdsSession) -> pd.DataFrame:
    """S&P 500 price and total-return levels (Compustat) plus CRSP vwretd/ewretd."""
    comp = _comp(session, GVKEYX_SP500)
    comp_source = f"wrds:comp.idx_daily[{GVKEYX_SP500}]"
    crsp = fetch_crsp_dsp500(session)
    return pd.concat(
        [
            tidy_level_and_return(comp, "prccd", "SP500", comp_source),
            tidy_level_and_return(comp, "prccddiv", "SP500", comp_source, "tr_level", "tr_ret"),
            tidy(crsp, "vwretd", "SP500", "crsp_vwretd", "wrds:crsp.dsp500_v2"),
            tidy(crsp, "ewretd", "SP500", "crsp_ewretd", "wrds:crsp.dsp500_v2"),
        ],
        ignore_index=True,
    )


def load_sp500_ew(session: WrdsSession) -> pd.DataFrame:
    """S&P 500 Equal Weight price level and return (Compustat)."""
    return tidy_level_and_return(
        _comp(session, GVKEYX_SP500EW), "prccd", "SP500EW", f"wrds:comp.idx_daily[{GVKEYX_SP500EW}]"
    )


def load_djia(session: WrdsSession) -> pd.DataFrame:
    """Dow Jones Industrial Average price level and return (Compustat)."""
    return tidy_level_and_return(
        _comp(session, GVKEYX_DJIA), "prccd", "DJIA", f"wrds:comp.idx_daily[{GVKEYX_DJIA}]"
    )


def load_russell2000(session: WrdsSession) -> pd.DataFrame:
    """Russell 2000 from the rebased Compustat key, without its padded market closures.

    The official-level key 050095 only has trading days, so its dates identify the padding.
    """
    official_dates = _comp(session, GVKEYX_RUSSELL2000_OFFICIAL)["date"]
    comp = drop_padded_closures(_comp(session, GVKEYX_RUSSELL2000), "prccd", official_dates)
    return tidy_level_and_return(comp, "prccd", "RUSSELL2000", f"wrds:comp.idx_daily[{GVKEYX_RUSSELL2000}]")


def load_wig20(session: WrdsSession) -> pd.DataFrame:
    """WIG20 price level and return (Datastream), on the Warsaw calendar."""
    return tidy_level_and_return(
        _ds(session, DS_WIG20), "pi", "WIG20", f"wrds:tr_ds_equities.ds2indexdata[{DS_WIG20}]"
    )


def load_vix(session: WrdsSession) -> pd.DataFrame:
    """VIX open/high/low/close (cboe.cboe), cleaned by clean_cboe."""
    cboe = clean_cboe(fetch_cboe(session))
    return pd.concat(
        [
            tidy(cboe, column, "VIX", field, "wrds:cboe.cboe")
            for column, field in [("vixo", "open"), ("vixh", "high"), ("vixl", "low"), ("vix", "close")]
        ],
        ignore_index=True,
    )


def load_tbill(session: WrdsSession) -> pd.DataFrame:
    """CRSP risk-free rates: 4-week bill as TBILL_1M, 13-week bill as TBILL_3M.

    rate_daily is CRSP tdyld (decimal yield per calendar day);
    yield_ann_pct = 365 * tdyld * 100 (% p.a., nominal act/365).
    """
    riskfree = fetch_crsp_riskfree(session)
    frames = []
    for kytreasnox, series in [(CRSP_RF_4WEEK, "TBILL_1M"), (CRSP_RF_13WEEK, "TBILL_3M")]:
        rf = riskfree[riskfree["kytreasnox"] == kytreasnox].copy()
        rf["yield_ann_pct"] = rf["tdyld"] * 365 * 100
        source = f"wrds:crsp.tfz_dly_rf2[{kytreasnox}]"
        frames += [
            tidy(rf, "yield_ann_pct", series, "yield_ann_pct", source),
            tidy(rf, "tdyld", series, "rate_daily", source),
        ]
    return pd.concat(frames, ignore_index=True)


def load_gold(session: WrdsSession) -> pd.DataFrame:
    """Gold bullion price in USD/troy oz and return (Datastream GOLDBLN), London calendar."""
    return tidy_level_and_return(
        _gold(session, DS_GOLD_LBM), "close", "GOLD", f"wrds:tr_ds_comds.wrds_cmdy_data[{DS_GOLD_LBM}]"
    )


SERIES_LOADERS = [
    load_sp500,
    load_sp500_ew,
    load_djia,
    load_russell2000,
    load_wig20,
    load_vix,
    load_tbill,
    load_gold,
]


def build_market_long(session: WrdsSession, start: str = DEFAULT_START) -> pd.DataFrame:
    """All series in long format from `start` on, sorted by series, field, date."""
    long = pd.concat([loader(session) for loader in SERIES_LOADERS], ignore_index=True)
    long = long[long["date"] >= pd.Timestamp(start)]
    return long.sort_values(["series", "field", "date"], ignore_index=True)


def load_crosschecks(session: WrdsSession, start: str = DEFAULT_START) -> pd.DataFrame:
    """Secondary WRDS sources in the tidy schema; (series, field) match the primary they check."""
    crsp = fetch_crsp_dsp500(session)
    ds_sp500 = _ds(session, DS_SP500)
    frb = fetch_frb_rates(session)
    ds_source = "wrds:tr_ds_equities.ds2indexdata[{}]".format
    frames = [
        tidy(crsp, "spindx", "SP500", "price", "wrds:crsp.dsp500_v2"),
        tidy(crsp, "sprtrn", "SP500", "ret", "wrds:crsp.dsp500_v2"),
        tidy(ds_sp500, "pi", "SP500", "price", ds_source(DS_SP500)),
        tidy(ds_sp500, "ri", "SP500", "tr_level", ds_source(DS_SP500)),
        tidy(_ds(session, DS_SP500EW), "pi", "SP500EW", "price", ds_source(DS_SP500EW)),
        tidy(_ds(session, DS_DJIA), "pi", "DJIA", "price", ds_source(DS_DJIA)),
        tidy(_ds(session, DS_RUSSELL2000), "pi", "RUSSELL2000", "price", ds_source(DS_RUSSELL2000)),
        tidy(
            _comp(session, GVKEYX_RUSSELL2000_OFFICIAL),
            "prccd",
            "RUSSELL2000",
            "price",
            f"wrds:comp.idx_daily[{GVKEYX_RUSSELL2000_OFFICIAL}]",
        ),
        tidy(_comp(session, GVKEYX_VIX), "prccd", "VIX", "close", f"wrds:comp.idx_daily[{GVKEYX_VIX}]"),
        tidy(frb, "dgs1mo", "TBILL_1M", "yield_ann_pct", "wrds:frb.rates_daily[dgs1mo]"),
        tidy(frb, "dgs3mo", "TBILL_3M", "yield_ann_pct", "wrds:frb.rates_daily[dgs3mo]"),
        tidy(
            _gold(session, DS_GOLD_HH),
            "close",
            "GOLD",
            "price",
            f"wrds:tr_ds_comds.wrds_cmdy_data[{DS_GOLD_HH}]",
        ),
    ]
    checks = pd.concat(frames, ignore_index=True)
    return checks[checks["date"] >= pd.Timestamp(start)].reset_index(drop=True)


def nyse_calendar(crsp_trading_days: pd.Series, long: pd.DataFrame) -> pd.DatetimeIndex:
    """CRSP trading days from the first date in `long`, extended with S&P 500 dates after CRSP ends.

    crsp.metaexchangecalendar ends with the annual CRSP update; afterwards the
    Compustat S&P 500 observation dates stand in for the NYSE calendar.
    """
    crsp_days = pd.DatetimeIndex(crsp_trading_days).normalize()
    sp500_days = long.loc[(long["series"] == "SP500") & (long["field"] == "price"), "date"]
    tail = pd.DatetimeIndex(sp500_days[sp500_days > crsp_days.max()])
    days = crsp_days[crsp_days >= long["date"].min()].append(tail)
    return days.unique().sort_values()


def make_wide(long: pd.DataFrame, calendar: pd.DatetimeIndex, ffill: bool = False) -> pd.DataFrame:
    """One column per `SERIES__field`, rows = `calendar` dates up to the last date in `long`.

    The build writes the unfilled version. ffill=True is for analysis code only:
    it carries level-type values forward (including values from off-calendar
    days such as Warsaw sessions), never past a column's last observation, and
    never fills return fields, which would double count a return.
    """
    wide = long.pivot_table(index="date", columns=["series", "field"], values="value", aggfunc="first")
    wide.columns = [f"{series}__{field}" for series, field in wide.columns]
    wide = wide.sort_index()
    if ffill:
        for column in wide.columns:
            if column.split("__", 1)[1] in RETURN_FIELDS:
                continue
            last = wide[column].last_valid_index()
            wide.loc[:last, column] = wide.loc[:last, column].ffill()
    wide = wide.reindex(calendar[calendar <= long["date"].max()])
    wide.index.name = "date"
    return wide.reset_index()
