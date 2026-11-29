import pandas as pd
import pytest

from src.data.constituents import build_segments, member_counts, members_on

D = pd.Timestamp
COLS = ["permno", "seg_start", "seg_end", "ticker", "gvkey"]


def membership(*rows):
    """rows: (permno, first day, last day)"""
    return pd.DataFrame(
        [
            {"permno": p, "indno": 1000500, "mbrstartdt": D(s), "mbrenddt": D(e), "mbrflg": "NORM"}
            for p, s, e in rows
        ]
    )


def names(*rows):
    """rows: (permno, first day, last day, ticker); the other name fields follow the ticker."""
    return pd.DataFrame(
        [
            {
                "permno": p,
                "namedt": D(s),
                "permco": p,
                "nameenddt": D(e),
                "ticker": t,
                "issuernm": f"{t} INC",
                "cusip": f"C{t}",
                "primaryexch": "Q",
                "shareclass": "A",
                "siccd": 7375,
            }
            for p, s, e, t in rows
        ]
    )


def links(*rows):
    """rows: (permno, gvkey, first day, last day or None = still active)"""
    return pd.DataFrame(
        [
            {
                "permno": float(p),  # crsp stores lpermno as double
                "gvkey": g,
                "linktype": "LC",
                "linkprim": "P",
                "linkdt": D(s),
                "linkenddt": D(e) if e else pd.NaT,
            }
            for p, g, s, e in rows
        ]
    )


COMP = pd.DataFrame(
    {
        "gvkey": ["170617", "000001"],
        "conm": ["META PLATFORMS INC", "FIRM ONE"],
        "cik": [None, None],
        "gind": [None, None],
        "gsubind": [None, None],
        "sic": [None, None],
        "naics": [None, None],
    }
)


def rows(table, cols=COLS):
    return [tuple(r) for r in table[cols].itertuples(index=False)]


def test_ticker_change_inside_a_spell_starts_a_new_segment():
    out = build_segments(
        membership((13407, "2013-12-23", "2025-12-31")),
        names((13407, "2012-05-18", "2022-06-08", "FB"), (13407, "2022-06-09", "2025-12-31", "META")),
        links((13407, "170617", "2012-05-18", None)),
        COMP,
    )
    assert rows(out) == [
        (13407, D("2013-12-23"), D("2022-06-08"), "FB", "170617"),
        (13407, D("2022-06-09"), D("2025-12-31"), "META", "170617"),
    ]
    assert out["conm"].tolist() == ["META PLATFORMS INC"] * 2  # compustat header has todays name
    assert out["mbr_start"].eq(D("2013-12-23")).all()
    assert out["permno"].dtype == "int64"


def test_neighbours_with_identical_identifiers_are_merged():
    # crsp starts a new name record eg sic change we drop so no new segment
    out = build_segments(
        membership((1, "2000-01-03", "2000-12-29")),
        names((1, "1999-01-01", "2000-06-30", "AAA"), (1, "2000-07-01", "2001-12-31", "AAA")),
        links((1, "000001", "1999-01-01", None)),
        COMP,
    )
    assert rows(out) == [(1, D("2000-01-03"), D("2000-12-29"), "AAA", "000001")]


def test_missing_link_or_name_gives_na_and_keeps_the_member():
    out = build_segments(
        membership((1, "2000-01-01", "2000-12-31")),
        names((1, "2000-01-01", "2000-05-31", "AAA"), (1, "2000-06-02", "2000-12-31", "BBB")),
        links((1, "000001", "2000-03-01", None)),
        COMP,
    )
    assert rows(out, ["seg_start", "seg_end"]) == [
        (D("2000-01-01"), D("2000-02-29")),
        (D("2000-03-01"), D("2000-05-31")),
        (D("2000-06-01"), D("2000-06-01")),  # no name record that day
        (D("2000-06-02"), D("2000-12-31")),
    ]
    assert out["gvkey"].isna().tolist() == [True, False, False, False]
    assert out["ticker"].isna().tolist() == [False, False, True, False]
    assert out["conm"].tolist()[1:] == ["FIRM ONE"] * 3


def test_short_spell_without_month_end_is_kept():
    table = build_segments(
        membership((1, "2020-03-03", "2020-03-20")),
        names((1, "2019-01-01", "2021-12-31", "AAA")),
        links((1, "000001", "2019-01-01", None)),
        COMP,
    )
    assert len(table) == 1
    assert len(members_on(table, "2020-03-03")) == 1  # first day included
    assert len(members_on(table, "2020-03-20")) == 1  # last day included
    assert len(members_on(table, "2020-03-21")) == 0
    assert member_counts(table, ["2020-02-28", "2020-03-10", "2020-03-31"])["n_securities"].tolist() == [
        0,
        1,
        0,
    ]


def test_member_counts_count_share_classes_once_as_company():
    names_ = names((14593, "2000-01-01", "2030-12-31", "GOOGL"), (14542, "2000-01-01", "2030-12-31", "GOOG"))
    names_["permco"] = 45483  # one company two share classes
    table = build_segments(
        membership((14593, "2014-04-03", "2025-12-31"), (14542, "2014-04-03", "2025-12-31")),
        names_,
        links((14593, "160329", "2000-01-01", None), (14542, "160329", "2000-01-01", None)),
        COMP,
    )
    counts = member_counts(table, ["2020-06-30"]).iloc[0]
    assert (counts["n_securities"], counts["n_companies"]) == (2, 1)


def test_separate_spells_of_one_stock_stay_separate():
    out = build_segments(
        membership((1, "1995-01-02", "1999-06-30"), (1, "2005-01-03", "2010-12-31")),
        names((1, "1990-01-01", "2020-12-31", "AAA")),
        links((1, "000001", "1990-01-01", None)),
        COMP,
    )
    assert rows(out, ["mbr_start", "seg_start", "seg_end"]) == [
        (D("1995-01-02"), D("1995-01-02"), D("1999-06-30")),
        (D("2005-01-03"), D("2005-01-03"), D("2010-12-31")),
    ]


def test_overlapping_links_raise():
    with pytest.raises(ValueError, match="Overlapping"):
        build_segments(
            membership((1, "2000-01-03", "2000-12-29")),
            names((1, "1999-01-01", "2001-12-31", "AAA")),
            links((1, "000001", "1999-01-01", None), (1, "170617", "2000-06-01", None)),
            COMP,
        )
