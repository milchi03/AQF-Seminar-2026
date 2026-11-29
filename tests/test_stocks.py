import numpy as np
import pandas as pd
import pytest

from src.data.stocks import add_membership, sp500_returns

D = pd.Timestamp
SPELLS = pd.DataFrame(
    {
        "permno": [1, 1, 2],
        "mbr_start": [D("2020-01-02"), D("2020-01-02"), D("2020-01-03")],  # two segments one spell
        "mbr_end": [D("2020-01-03"), D("2020-01-03"), D("2025-12-31")],
    }
)


def panel(rows):
    """rows: (permno, date, dlyret, dlyprevcap[, dlydelflg]); dlyretx = dlyret - 0.01 (a 1% dividend)"""
    rows = [(*row, "N") if len(row) == 4 else row for row in rows]
    return pd.DataFrame(rows, columns=["permno", "date", "dlyret", "dlyprevcap", "dlydelflg"]).assign(
        date=lambda d: pd.to_datetime(d["date"]),
        permno=lambda d: d["permno"].astype(float),
        dlyretx=lambda d: d["dlyret"] - 0.01,
    )


def test_add_membership_flags_days_inside_a_spell_only():
    out = add_membership(
        panel(
            [
                (1, "2020-01-02", 0.0, 1.0),
                (1, "2020-01-06", 0.0, 1.0),  # after its last day
                (2, "2020-01-02", 0.0, 1.0),  # before its first day
                (2, "2020-01-03", 0.0, 1.0),
                (3, "2020-01-03", 0.0, 1.0),  # never a member
            ]
        ),
        SPELLS,
    )
    assert out["in_sp500"].tolist() == [True, False, False, True, False]
    assert len(out) == 5  # duplicate segments of a spell add no rows
    assert out["permno"].dtype == "int64"


def test_sp500_returns_weights_by_previous_cap_and_skips_missing():
    rows = add_membership(
        panel(
            [
                (1, "2020-01-03", 0.10, 300.0),
                (2, "2020-01-03", -0.02, 100.0),
                (2, "2020-01-06", np.nan, 100.0),  # missing return ignored
                (3, "2020-01-03", 0.50, 1000.0),  # not a member ignored
                (2, "2020-01-07", -1.0, 100.0, "Y"),  # delisting row ignored like crsp index returns
            ]
        ),
        SPELLS,
    )
    out = sp500_returns(rows)
    assert out.loc[D("2020-01-03"), "vw"] == pytest.approx((0.10 * 300 - 0.02 * 100) / 400)
    assert out.loc[D("2020-01-03"), "vwx"] == pytest.approx((0.09 * 300 - 0.03 * 100) / 400)
    assert out.loc[D("2020-01-03"), "ew"] == pytest.approx((0.10 - 0.02) / 2)
    assert out.loc[D("2020-01-03"), "n"] == 2
    assert D("2020-01-06") not in out.index
    assert D("2020-01-07") not in out.index
