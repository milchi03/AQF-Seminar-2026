import numpy as np
import pandas as pd
import pytest

from src.data import io
from src.data.market import WrdsSession


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    return tmp_path


def test_write_and_read_dataset_with_manifest(data_dir):
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"]), "x": [1.0, 2.0]})
    path = io.write_dataset(
        df, "prices", "raw", {"query": "select 1", "units": {"x": "USD"}}, source="wrds_comp"
    )
    assert path == data_dir / "raw" / "wrds_comp" / "prices"
    pd.testing.assert_frame_equal(io.read_dataset("prices", "raw", "wrds_comp"), df)
    manifest = io.read_manifest("prices", "raw", "wrds_comp")
    assert manifest["source"] == "wrds_comp"
    assert manifest["date_range"] == ["2020-01-02", "2020-01-03"]
    assert manifest["n_rows"] == 2
    assert manifest["units"] == {"x": "USD"}
    assert "pulled_at" in manifest


def test_raw_layer_requires_source(data_dir):
    with pytest.raises(ValueError):
        io.dataset_path("prices", "raw")


class FakeDb:
    def __init__(self):
        self.queries = []

    def raw_sql(self, sql, date_cols=None):
        self.queries.append(sql)
        return pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "v": [1.0]})


def test_pull_uses_cache_unless_query_changes_or_refresh(data_dir):
    session = WrdsSession("user")
    session._db = FakeDb()
    session.pull("wrds_cboe", "cboe", "select date, v from t", units={})
    session.pull("wrds_cboe", "cboe", "select   date, v\n from t", units={})  # same query diff whitespace
    assert len(session._db.queries) == 1
    session.pull("wrds_cboe", "cboe", "select date, v, w from t", units={})
    assert len(session._db.queries) == 2
    session.refresh = True
    session.pull("wrds_cboe", "cboe", "select date, v, w from t", units={})
    assert len(session._db.queries) == 3


def test_write_parts_reads_back_by_part_and_replaces_stale_files(data_dir):
    def frame(year, n):
        return pd.DataFrame({"date": pd.date_range(f"{year}-01-02", periods=n), "x": range(n)})

    parts = [("2019", frame(2019, 2)), ("2020", frame(2020, 3)), ("2021", frame(2021, 0))]
    path = io.write_parts(iter(parts), "prices", "processed", {"inputs": []})
    assert io.dataset_parts("prices") == ["2019", "2020"]  # empty part skipped
    assert len(io.read_dataset("prices")) == 5
    assert io.read_dataset("prices", parts=["2020"])["date"].dt.year.unique().tolist() == [2020]
    filtered = io.read_dataset("prices", columns=["x"], filters=[("x", "==", 1)])
    assert (filtered.columns.tolist(), len(filtered)) == (["x"], 2)  # one row per part
    manifest = io.read_manifest("prices")
    assert (manifest["n_rows"], manifest["date_range"]) == (5, ["2019-01-02", "2020-01-04"])

    io.write_dataset(frame(2022, 1), "prices", "processed", {"inputs": []})  # single file replaces the parts
    assert not list(path.glob("part-*.parquet"))
    assert len(io.read_dataset("prices")) == 1


class FakeYearDb(FakeDb):
    def raw_sql(self, sql, date_cols=None):
        self.queries.append(sql)
        year = sql.split("'")[1][:4]  # first quoted literal is the start date
        return pd.DataFrame({"date": pd.to_datetime([f"{year}-06-30"]), "v": [1.0]})


def test_pull_by_year_queries_each_year_once_and_caches(data_dir):
    session = WrdsSession("user")
    session._db = FakeYearDb()
    sql = "select date, v from t where date between '{start}' and '{end}'"
    session.pull_by_year("wrds_crsp", "dsf_v2", sql, [2019, 2020], units={})
    assert session._db.queries == [
        "select date, v from t where date between '2019-01-01' and '2019-12-31'",
        "select date, v from t where date between '2020-01-01' and '2020-12-31'",
    ]
    assert io.dataset_parts("dsf_v2", "raw", "wrds_crsp") == ["2019", "2020"]
    session.pull_by_year("wrds_crsp", "dsf_v2", sql, [2019, 2020], units={})
    assert len(session._db.queries) == 2  # cached
    session.pull_by_year("wrds_crsp", "dsf_v2", sql, [2019, 2020, 2021], units={})
    assert len(session._db.queries) == 5  # other years pulled again


def test_training_checkpoint_failed_replace_preserves_previous(tmp_path, monkeypatch):
    from src.data import io
    from src.data.io import read_training_checkpoint, write_training_checkpoint

    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    write_training_checkpoint("atomic", {"weights": np.array([1.0])}, {"completed": 1})

    def fail(*args):
        raise OSError("simulated interruption")

    monkeypatch.setattr(io.os, "replace", fail)
    with pytest.raises(OSError, match="interruption"):
        write_training_checkpoint("atomic", {"weights": np.array([2.0])}, {"completed": 2})
    arrays, metadata = read_training_checkpoint("atomic")
    assert metadata["completed"] == 1
    assert arrays["weights"].tolist() == [1.0]


def test_training_checkpoint_partial_write_preserves_previous(data_dir, monkeypatch):
    io.write_training_checkpoint("partial", {"weights": np.array([1.0])}, {"completed": 1})

    def fail(stream, **arrays):
        stream.write(b"incomplete archive")
        raise OSError("disk write interrupted")

    monkeypatch.setattr(io.np, "savez", fail)
    with pytest.raises(OSError, match="interrupted"):
        io.write_training_checkpoint("partial", {"weights": np.array([2.0])}, {"completed": 2})
    arrays, metadata = io.read_training_checkpoint("partial")
    assert metadata == {"completed": 1}
    assert arrays["weights"].tolist() == [1.0]
    assert list((io.run_path("partial") / "training").glob("*.tmp")) == []


def test_training_checkpoint_survives_hard_kill_during_write(data_dir):
    """A writer killed before replacement must leave the old checkpoint usable."""
    import os
    import subprocess
    import sys

    io.write_training_checkpoint("killed_writer", {"weights": np.array([1.0])}, {"completed": 1})
    program = """
import time
import numpy as np
from src.data import io

def interrupted_write(stream, **arrays):
    stream.write(b'partial archive')
    stream.flush()
    print('WRITING', flush=True)
    time.sleep(30)

io.np.savez = interrupted_write
io.write_training_checkpoint('killed_writer', {'weights': np.array([2.0])}, {'completed': 2})
"""
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", program],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    try:
        assert process.stdout.readline().strip() == "WRITING"
        process.kill()
        process.communicate(timeout=10)
        assert process.returncode != 0
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=10)
    arrays, metadata = io.read_training_checkpoint("killed_writer")
    assert metadata["completed"] == 1
    assert arrays["weights"].tolist() == [1.0]
    io.write_training_checkpoint("killed_writer", {"weights": np.array([3.0])}, {"completed": 3})
    _, metadata = io.read_training_checkpoint("killed_writer")
    assert metadata["completed"] == 3


def test_training_checkpoint_failed_fsync_preserves_previous(data_dir, monkeypatch):
    io.write_training_checkpoint("fsync", {"weights": np.array([1.0])}, {"completed": 1})

    def fail(*args):
        raise OSError("fsync failed")

    monkeypatch.setattr(io.os, "fsync", fail)
    with pytest.raises(OSError, match="fsync failed"):
        io.write_training_checkpoint("fsync", {"weights": np.array([2.0])}, {"completed": 2})
    _, metadata = io.read_training_checkpoint("fsync")
    assert metadata["completed"] == 1


def test_training_checkpoint_detects_corrupt_numeric_payload(data_dir):
    import zipfile

    path = io.write_training_checkpoint("crc", {"weights": np.array([1.0, 2.0])}, {"completed": 1})
    with zipfile.ZipFile(path) as archive:
        payload = archive.read("weights.npy")
    damaged = bytearray(path.read_bytes())
    position = damaged.index(payload) + len(payload) - 1
    damaged[position] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(zipfile.BadZipFile):
        io.read_training_checkpoint("crc")
    assert path.read_bytes() == damaged
