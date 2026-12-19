"""Run with TURBOVEC_EXT_PATH pointing at a freshly stamped native build."""

import json
import os
from pathlib import Path
import duckdb
import pytest

X = [[int(i == j) for i in range(64)] for j in range(3)]
DATA = json.dumps(X)
FLAT = ",".join(map(str, sum(X, [])))
BUILD = f"select * from turboquant_build_concat('a.tv',64,4,'{FLAT}')"
ADD = f"select * from turboquant_add('a.tv','{DATA}',64)"
REMOVE = "select * from turboquant_remove('a.tv',0)"


@pytest.fixture
def db(tmp_path, monkeypatch):
    ext = Path(os.environ["TURBOVEC_EXT_PATH"]).resolve()
    monkeypatch.chdir(tmp_path)
    with duckdb.connect(config={"allow_unsigned_extensions": "true"}) as con:
        con.load_extension(str(ext))
        con.execute(BUILD).fetchall()
        yield con


@pytest.mark.parametrize(
    "sql",
    [
        ADD,
        REMOVE,
        BUILD.replace("a.tv", "b.tv"),
        f"select * from turboquant_build('{DATA}',64,4,'b.tv')",
        f"select * from turboquant_build_list([{FLAT}]::float[],4,'b.tv')",
        f"select * from turboquant_build_ivf('{DATA}',64,4,1,'ivf',true)",
        f"select * from turboquant_build_ensemble('{DATA}',64,4,2,'ens')",
    ],
)
def test_plan(db, sql):
    before = Path("a.tv").read_bytes()
    for prefix in ("explain ", "prepare writer as "):
        db.execute(prefix + sql).fetchall()
        assert list(Path(".").iterdir()) == [Path("a.tv")]
        assert Path("a.tv").read_bytes() == before
    assert len(db.execute("execute writer").fetchall()) == 1
    if sql == ADD:
        assert db.execute("execute writer").fetchone()[2] == 9


def test_cache(db):
    def ids():
        return [
            r[0]
            for r in db.execute(
                "select * from turboquant_search('a.tv',?,10)", [json.dumps(X[0])]
            ).fetchall()
        ]

    assert ids()[0] == 0
    db.execute(REMOVE).fetchall()
    assert len(ids()) == 2
    db.execute(ADD).fetchall()
    assert len(ids()) == 5
    db.execute(BUILD).fetchall()
    assert ids()[0] == 0
    db.execute(
        "select * from turboquant_build(?,64,4,'b.tv')", [json.dumps(X[::-1])]
    ).fetchall()
    os.replace("b.tv", "a.tv")
    assert ids()[0] == 2


def test_ivf(db):
    def query(factor):
        return db.execute(
            "select * from turboquant_search_ivf('ivf',?,1,0,?)",
            [json.dumps(X[0]), factor],
        ).fetchone()[0]

    stmt = "select * from turboquant_build_ivf(?,64,4,1,'ivf',?)"
    db.execute(stmt, [DATA, True]).fetchall()
    assert query(3) == 0
    db.execute(stmt, [json.dumps(X[::-1]), False]).fetchall()
    assert not Path("ivf/vectors.f32").exists()
    assert query(1) == query(3) == 2
