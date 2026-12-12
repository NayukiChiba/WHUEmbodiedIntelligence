"""用 Git 中的小型实验记录复核历史数据，无需 GPU、云端凭据或原始权重。"""

import csv
import hashlib
from pathlib import Path

import pytest

from go2locomotion.domain.study_metrics import aggregate

BATCH = "go2study-20261212-121328"
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
RUNS = OUTPUTS / "runs" / BATCH
FIGURES = OUTPUTS / "figures" / BATCH


def _read(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_model_lineage_and_backup_manifest():
    checks = {
        line[66:]: line[:64] for line in (RUNS / "SHA256SUMS").read_text().splitlines()
    }
    assert len(checks) == 273
    assert len([key for key in checks if key.endswith(".pt")]) == 177
    rows = _read(RUNS / "swanlab.csv")
    assert len(rows) == len({r["swanlab_id"] for r in rows}) == 25
    assert sum(int(r["env_steps"]) for r in rows) == 95_877_120
    parents = {}
    for row in rows:
        name = row["run"]
        assert checks[row["checkpoint"]] == row["sha256"]
        assert name + ".tar.gz" in checks and name + "/run.json" in checks
        if row["parent_checkpoint"]:
            initial = row["parent_checkpoint"]
            assert initial in checks
            assert parents[initial.split("/")[0]] == row["parent_run_id"]
            assert int(row["start_iteration"]) == int(Path(initial).stem[6:]) + 1
        parents[name] = row["swanlab_id"]
    for path in FIGURES.rglob("*"):
        if path.is_file():
            key = path.relative_to(FIGURES).as_posix()
            data = path.read_bytes()
            # Git 的 text=auto 会将原始 CSV 的 CRLF 规范化为 LF。
            if path.suffix == ".csv":
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            assert hashlib.sha256(data).hexdigest() == checks[key]


@pytest.mark.parametrize(
    ("folder", "count", "first_seed"),
    [("results", 1080, 84000), ("holdout", 540, 85000)],
)
def test_archived_evaluations_and_statistics(folder, count, first_seed):
    root = FIGURES / folder
    rows = _read(root / "episodes.csv")
    ids = {r["run"]: r["sha256"] for r in _read(RUNS / "swanlab.csv")}
    keys = {(r["run"], r["scene"], r["sensor"], r["eval_seed"]) for r in rows}
    assert len(keys) == len(rows) == count
    assert {int(r["eval_seed"]) for r in rows} == set(
        range(first_seed, first_seed + 10)
    )
    assert all(ids[r["run"]] == r["sha256"] for r in rows)
    computed = aggregate(rows, (42, 43, 44), holdout=folder == "holdout")
    for name, table in zip(("per_seed", "summary", "paired"), computed, strict=True):
        expected = _read(root / f"{name}.csv")
        assert len(table) == len(expected)
        for record, stored in zip(table, expected, strict=True):
            assert record.keys() == stored.keys()
            for k, value in record.items():
                if isinstance(value, (int, float)):
                    assert float(stored[k]) == pytest.approx(
                        value, abs=1e-12, rel=1e-10
                    )
                else:
                    assert stored[k] == value
