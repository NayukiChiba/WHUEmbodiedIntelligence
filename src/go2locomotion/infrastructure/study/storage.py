"""映射已有的 Colab 训练目录、RSL-RL 文本日志与评估 CSV。"""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from go2locomotion.domain.study import Trial


def _curves(log: Path, num_envs: int):
    fields = {
        "reward": "Mean reward",
        "episode_length": "Mean episode length",
        "training_xy": "Metrics/twist/error_vel_xy",
        "training_yaw": "Metrics/twist/error_vel_yaw",
        "gait": "Episode_Reward/foot_gait",
        "action_cost": "Episode_Reward/action_rate_l2",
    }
    parts = re.split(r"Learning iteration\s+(\d+)/\d+", log.read_text())[1:]
    for index, block in zip(parts[::2], parts[1::2], strict=True):
        metrics = dict(re.findall(r"^\s*([\w /_]+):\s+([-\d.]+)", block, flags=re.M))
        yield {
            "iteration": int(index),
            "steps": (int(index) + 1) * num_envs * 24,
            **{k: float(metrics[v]) if v in metrics else "" for k, v in fields.items()},
        }


@dataclass(frozen=True)
class FileStudyStore:
    """把一个批次的训练日志和评估数据映射到文件系统。

    Attributes:
        root: 实验根目录。
    """

    root: Path

    def prepare(self) -> None:
        """保存首次运行的仓库与依赖信息。"""
        self.root.mkdir(parents=True, exist_ok=True)
        revision = self.root / "revision.txt"
        if not revision.exists():
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            )
            revision.write_text(result.stdout)
        versions = self.root / "versions.txt"
        if not versions.exists():
            result = subprocess.run(
                [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
            )
            if result.returncode:
                result = subprocess.run(
                    ["uv", "pip", "freeze", "--python", sys.executable],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            versions.write_text(result.stdout)

    def manifest(self, trial: Trial) -> dict | None:
        """读取清单，允许尚未开始的分段。"""
        path = self.root / trial.name / "run.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def checkpoint(self, trial: Trial) -> Path:
        """按当前根目录定位权重，兼容从 Colab 下载的清单。"""
        path = self.root / trial.name / trial.checkpoint
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def digest(self, path: Path) -> str:
        """计算 SHA-256，用于核对轨迹和模型的对应关系。"""
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    def history(self, trial: Trial) -> list[dict]:
        """解析训练器逐轮输出。"""
        return list(_curves(self.root / (trial.name + ".log"), trial.num_envs))

    def episodes(self, label: str) -> list[dict] | None:
        """读取评估器写出的逐回合表。"""
        path = self.root / label / "episodes.csv"
        if not path.is_file():
            return None
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    def save(self, folder: str, tables: dict[str, list[dict]]) -> None:
        """在所有校验结束后写出结果。"""
        dest = self.root / folder
        dest.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            with (dest / (name + ".csv")).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

    def archive(self, label: str, destination: Path) -> None:
        """校验 Drive 挂载状态，并按文件核对归档。"""
        if not os.path.ismount("/content/drive"):
            raise RuntimeError("Drive 未挂载")
        dest = destination / label
        dest.mkdir(parents=True, exist_ok=True)
        log = self.root / (label + ".eval.txt")
        for path in (self.root / label).iterdir():
            if path.is_file():
                self._copy(path, dest)
        if log.is_file():
            self._copy(log, dest)

    def _copy(self, path: Path, dest: Path) -> None:
        target = dest / path.name
        shutil.copyfile(path, target)
        if self.digest(target) != self.digest(path):
            raise OSError(f"归档校验失败 {target}")
