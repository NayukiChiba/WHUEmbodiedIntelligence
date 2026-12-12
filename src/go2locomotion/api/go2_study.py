"""组合 Go2 对照实验的配置、存储、训练与评估后端。"""

from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import sleep

from configs import go2_study_config as config
from configs import load_config, paths
from go2locomotion.application.ports.study import StudyServices
from go2locomotion.application.use_cases.study import evaluate_models, run_study
from go2locomotion.domain.study import StudyPlan, Trial
from go2locomotion.infrastructure.study.runtime import run_worker
from go2locomotion.infrastructure.study.storage import FileStudyStore, latest_checkpoint

from .go2_training import run_go2_training


def _plan() -> StudyPlan:
    formal = load_config(
        "go2_training.yaml",
        paths=paths,
        overlay=paths.experiments_dir / "go2_baseline_formal.yaml",
    )
    progress = load_config(
        "go2_training.yaml",
        paths=paths,
        overlay=paths.experiments_dir / "go2_progress.yaml",
    )
    balance = load_config(
        "go2_training.yaml",
        paths=paths,
        overlay=paths.experiments_dir / "go2_balance.yaml",
    )
    if (
        progress.progress_weight != balance.progress_weight
        or progress.angular_tracking_factor != 1
    ):
        raise ValueError("速度与角速度对照组应仅改变角速度奖励倍率")
    return StudyPlan(
        progress_weight=progress.progress_weight,
        angular_tracking_factor=balance.angular_tracking_factor,
        seeds=formal.seeds,
        num_envs=formal.num_envs,
        iterations=formal.iterations,
        save_interval=formal.save_interval,
        expand_at_iteration=formal.curriculum.expand_at_iteration,
        evaluation_seed=config.evaluation_seed,
        holdout_seed=config.holdout_seed,
        audit_seed=config.audit_seed,
        pilot_seed=config.pilot_seed,
        pilot_envs=config.pilot_envs,
        pilot_iterations=config.pilot_iterations,
        resume_iterations=config.resume_iterations,
        branch_checkpoint=config.branch_checkpoint,
        branch_iterations=config.branch_iterations,
    )


def _evaluate(checkpoints: tuple[Path, ...], output: Path, seed: int) -> None:
    from go2locomotion.infrastructure.study.evaluation import evaluate

    evaluate(
        checkpoints, output, seed, runs_dir=paths.runs_dir, model_dir=paths.model_dir
    )


def _audit(root: Path, seed: int) -> None:
    from go2locomotion.infrastructure.study.noise import audit_noise

    audit_noise(root, seed)


def _render(root: Path, folder: str, video: bool, seed: int) -> None:
    from go2locomotion.infrastructure.study.replay import render

    render(root, folder, video, seed)


def _plot(root: Path, plan: StudyPlan) -> None:
    from go2locomotion.infrastructure.study.figures import plot_study

    plot_study(root, plan)


def _train(root: Path, trial: Trial) -> None:
    output = root / trial.name
    if output.exists():
        raise FileExistsError(f"{output} 缺少完整训练清单，请检查后重试")
    resume = (
        root / trial.parent[0] / f"model_{trial.parent[1]}.pt" if trial.parent else None
    )
    task = partial(
        run_go2_training,
        experiment=trial.experiment,
        mode=trial.mode,
        seed=trial.seed,
        output=output,
        model_output=output,
        num_envs=trial.num_envs,
        iterations=trial.iterations,
        action_rate_factor=trial.action_rate_factor,
        resume=resume,
        swanlab_mode="offline",
    )
    run_worker(
        task,
        root / (trial.name + ".log"),
        threads=1 if trial.method == "balance" else 2,
    )


def _batch_evaluate(checkpoints: tuple[Path, ...], output: Path, seed: int) -> None:
    run_worker(
        partial(_evaluate, checkpoints, output, seed), output.with_suffix(".eval.txt")
    )


def run_go2_evaluation(
    *,
    checkpoints: list[Path] | None = None,
    output: Path | None = None,
    seed: int | None = None,
) -> None:
    """在同一批场景中比较指定权重。

    Args:
        checkpoints: 权重文件列表，默认选取最近完成的标准训练的最终权重。
        output: 新的评估输出目录，默认按时间生成。
        seed: 第一回合的种子，默认使用主评估设置。
    """
    if not checkpoints:
        checkpoints = [latest_checkpoint(paths.runs_dir, paths.model_dir)]
    models = tuple(p.expanduser().resolve(strict=True) for p in checkpoints)
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        output = paths.runs_dir / f"eval_{stamp}"
    print("评估权重", *models, flush=True)
    print("评估目录", output, flush=True)
    evaluate_models(
        models,
        output.expanduser().resolve(),
        config.evaluation_seed if seed is None else seed,
        _evaluate,
    )


def run_go2_study(
    *,
    stage: str,
    study: Path | None = None,
    wait: bool = False,
    archive: Path | None = None,
    holdout: bool = False,
    folder: str | None = None,
    video: bool = False,
) -> None:
    """运行整套实验，或读取同一布局的已归档数据执行单个阶段。

    Args:
        stage: 要执行的阶段。
        study: 实验根目录，默认取 paths.study_dir。
        wait: 是否等待未完成的训练。
        archive: 评估结果的 Drive 归档目录。
        holdout: 在汇总或回放时选用补充对照。
        folder: 回放的分组名。
        video: 是否同时生成视频。
    """
    root = (study or paths.study_dir).expanduser().resolve()
    plan = _plan()
    if config.poll_seconds <= 0:
        raise ValueError("轮询间隔必须为正")

    def replay(label: str, include_video: bool) -> None:
        seed = (
            plan.holdout_seed if label.startswith("holdout/") else plan.evaluation_seed
        )
        run_worker(
            partial(_render, root, label, include_video, seed),
            root / (label + ".replay.txt"),
        )

    services = StudyServices(
        store=FileStudyStore(root),
        train=partial(_train, root),
        evaluate=_batch_evaluate,
        audit=partial(
            run_worker, partial(_audit, root, plan.audit_seed), root / "audit.txt"
        ),
        figures=partial(_plot, root),
        replay=replay,
        wait=partial(sleep, config.poll_seconds),
    )
    run_study(
        stage,
        plan,
        root,
        services,
        wait=wait,
        archive=archive,
        holdout=holdout,
        folder=folder,
        video=video,
    )
