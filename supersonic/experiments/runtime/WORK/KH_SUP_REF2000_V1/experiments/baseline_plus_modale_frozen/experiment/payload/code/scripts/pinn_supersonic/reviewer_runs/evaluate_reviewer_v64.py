#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path


REPO = Path.cwd().resolve()

CHARTS = [
    "C00", "C01", "C02",
    "C10", "C11", "C12",
    "C20", "C21", "C22",
    "C30", "C31", "C32",
]

BASE_EVALUATOR = (
    REPO
    / "scripts/pinn_supersonic/"
      "evaluate_atlas2d_validation_continuousM.py"
)

CURRENT_TRAINER = (
    REPO
    / "scripts/pinn_supersonic/"
      "train_global_supersonic_kappa_q_logamp_continuousM.py"
)


def resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = REPO / p
    return p.resolve()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--tag", required=True)
    parser.add_argument("--run-root", required=True)

    parser.add_argument(
        "--checkpoint",
        default="best_joint_checkpoint.pt",
    )

    parser.add_argument(
        "--stage",
        default="joint",
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    args = parser.parse_args()

    run_root = resolve(args.run_root)

    if not BASE_EVALUATOR.is_file():
        raise FileNotFoundError(BASE_EVALUATOR)

    if not CURRENT_TRAINER.is_file():
        raise FileNotFoundError(CURRENT_TRAINER)

    print("=" * 100)
    print("REVIEWER V64 DIRECT EVALUATION")
    print("=" * 100)
    print("tag        :", args.tag)
    print("run root   :", run_root)
    print("checkpoint :", args.checkpoint)
    print("stage      :", args.stage)
    print("device     :", args.device)

    # ------------------------------------------------------------------
    # Validate all 12 source checkpoints first.
    # ------------------------------------------------------------------

    missing = []

    for chart in CHARTS:
        checkpoint = (
            run_root
            / chart
            / args.checkpoint
        )

        if not checkpoint.is_file():
            missing.append(str(checkpoint))

    if missing:
        raise FileNotFoundError(
            "Missing reviewer checkpoints:\n"
            + "\n".join(missing)
        )

    # ------------------------------------------------------------------
    # Shadow atlas.
    #
    # The historical evaluator expects:
    #
    #   ATLAS_ROOT/N76/runs/Cxx/best_joint_checkpoint.pt
    #
    # We provide that structure with symlinks only.
    # ------------------------------------------------------------------

    shadow_root = (
        REPO
        / "assets/pinn_supersonic/reviewer_runs/"
          "_eval_shadow"
        / args.tag
        / args.stage
    )

    if shadow_root.exists():
        shutil.rmtree(shadow_root)

    shadow_runs = (
        shadow_root
        / "N76"
        / "runs"
    )

    for chart in CHARTS:
        src = run_root / chart
        dst = shadow_runs / chart

        dst.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Make all lightweight run files visible to the evaluator.
        for source_file in src.iterdir():
            if not source_file.is_file():
                continue

            target = dst / source_file.name

            if target.exists() or target.is_symlink():
                target.unlink()

            target.symlink_to(
                source_file.resolve()
            )

        # Alias whichever stage we want to evaluate to the canonical
        # checkpoint name expected by the base evaluator.
        selected = (
            src
            / args.checkpoint
        ).resolve()

        alias = (
            dst
            / "best_joint_checkpoint.pt"
        )

        if alias.exists() or alias.is_symlink():
            alias.unlink()

        alias.symlink_to(selected)

    # ------------------------------------------------------------------
    # Import and redirect the original evaluator.
    # ------------------------------------------------------------------

    evaluator = load_module(
        BASE_EVALUATOR,
        "reviewer_v64_base_evaluator",
    )

    evaluator.ATLAS_ROOT = shadow_root
    evaluator.TRAINER_PATH = CURRENT_TRAINER

    evaluator.parse_args = lambda: argparse.Namespace(
        budget=76,
        device=args.device,
    )

    evaluator.main()

    generated = (
        shadow_root
        / "N76"
        / "validation"
    )

    if not generated.is_dir():
        raise RuntimeError(
            f"Evaluator did not create {generated}"
        )

    destination = (
        REPO
        / "assets/pinn_supersonic/reviewer_runs"
        / args.tag
        / "evaluation"
        / args.stage
    )

    if destination.exists():
        shutil.rmtree(destination)

    shutil.copytree(
        generated,
        destination,
    )

    metadata = {
        "tag": args.tag,
        "run_root": str(run_root),
        "checkpoint": args.checkpoint,
        "stage": args.stage,
        "device": args.device,
        "validation_source": str(
            evaluator.VALIDATION_FILE
        ),
        "trainer": str(CURRENT_TRAINER),
    }

    (
        destination
        / "reviewer_evaluation_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        )
        + "\n"
    )

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)
    print("results:", destination)


if __name__ == "__main__":
    main()
