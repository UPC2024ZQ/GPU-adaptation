#!/usr/bin/env python3
"""Score one completed zero-shot classification run."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

TASK_ROOT = Path(__file__).resolve().parent
CONTRIBUTOR = TASK_ROOT / "zhangqiao"
RETRY_MODELS = {
    "qihoo360__fg-clip2-base",
    "q-future__one-align",
    "microsoft__LLM2CLIP-EVA02-L-14-336",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--label-index", type=Path)
    args = parser.parse_args()
    candidates = [args.run_dir, TASK_ROOT.parent / args.run_dir, TASK_ROOT / args.run_dir]
    run = next((path.resolve() for path in candidates if path.is_dir()), None)
    if run is None or run.parent.name != "result":
        parser.error("--run-dir must identify a completed run in a model result directory")
    model = run.parent.parent
    if not (model / "model_config.json").is_file():
        parser.error("--run-dir is missing its model configuration")
    if model.parent == CONTRIBUTOR / "models":
        scorer = model / "evaluate.py"
        if scorer.is_file():
            return subprocess.call(
                [sys.executable, "-B", str(scorer), "--run-dir", str(run)], cwd=model
            )
        if model.name in RETRY_MODELS:
            sys.path.insert(0, str(CONTRIBUTOR / "environment/s5000_zero_shot_retry"))
            from run_models import score_run

            print(json.dumps(score_run(run), ensure_ascii=False, indent=2))
            return 0
    if model.parent == TASK_ROOT / "zhoujianjie/models":
        sys.path.insert(0, str(TASK_ROOT / "zhoujianjie"))
        from shared.handoff_runtime import evaluate_run

        print(json.dumps(evaluate_run(model, run), ensure_ascii=False, indent=2))
        return 0
    parser.error("--run-dir has no supported zero-shot scorer")


if __name__ == "__main__":
    raise SystemExit(main())
