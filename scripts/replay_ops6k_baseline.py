"""Compile and verify saved baseline candidates without making model requests."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from evaluate_sass import run


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or args.timeout < 1:
        parser.error("Expected --limit in 1..100 and a positive timeout")

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_dir() or source == output or source in output.parents:
        parser.error("Use an existing source directory and a separate output directory")

    # Check on the allocated node before producing any task results.
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, verify_ninja_availability

    verify_ninja_availability()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        parser.error("CUDA toolkit nvcc unavailable")
    print(f"Ninja preflight passed; CUDA toolkit: {CUDA_HOME}", flush=True)

    rows = []
    output.mkdir(parents=True, exist_ok=False)
    for task_id in range(args.limit):
        name = f"task_{task_id:04d}"
        saved = sorted((source / name).glob("*/summary.json"))
        task_dir = output / name
        task_dir.mkdir()
        row = {"task_id": task_id, "status": "infrastructure_error"}
        try:
            original = saved[-1]
            old = json.loads(original.read_text())
            row.update(original_result=str(original), original_status=old["status"])
            if old["status"] == "generation_failed":
                row.update(status="generation_failed", error=old.get("error"))
            else:
                work = original.parent / "workdir"
                for name_required in ("model.py", "model_new.py", "binding.cpp",
                                      "kernels/custom_ops.cu", "kernels/custom_ops_binding.cpp"):
                    if not (work / name_required).is_file():
                        raise FileNotFoundError(work / name_required)

                # Keep logs and structured verification evidence, release build files afterwards.
                with tempfile.TemporaryDirectory(prefix="work-", dir=task_dir) as tmp:
                    directory = Path(tmp) / "workdir"
                    shutil.copytree(work, directory, ignore=shutil.ignore_patterns(
                        "build", "*.so", "__pycache__", ".correctness", "results"))
                    env = os.environ.copy()
                    env.pop("DEEPSEEK_API_KEY", None)
                    evidence = directory / ".correctness"
                    env["CUDA_AGENT_RUN_DIR"] = str(evidence)
                    for stage in ("compile", "verification"):
                        result = run([sys.executable, "-m", f"utils.{stage}"],
                                     directory, env, args.timeout, stage)
                        shutil.move(directory / f"{stage}.log", task_dir / f"{stage}.log")
                        row[stage] = result["returncode"]
                        row[f"{stage}_details"] = result
                        if result["returncode"] != 0:
                            row["status"] = f"{stage}_failed"
                            break
                    else:
                        report = evidence / "verification.json"
                        passed = report.is_file() and json.loads(report.read_text()).get("status") == "passed"
                        row["status"] = "success" if passed else "verification_failed"
                    for report_name in ("verification.json", "dependencies.json"):
                        report = evidence / report_name
                        if report.is_file():
                            shutil.copy2(report, task_dir / report_name)
        except Exception as exc:
            row.update(status="infrastructure_error", error=f"{type(exc).__name__}: {exc}")
        save_json(task_dir / "summary.json", row)
        rows.append(row)
        print(f"[{task_id + 1}/{args.limit}] {name}: {row['status']}", flush=True)

    summary = {
        "source": str(source),
        "tasks": len(rows),
        "compiled": sum(row.get("compile") == 0 for row in rows),
        "functionally_correct": sum(row["status"] == "success" for row in rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
    }
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
