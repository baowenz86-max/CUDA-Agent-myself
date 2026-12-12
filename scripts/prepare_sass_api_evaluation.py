"""Convert a completed API-generation run to evaluate_sass.py's input format."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def read_json(path):
    with path.open() as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True,
                   help="Export from export_sass_test_bundle.py; contains manifest.json")
    p.add_argument("--generation", type=Path, required=True,
                   help="Completed generate_sass_api.py output directory")
    p.add_argument("--output", type=Path, required=True,
                   help="New predictions directory for evaluate_sass.py")
    a = p.parse_args()

    manifest = read_json(a.bundle / "manifest.json")
    frozen_ids = manifest.get("ids", [])
    if len(frozen_ids) != 113 or len(set(frozen_ids)) != 113:
        raise ValueError("Bundle manifest must contain exactly 113 unique frozen task IDs")
    prompts_hash = hashlib.sha256((a.bundle / "prompts.jsonl").read_bytes()).hexdigest()
    if prompts_hash != manifest.get("prompts_sha256"):
        raise ValueError("prompts.jsonl does not match bundle manifest")

    generation_config = read_json(a.generation / "generation_config.json")
    if generation_config.get("ids") != frozen_ids:
        raise ValueError("Generation task IDs/order do not match the frozen 113-case bundle")
    if generation_config.get("dataset_sha256") != prompts_hash:
        raise ValueError("Generation prompts hash does not match this frozen bundle")

    records = {}
    source_digest = hashlib.sha256()
    for source in (a.bundle / "manifest.json", a.bundle / "prompts.jsonl",
                   a.generation / "generation_config.json"):
        source_digest.update(source.name.encode())
        source_digest.update(source.read_bytes())
    for task_id in frozen_ids:
        task_dir = a.generation / task_id
        result_path = task_dir / "result.json"
        if not result_path.is_file():
            raise ValueError(f"Missing API generation result: {result_path}")
        row = read_json(result_path)
        if row.get("id") != task_id:
            raise ValueError(f"Task ID mismatch in {result_path}")
        if row.get("status") == "api_error":
            raise ValueError(f"API error for {task_id}; resolve/retry generation before evaluation")
        if row.get("status") not in {"generated", "format_failed", "truncated"}:
            raise ValueError(f"Unexpected generation status for {task_id}: {row.get('status')}")
        cuda_path = task_dir / "custom_ops.cu"
        source_digest.update(task_id.encode())
        source_digest.update(result_path.read_bytes())
        if cuda_path.is_file():
            source_digest.update(cuda_path.read_bytes())
        if row.get("format_ok") and not row.get("truncated"):
            if not cuda_path.is_file() or not cuda_path.read_text().strip():
                raise ValueError(f"Valid generation has no nonempty custom_ops.cu for {task_id}")
        records[task_id] = (row, cuda_path)

    adapted_config = dict(generation_config)
    adapted_config["api_generation_dir"] = str(a.generation.resolve())
    adapted_config["test_bundle"] = str(a.bundle.resolve())
    adapted_config["adapted_by"] = "scripts/prepare_sass_api_evaluation.py"
    adapted_config["source_sha256"] = source_digest.hexdigest()
    config_text = json.dumps(adapted_config, ensure_ascii=False, indent=2) + "\n"
    if a.output.exists():
        config_path = a.output / "generation_config.json"
        if config_path.is_file() and read_json(config_path) == adapted_config:
            print(f"Predictions already prepared and source hash matches: {a.output}")
            return
        raise FileExistsError(f"Output exists with different/incomplete contents: {a.output}; choose a new directory")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{a.output.name}.", dir=a.output.parent))
    # The evaluator only needs task IDs and per-task result.json/.cu files.
    (stage / "generation_config.json").write_text(config_text)

    statuses = {}
    for task_id in frozen_ids:
        source_row, source_cuda = records[task_id]
        task_out = stage / task_id
        task_out.mkdir()
        adapted = {
            "id": task_id,
            "status": source_row["status"],
            "format_ok": bool(source_row.get("format_ok")),
            "truncated": bool(source_row.get("truncated")),
            "prompt_tokens": source_row.get("prompt_tokens"),
            "generated_tokens": source_row.get("generated_tokens"),
            "output_budget": source_row.get("output_budget"),
            "seconds": source_row.get("seconds"),
            "finish_reason": source_row.get("finish_reason"),
            "provider": generation_config.get("provider"),
            "model": generation_config.get("model"),
            "response_id": source_row.get("response_id"),
        }
        (task_out / "result.json").write_text(
            json.dumps(adapted, ensure_ascii=False, indent=2) + "\n")
        if source_cuda.is_file():
            shutil.copy2(source_cuda, task_out / "custom_ops.cu")
        statuses[source_row["status"]] = statuses.get(source_row["status"], 0) + 1

    summary = {
        "tasks": len(frozen_ids),
        "generation_statuses": statuses,
        "bundle_prompts_sha256": prompts_hash,
        "generation_dir": str(a.generation.resolve()),
        "note": "API transport errors are rejected; format/truncation failures remain in the 113-task denominator.",
    }
    (stage / "api_generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    stage.rename(a.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
