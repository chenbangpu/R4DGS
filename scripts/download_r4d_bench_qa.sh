#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

REPO_ID="${1:-${R4D_BENCH_REPO_ID:-}}"
OUTPUT_DIR="${2:-${GS_DATA_ROOT}/benchmarks/r4d_bench_qa}"
REVISION="${R4D_BENCH_REVISION:-}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

mkdir -p "${OUTPUT_DIR}"

gsam2_python - <<'PY' "${REPO_ID}" "${OUTPUT_DIR}" "${REVISION}" "${GS_ROOT}/configs/benchmarks/release_protocols.json"
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

registry = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
protocol = registry["protocols"]["release_r4d_dense89_renderer_consistent"]
repo_id = sys.argv[1] or protocol["dataset_repo"]
output_dir = Path(sys.argv[2]).resolve()
requested_revision = sys.argv[3] or protocol["dataset_revision"]

try:
    from huggingface_hub import HfApi, snapshot_download
except ModuleNotFoundError as exc:
    raise SystemExit("Missing huggingface_hub in the query environment; run scripts/setup.sh") from exc

token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
resolved_revision = str(HfApi().dataset_info(repo_id, revision=requested_revision, token=token).sha)

snapshot_path = Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=resolved_revision,
        local_dir=str(output_dir),
        token=token,
        max_workers=4,
        etag_timeout=60,
    )
).resolve()

def _link_or_copy(src: Path, dst: Path) -> None:
    src = src.resolve()
    if dst.exists() and dst.resolve() == src:
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


# Refresh the convenience aliases from the downloaded release, including when
# a previous installation left regular files in the output directory.
benchmark_36 = snapshot_path / "scripts/new_predictions_ground_truth_final.json"
benchmark_89 = snapshot_path / "scripts/new_predictions_ground_truth_all_queries.json"
metadata = snapshot_path / "evaluation/R4D-Bench_queries.json"
for source in (benchmark_36, benchmark_89, metadata):
    if not source.is_file():
        raise FileNotFoundError(source)
if repo_id == protocol["dataset_repo"] and requested_revision == protocol["dataset_revision"]:
    for path, key in ((benchmark_89, "dense_gt_sha256"), (metadata, "query_metadata_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError(f"R4D-Bench-QA v2 checksum mismatch: {path}")

_link_or_copy(benchmark_36, output_dir / "benchmark.json")
_link_or_copy(benchmark_89, output_dir / "benchmark_all_queries.json")

manifest = {
    "repo_id": repo_id,
    "requested_revision": requested_revision,
    "resolved_revision": resolved_revision,
    "hf_endpoint": os.environ.get("HF_ENDPOINT", ""),
    "snapshot_path": str(snapshot_path),
    "token_provided": bool(token),
    "benchmark_36": str((output_dir / "benchmark.json").resolve()),
    "benchmark_89": str((output_dir / "benchmark_all_queries.json").resolve()),
}

(output_dir / "download_manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(output_dir)
print(f"benchmark_36={output_dir / 'benchmark.json'}")
print(f"benchmark_89={output_dir / 'benchmark_all_queries.json'}")
PY

echo "R4D-Bench-QA prepared at ${OUTPUT_DIR}"
