"""
Modal-based experiment runner for autoresearch.

Runs a baseline + 4 hyperparameter experiments on an H100, each training for
5 minutes, then prints a comparison table of results.

Usage:
    modal run run_modal.py
"""

import os
import modal

# ---------------------------------------------------------------------------
# Modal setup
# ---------------------------------------------------------------------------

app = modal.App("autoresearch-experiments")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.9.1",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "kernels>=0.11.7",
        "tiktoken>=0.11.0",
        "rustbpe>=0.1.0",
        "pyarrow>=21.0.0",
        "requests>=2.32.0",
        "numpy>=2.2.6",
        "pandas>=2.3.3",
        "matplotlib>=3.10.8",
    )
)

volume = modal.Volume.from_name("autoresearch-cache", create_if_missing=True)
VOLUME_PATH = "/root/.cache/autoresearch"

# Mount local repo files (prepare.py, train.py) into the container
repo_mount = modal.Mount.from_local_dir(
    os.path.dirname(os.path.abspath(__file__)),
    remote_path="/root/autoresearch",
    condition=lambda path: path.endswith(".py") and "run_modal" not in path,
)

# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------
# Each experiment applies string replacements to train.py's hyperparameter
# block (lines 432-451), exactly like the autonomous agent loop does.

EXPERIMENTS = [
    {
        "name": "baseline",
        "description": "Unmodified train.py defaults (DEPTH=8, dim=512)",
        "changes": {},
    },
    {
        "name": "deeper_model",
        "description": "DEPTH 8 -> 12 (more layers, same width)",
        "changes": {"DEPTH = 8": "DEPTH = 12"},
    },
    {
        "name": "shallower_wider",
        "description": "DEPTH 6, ASPECT_RATIO 96 (fewer but wider layers, dim=576)",
        "changes": {"DEPTH = 8": "DEPTH = 6", "ASPECT_RATIO = 64": "ASPECT_RATIO = 96"},
    },
    {
        "name": "higher_matrix_lr",
        "description": "MATRIX_LR 0.04 -> 0.06 (more aggressive Muon LR)",
        "changes": {"MATRIX_LR = 0.04": "MATRIX_LR = 0.06"},
    },
    {
        "name": "all_long_attention",
        "description": 'WINDOW_PATTERN "SSSL" -> "L" (full attention every layer)',
        "changes": {'WINDOW_PATTERN = "SSSL"': 'WINDOW_PATTERN = "L"'},
    },
]

# ---------------------------------------------------------------------------
# Metric parsing
# ---------------------------------------------------------------------------

METRIC_KEYS = [
    "val_bpb", "training_seconds", "total_seconds",
    "peak_vram_mb", "mfu_percent", "total_tokens_M",
    "num_steps", "num_params_M",
]


def parse_metrics(output: str) -> dict:
    """Extract the summary metrics block printed at the end of train.py."""
    metrics = {}
    for line in output.split("\n"):
        line = line.strip()
        for key in METRIC_KEYS:
            if line.startswith(f"{key}:"):
                try:
                    metrics[key] = float(line.split(":")[1].strip())
                except (ValueError, IndexError):
                    pass
    return metrics

# ---------------------------------------------------------------------------
# Remote functions
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_PATH: volume},
    mounts=[repo_mount],
    timeout=600,
)
def prepare_data():
    """Download data shards and train tokenizer (cached on volume)."""
    import subprocess

    # Check if data already exists
    tokenizer_path = os.path.join(VOLUME_PATH, "tokenizer", "tokenizer.pkl")
    if os.path.exists(tokenizer_path):
        print("Data and tokenizer already prepared (cached on volume).")
        return

    # Copy prepare.py into the container and run it
    subprocess.run(
        ["python", "/root/autoresearch/prepare.py", "--num-shards", "8"],
        check=True,
    )
    volume.commit()
    print("Data preparation complete and cached to volume.")


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_PATH: volume},
    mounts=[repo_mount],
    timeout=900,
)
def run_experiment(experiment: dict) -> dict:
    """Apply changes to train.py, run training, and parse results."""
    import subprocess

    os.chdir("/root/autoresearch")

    # Read original train.py
    with open("train.py", "r") as f:
        original = f.read()

    # Apply string replacements
    modified = original
    for old, new in experiment["changes"].items():
        if old not in modified:
            return {
                "name": experiment["name"],
                "description": experiment["description"],
                "status": "error",
                "metrics": {},
                "output_tail": f"Could not find '{old}' in train.py",
            }
        modified = modified.replace(old, new)

    with open("train.py", "w") as f:
        f.write(modified)

    # Run training
    try:
        result = subprocess.run(
            ["python", "train.py"],
            capture_output=True,
            text=True,
            timeout=720,
        )
        output = result.stdout + "\n" + result.stderr
        status = "success" if result.returncode == 0 else "crash"
    except subprocess.TimeoutExpired:
        output = "TIMEOUT: experiment exceeded 12 minutes"
        status = "crash"

    # Parse metrics
    metrics = parse_metrics(output)

    return {
        "name": experiment["name"],
        "description": experiment["description"],
        "status": status,
        "metrics": metrics,
        "output_tail": output[-3000:],  # last 3000 chars for debugging
    }

# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main():
    # Mount local repo files into the image
    # (Modal automatically handles this via the image + volume setup)

    print("=" * 70)
    print("AUTORESEARCH — Modal Experiment Runner")
    print("=" * 70)

    # Step 1: Prepare data
    print("\n[1/2] Preparing data (downloading shards + training tokenizer)...")
    print("       (This is cached on a Modal Volume — fast after the first run)\n")
    prepare_data.remote()

    # Step 2: Run experiments sequentially
    print("\n[2/2] Running experiments sequentially on H100...\n")

    results = []
    for i, exp in enumerate(EXPERIMENTS, 1):
        print(f"  [{i}/{len(EXPERIMENTS)}] {exp['name']}: {exp['description']}")
        result = run_experiment.remote(exp)
        results.append(result)

        bpb = result["metrics"].get("val_bpb")
        if bpb and result["status"] == "success":
            vram = result["metrics"].get("peak_vram_mb", 0)
            params = result["metrics"].get("num_params_M", 0)
            print(f"         -> val_bpb={bpb:.6f}  VRAM={vram:.0f}MB  params={params:.1f}M\n")
        else:
            print(f"         -> STATUS: {result['status']}")
            # Show last few lines for debugging crashes
            tail = result["output_tail"].strip().split("\n")
            for line in tail[-5:]:
                print(f"            {line}")
            print()

    # Step 3: Print comparison table
    print("\n" + "=" * 90)
    print("RESULTS COMPARISON")
    print("=" * 90)
    header = f"{'Name':<22} {'val_bpb':>10} {'delta':>8} {'VRAM(MB)':>10} {'MFU%':>8} {'Params(M)':>10} {'Status':<8}"
    print(header)
    print("-" * 90)

    baseline_bpb = None
    best_name = None
    best_bpb = float("inf")

    for r in results:
        m = r["metrics"]
        bpb = m.get("val_bpb", 0)
        vram = m.get("peak_vram_mb", 0)
        mfu = m.get("mfu_percent", 0)
        params = m.get("num_params_M", 0)

        if r["name"] == "baseline" and bpb > 0:
            baseline_bpb = bpb

        if bpb > 0 and bpb < best_bpb:
            best_bpb = bpb
            best_name = r["name"]

        delta_str = ""
        if baseline_bpb and bpb > 0 and r["name"] != "baseline":
            diff = bpb - baseline_bpb
            delta_str = f"{diff:+.4f}"

        print(
            f"{r['name']:<22} {bpb:>10.6f} {delta_str:>8} "
            f"{vram:>10.0f} {mfu:>8.2f} {params:>10.1f} {r['status']:<8}"
        )

    print("-" * 90)

    if best_name:
        print(f"\nBest experiment: {best_name} (val_bpb = {best_bpb:.6f})")
        if best_name != "baseline" and baseline_bpb:
            improvement = baseline_bpb - best_bpb
            print(f"Improvement over baseline: {improvement:.6f} bpb")

    # Explain what happened
    print("\n" + "=" * 90)
    print("HOW THIS WORKS (the autoresearch loop)")
    print("=" * 90)
    print("""
Each experiment above followed the same loop the autonomous agent uses:

  1. MODIFY  — Apply changes to train.py hyperparameters
  2. RUN     — Train a GPT model for exactly 5 minutes on H100
  3. EVALUATE — Measure val_bpb (bits per byte, lower = better)
  4. DECIDE  — Keep if val_bpb improved, discard if worse

In the full autonomous mode (program.md), an LLM agent runs this loop
overnight (~100 experiments), deciding what to try next based on results.
We just ran a scripted version with 5 predefined experiments.

To run the full autonomous loop, start Claude Code in this repo and say:
  "Read program.md and start experimenting"
""")
