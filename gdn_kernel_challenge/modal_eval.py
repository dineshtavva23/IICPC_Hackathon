"""Run on Modal's L4 (the scoring GPU), as in GDN_GPU_and_Scoring.pdf section 2, plus a way to run our own tools.

    modal run modal_eval.py --args "my_submission --quick"                     # evaluate.py, as in the PDF
    modal run modal_eval.py --cmd "python tools/eval_scoring.py my_submission --quick"
    modal run modal_eval.py --cmd "python tools/scale_prefill.py"

The handout folder (this directory) is uploaded at every run, so local edits are picked up.
"""
import pathlib

import modal

HERE = pathlib.Path(__file__).parent
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")    # includes nvcc
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub")
    .env({"HF_HOME": "/models/hf"})
    .add_local_dir(HERE, "/root/handout", ignore=["**/__pycache__", "**/score*.json", "**/*.pdf"])
)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)
app = modal.App("gdn-eval", image=image)


@app.function(gpu="L4", volumes={"/models": weights}, timeout=2 * 3600)
def evaluate(args: str) -> str:
    import subprocess
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3.5-0.8B")                   # downloaded once, then cached in the volume
    weights.commit()
    subprocess.run(f"python evaluate.py {args} --out /tmp/score.json", shell=True, cwd="/root/handout", check=True)
    return open("/tmp/score.json").read()


@app.function(gpu="L4", volumes={"/models": weights}, timeout=2 * 3600)
def run(cmd: str) -> int:
    """Any command from the handout folder on the L4; its output streams to the local terminal."""
    import subprocess
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3.5-0.8B")
    weights.commit()
    subprocess.run("nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv", shell=True)
    return subprocess.run(cmd, shell=True, cwd="/root/handout").returncode


@app.local_entrypoint()
def main(args: str = "--baseline", cmd: str = ""):
    if cmd:
        print(f"exit code {run.remote(cmd)}")
        return
    (HERE / "score_modal.json").write_text(evaluate.remote(args))
    print("report: score_modal.json")
