"""Replay the same-card Qwen3.5-4B comparison in a private engine snapshot."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request

from redrsi_serve.doctor import ACCELERATOR_LOCK_PATH
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.process_ownership import enable_child_subreaper


HERE = Path(__file__).resolve().parent
REPORT = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
DEVICE_OP = "python/vllm_ascend/device/device_op.py"
BASE_BLOB = "f5e86ce3215194f8c98b1cd72e611479223e2839"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def measure(engine, prompt, count):
    payload = dict(model=str(engine.model_path), prompt=prompt, temperature=0,
                   max_tokens=count, ignore_eos=True, add_special_tokens=False,
                   return_token_ids=True)
    request = urllib.request.Request(
        f"http://127.0.0.1:{engine.port}/v1/completions",
        json.dumps(payload, separators=(",", ":")).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with HTTP.open(request, timeout=2700) as response:
        raw = response.read()
    elapsed = time.perf_counter() - start
    result = json.loads(raw)
    usage = result["usage"]
    choice = result["choices"][0]
    if (usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != count
            or choice["finish_reason"] != "length" or len(choice["token_ids"]) != count
            or (choice.get("prompt_token_ids") is not None and choice["prompt_token_ids"] != prompt)):
        raise RuntimeError("Unexpected token counts, prompt or finish reason")
    output = json.dumps([choice["token_ids"], choice["text"]]).encode()
    return {"elapsed_s": elapsed, "total_tok_s": (len(prompt) + count) / elapsed,
            "output_hash": hashlib.sha256(output).hexdigest()}


def check_prompt(engine):
    engine._tokenize_golden_texts_via_server()
    prompt = engine.golden_speed_inputs[0]
    encoded = json.dumps(prompt, separators=(",", ":")).encode()
    if (len(engine.golden_acc_inputs) != 6 or len(prompt) != REPORT["prompt_tokens"]
            or hashlib.sha256(encoded).hexdigest() != REPORT["prompt_sha256"]):
        raise RuntimeError("Prompt mismatch. Check the model tokenizer and RedRSI revision.")


def run_variant(engine, name):
    settings = REPORT[name]
    engine.launch_cfg = dict(REPORT["common_args"], model=str(engine.model_path),
                             max_num_batched_tokens=settings["max_num_batched_tokens"],
                             gpu_memory_utilization=settings["gpu_memory_utilization"])
    engine.env_overrides = REPORT["env"].copy()
    control = name == "control"
    if not control:
        subprocess.run(["git", "apply", str(HERE / "stride7680.patch")],
                       cwd=engine.engine_dir, check=True)
    try:
        engine.start_or_restart_server()
        if control:
            check_prompt(engine)
        ok, reason, tokens, raw = engine._run_golden_accuracy(
            record_reference=control, allow_bf16_ulp=False)
        if not ok:
            raise RuntimeError(reason)
        if control:
            engine.golden_acc_tokens, engine.golden_acc_bytes = tokens, raw

        prompt = engine.golden_speed_inputs[0]
        measure(engine, prompt[:8192], 4)
        measure(engine, prompt[:65536], 8)
        rows = []
        for _ in settings["samples"]:
            row = measure(engine, prompt, REPORT["completion_tokens"])
            if row["output_hash"] != REPORT["control"]["samples"][0]["output_hash"]:
                raise RuntimeError(f"{name} differs from the recorded 1M output")
            print(name, row, flush=True)
            rows.append(row)
        return rows
    finally:
        engine.stop_server()


def replay(model, run_dir, port):
    run_dir.mkdir(parents=True, exist_ok=False)
    engine = ResidentSGLangEngine(
        run_dir, model, Path("auto"), python_bin=sys.executable, port=port,
        speed_input_len=REPORT["prompt_tokens"], speed_output_len=REPORT["completion_tokens"],
        speed_requests=1, speed_concurrency=1, workload_mode="offline", engine_kind="vllm",
        minimal_baseline=True, disable_hot_runtime=True, skip_runtime_profiling=True,
    )
    engine.prepare_workspace()
    blob = subprocess.check_output(["git", "hash-object", DEVICE_OP],
                                   cwd=engine.engine_dir, text=True).strip()
    if blob != BASE_BLOB:
        raise RuntimeError(f"Unsupported vllm-ascend device_op.py blob {blob}")
    subprocess.run(["git", "apply", "--check", str(HERE / "stride7680.patch")],
                   cwd=engine.engine_dir, check=True)

    control = run_variant(engine, "control")
    candidate = run_variant(engine, "stride7680")
    median = statistics.median(row["elapsed_s"] for row in candidate)
    result = dict(control=control, stride7680=candidate, median_s=median,
                  same_card_gain_pct=(control[0]["elapsed_s"] / median - 1) * 100)
    report = run_dir / "ablation_result.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=30145)
    args = parser.parse_args()
    enable_child_subreaper()
    with ACCELERATOR_LOCK_PATH.open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(args.model.resolve(strict=True), args.run_dir.resolve(), args.port)
