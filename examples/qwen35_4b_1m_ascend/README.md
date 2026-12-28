# Qwen3.5-4B with a 1M-token prompt on one Ascend 910B3

单卡 BF16 实验中，输入 1,000,000 个 token，生成 128 个 token。基线测量一次，优化配置测量三次，按中位数计算，端到端总吞吐提升 **14.31%**。收益主要来自预填充。测试使用重复文本，不能据此判断百万上下文的检索质量或多并发性能。

## What changed

A separate profile of the control attributed **88.5%** of cumulative NPU
kernel time to `FusedInferAttentionScore`. Codex used this profile to select
prefill candidates, restarted the engine for each configuration and checked
short probes and full responses before comparing request times.

The [patch](stride7680.patch) converts a single causal, paged prefill query
from TND to BNSD for the attention call and restores the output layout.
For the measured interleaved BF16 KV cache, adjacent pages of each tensor
are two physical pages apart. Each view keeps its own storage offset and
uses a one-page stride. Logical page `j` therefore maps to row `2*j`.
For `n` pages the last row is `2*n-2`, so the view needs only `2*n-1` rows.
This avoids copying the full KV pool. Single-token decode and calls outside
the patch's shape and stride checks follow the original path.

The experiment also changed the chunk budget and memory utilization together.
The comparison measures their combined effect with the patch. The individual
contributions remain unknown.

## Same-card measurements

| Configuration | Control | Patched |
| --- | ---: | ---: |
| Maximum batched tokens | 4,096 | 7,680 |
| Memory utilization setting | 0.90 | 0.76 |
| Client elapsed time (s), in order | 553.55842 | 491.16240, 484.27037, 483.80943 |
| Client elapsed time (s), median | 553.55842 | 484.27037 |
| Input + output tokens/s | 1,806.7253 | 2,065.2265 |
| Server prefill (s) | 539.50637 | 470.18967 |
| Server decode (s) | 13.42558 | 13.42882 |

Total throughput is 1,000,128 divided by client elapsed seconds. The gain is
`553.55842 / 484.27037 - 1` (**14.31%**). Server durations come from vLLM
counter deltas for the corresponding requests. The single control sample
limits confidence in the effect size. Repeat both arms before extrapolating.

[results.json](results.json) contains selected fields from the run's
`gpu_lock.scheduler` and the same-card ablation summary. The original run
used six frozen short probes. The patched model matched them byte for byte
and all three long outputs matched the control's token IDs and text. A
separate dynamic FFN W8A8 trial took 484.81980 s and matched the long
response, but only one of six short probes matched. It was rejected.

## Replay the BF16 comparison

Use a Linux environment with one available 64 GB Ascend 910B3, Git, a local
Qwen3.5-4B checkpoint and a working vLLM-Ascend installation. The experiment
used RedRSI-Serve `3fe886c`, CANN 9.2.1, torch-npu 2.10.0.post7,
vLLM 0.30.0+empty, vllm-ascend 0.30.0 and Transformers 5.14.1.
Run from the repository root with the serving Python and a fresh run directory.

```bash
export MODEL_PATH=/path/to/Qwen3.5-4B
PYTHONPATH=. python3 examples/qwen35_4b_1m_ascend/replay.py \
  --model "$MODEL_PATH" --run-dir runs/qwen35-4b-replay
```

The [script](replay.py) acquires the accelerator lock, snapshots the installed
engine, checks the exact `device_op.py` Git blob and applies the patch only
inside the snapshot after the control exits. It uses TP=1, eager text-only
execution, YaRN factor 4, chunked prefill, disabled prefix caching and one
request at a time. No solver API or profiler is needed.

The tokenizer encodes the repository's six prompts. Their concatenated IDs
are repeated and trimmed to 1,000,000 tokens. The script checks the SHA-256
of the compact JSON token array. For each server it runs the short probes,
then warms up with 8,192/4 and 65,536/8 input/output tokens. Measured requests
use temperature zero and ignore EOS. Timing starts after JSON serialization
and ends when the client finishes reading the response.

The replay uses its own control responses for the short probes. Each full
response must match the recorded SHA-256 of Python's default
`json.dumps([token_ids, text]).encode()`. Only a successful comparison writes
`runs/qwen35-4b-replay/ablation_result.json` with client measurements and
the throughput gain. The repeated prompt tests execution and output parity.
Evaluate retrieval, other prompts and concurrent traffic separately.
