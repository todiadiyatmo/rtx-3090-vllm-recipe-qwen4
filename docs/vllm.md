# vLLM recipe: configuration and notes

Applies to [`recipe/yml-qwen4-35b-a3b-fp8-tp4.yml`](../recipe/yml-qwen4-35b-a3b-fp8-tp4.yml) (Qwen4-35B-A3B-FP8,
MTP n=3). How to start it: [setup-and-run.md](setup-and-run.md).

## Engine and topology

vLLM runs from the public vLLM-org image tag **`vllm/vllm-openai:qwen4`**, digest
`sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (pinned in `.env.example` and as the
Compose default). The image is a build of upstream `f247de72` from 3–4 Dec 2026; it reports
`0.1.dev26393+gf247de72b`, PyTorch 2.14.0+cu132, Python 3.14, and ships `sm_86` kernels. It exists because Qwen4
support landed in the ecosystem ahead of plain nightlies; the tag predates three of the upstream fixes this recipe
overlays, which is why [`recipe/overlay/`](../recipe/overlay/) exists. The digest is the identity: if you move the
engine, re-pin and re-read [Patches](#patches).

**Why TP4 × EP and PP1?** The FP8 checkpoint loads at ~10.11 GiB per GPU under TP4, leaving ~11 GB per 24 GiB card
for the KV pin. Pipeline parallelism would halve the KV pool and add stage bubbles without buying memory this
topology lacks; expert parallel keeps the MoE layers sharded across all four cards.

**Checkpoint:** `Qwen/Qwen4-35B-A3B-FP8` revision `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` (7 Dec 2026, the
"MTP 1207" update). Shards 01–30 are byte-identical to earlier revisions; shards 31–33 carry a refreshed MTP head
whose conditional acceptance at draft position 3 reaches 70–95% — the reason this recipe runs `n=3`.

## Configuration

| Setting | Value | Notes |
|---|---|---|
| Engine | `vllm/vllm-openai:qwen4` @ digest + 4 overlay files | Upstream build `f247de72`; overlays see [Patches](#patches) |
| Parallelism | TP=4, PP=1, expert parallel | `--tensor-parallel-size 4 --pipeline-parallel-size 1 --enable-expert-parallel` |
| Weights / activations | FP8 checkpoint, BF16 activations | `--dtype bfloat16` |
| Engram / PLE table | host RAM, pinned | `--engram-config={"cpu_offload": true}`; host peaks near 58 GB |
| KV cache | FP8 e4m3, fixed per-GPU pin | `--kv-cache-dtype fp8_e4m3` + `--kv-cache-memory-bytes 11000000000`; pool 1,633,024 tok at n=3 (1,642,811 at the released cap). Ampere has no native FP8 math; the kernel decodes bytes to BF16 inside attention |
| Context limit | 378,528 | `--max-model-len 378528`; native ceiling is 1,048,576. One full-length context uses ~1/4.34 of the pool; six concurrent sessions fit at ~262K each. Benchmarks in this repo were taken at 344,064 |
| Concurrency | 6 sequences | `--max-num-seqs 6` |
| Prefill batch budget | 1,024 tokens | `--max-num-batched-tokens 1024`, chunked prefill on |
| Prefix caching | on | `--enable-prefix-caching --prefix-match-unit 64`; retention 640 = 2 × block size 320 with the P1 overlay |
| Speculative decoding | MTP, 3 draft tokens, shared index | `--speculative-config={"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`; gains and costs in [Measured results](#measured-results) |
| CUDA graphs | FULL_AND_PIECEWISE + prefill capture sizes to 512 | `prefill_cudagraph_capture_token_sizes` up to 512 made cold prefill 35–45% faster for ~0.3 GiB more graph memory |
| Indexer workspace | 128 MiB | `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (the 512 MiB default does not fit the margin) |
| All-reduce / NCCL | NCCL, P2P allowed, 4 channels | `--disable-custom-all-reduce` (no NVLink), `NCCL_CUMEM_ENABLE=0`, `NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=SYS` |
| Allocator | expandable segments | both `PYTORCH_ALLOC_CONF` and `PYTORCH_CUDA_ALLOC_CONF` (PyTorch and vLLM read different names) |
| Chat template | **none** | The Qwen4 native chat encoder rejects Jinja templates; the checkpoint's built-in encoder is used. See [Known failure modes](#known-failure-modes) |
| Parsers | reasoning `qwen4`, tools `qwen4` | `--reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice`; reasoning returns in a separate field |
| Vision | on, bounded | `--limit-mm-per-prompt={"image":16}`, `--mm-processor-kwargs={"max_pixels":1048576}` |
| Remote code | `--trust-remote-code` | The checkpoint ships its own `.py` tokenizer/chat-encoder/processor files. Acceptable for official `Qwen/` org checkpoints at a pinned revision whose `.py` files you reviewed; third-party checkpoints stay without it |
| Container | `ipc: host`, `SYS_PTRACE`, `seccomp=unconfined`, `shm_size 16gb` | Needed by the engram/PLE offload CUDA IPC path (`pidfd_getfd`); use on a trusted host |
| Logging / restart | json-file 50 MB × 5, `restart: "no"` | Bounded logs; failures stay visible on first deployment |

### GPU-to-GPU transfers (P2P)

The reference rig uses a patched NVIDIA driver that lets the GPUs exchange data directly instead of through
system RAM. The `.env` defaults (`NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=SYS`) permit P2P but cannot add it to a
driver that lacks it: **without driver-level P2P set `NCCL_P2P_DISABLE=1`** — multi-GPU communication then goes
through system RAM and will be slower. TP4 all-reduce happens on every layer, so benchmark your own setup; do not
assume the reference speeds carry over.

## Patches

Four Python files from [`recipe/overlay/`](../recipe/overlay/) are bind-mounted read-only over the copies inside
the image (mount root `/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/`). No rebuild, no fork; the
files keep their upstream Apache-2.0 SPDX headers.

| Overlay | Files | Upstream PRs | Effect (measured, same-session A/B) |
|---|---|---|---|
| O2 | `hyperconnection.py`, `hc.py` | [#71906](https://github.com/vllm-project/vllm/pull/71906), [#72079](https://github.com/vllm-project/vllm/pull/72079), [#72080](https://github.com/vllm-project/vllm/pull/72080) — merged 5–8 Dec 2026 | Triton HyperConnection kernels for `sm_8x`: cold prefill +3…+7%, decode solo +1…+1.5% |
| P1 | `qsa.py`, `model.py` | [#72130](https://github.com/vllm-project/vllm/pull/72130) — open at release time | Packed QSA+GDN caches: block size 1088 → 320, KV pool +1.5%, cold prefill +5.5…+24.7%; 6-stream cold burst −5.8% (even when warm) |

Notes:

- The pinned image was built 3–4 Dec 2026, **before** the O2 PRs merged — hence the overlays. Any engine build
  from 8 Dec 2026 or later already contains O2.
- `qsa.py` also carries a small import shim for `get_default_pp_partition`, used only when PP > 1 (this recipe
  runs PP1).
- **Removing P1 later:** the attention block size returns to 1088 and `--prefix-cache-retention-interval` must
  return to 2176 (2 × block). The boot log prints the block size and the KV pool; check both after any change.
- Verify the mounts with `sha256sum -c` on the host and inside the container before trusting a benchmark
  (commands in [recipe/overlay/README.md](../recipe/overlay/README.md)).

## Measured results

Reference configuration (O2 + P1, MTP n=3, `max-model-len` 344,064), one session on 7 Dec 2026, 4× RTX 3090 @200 W:

| Metric | Value | Harness |
|---|---:|---|
| Decode narrative / code, solo (tok/s, n=5) | 193.9 / 260.5 | `bench.sh` |
| Decode at 10K / 50K / 100K context (tok/s) | 262.9 / 262.7 / 248.7 | `probe-hotcold.py` |
| Cold prefill 10K / 50K / 100K (tok/s) | 6,444 / 6,074 / 5,917 | `probe-hotcold.py` |
| Cold prefill 10K / 90K (tok/s) | 6,025 / 6,272 | `bench.sh` |
| Six streams, cold / hot (tok/s aggregate) | 313.0 / 779.3 | `probe-parallel.py` |
| TTFT short prompt, narrative / code (ms) | 71 / 74 | `bench.sh` |
| MTP mean accepted tokens/step, tool calls (ceiling 4.0) | 3.645 (`pos=2`\|`pos=1` = 95.4%) | Prometheus deltas |
| Tool calls / vision | 60/60 streaming PASS / PASS | probes |
| Boot to healthy / KV pool / min VRAM headroom / OOM | 137 s / 1,633,024 tok / 1,318 MiB / 0 | boot log |

What moved the numbers, in order (each an A/B in one session on this rig):

1. **Prefill CUDA-graph capture sizes** (5 Dec): capturing prefill graphs up to 512 tokens took cold prefill from
   ~4.0–4.2K to ~5.5–5.9K tok/s (+35–45%) for ~0.3 GiB more graph memory; decode unchanged.
2. **O2 overlay** (6 Dec): cold prefill +3…+7% across depths, decode solo +1…+1.5%.
3. **P1 overlay** (7 Dec): cold prefill +5.5…+24.7% depending on depth and harness, KV pool +1.5%; the only
   regression was the 6-stream cold burst (−5.8%), which disappears when the prefix cache is warm.
4. **MTP 1207 checkpoint + n=3** (7 Dec): over the configuration the author ran in daily use before this release
   (earlier checkpoint revision, MTP n=2), decode code +18.8%, deep-context
   decode +19.7…+24.5%, 6-stream hot +7.7%; over n=2 on the same checkpoint, code +12.7%. Costs: high-entropy
   prose −6% and the 6-stream cold burst −6.5% vs n=2; KV pool −0.96% vs n=2.
5. **Context cap 344,064 → 378,528** (8 Dec): boot-verified only (KV pool 1,642,811 tok, `/v1/models` confirms);
   not re-benchmarked.

**Answer quality:** 67/75 (tc 13 · if 14 · so 15 · de 12 · rm 13) measured 4 Dec 2026 at MTP n=2 on the earlier
checkpoint revision. That is slightly below the [sibling Flash-Next recipe](https://github.com/todiadiyatmo/rtx-3090-vllm-recipe-qwen-flash-next)
(Qwen3.8-Flash-Next) on the same rig (68–70/75): Qwen4's wins on this
rig are decode speed and KV pool size, not answer quality.

## Known failure modes

- **Adding a chat template.** The Qwen4 native renderer rejects any Jinja template: every chat completion fails
  with HTTP 400 (`VLLMValidationError: Qwen4 native chat encoding does not accept a Jinja chat template`). The
  recipe has no template flag on purpose.
- **Retention without the matching block size.** `--prefix-cache-retention-interval` must stay 2 × the attention
  block size: 640 with P1 (block 320), 2176 without (block 1088). The boot log prints the block size.
- **KV pin too high.** The pool is set by `--kv-cache-memory-bytes`, not by free VRAM; raising the pin shrinks
  headroom 1:1 and a too-high pin OOMs at boot or under load. Gate used on this rig: ≥ 800 MiB free per GPU under
  load (11 GB pin leaves 1,318 MiB minimum).
- **Incomplete or mismatched checkpoint.** The container is offline (`HF_HUB_OFFLINE=1`): a partial download is
  not repaired at boot. A pre-`aeea6b31` revision boots but lacks the refreshed MTP head (lower acceptance).
- **MTP n=5…8.** Unreachable on this architecture family: a QSA ring assert caps `num_speculative_tokens`
  (upstream issue [#54552](https://github.com/vllm-project/vllm/issues/54552)). n=3 is the practical ceiling here.
- **Non-FP8 checkpoints on Ampere.** NVFP4 variants of this model family OOM during the Marlin weight repack on
  `sm_86` (proven on the [sibling Flash-Next recipe](https://github.com/todiadiyatmo/rtx-3090-vllm-recipe-qwen-flash-next));
  use the official FP8 checkpoint.
- **No P2P-capable driver.** Keep `NCCL_P2P_DISABLE=0` only with a driver that supports P2P; otherwise set it to
  `1` (slower multi-GPU communication).
- **Overlay checksum drift.** The four mounted files replace image files; after an engine update the mounts may
  shadow different content. Re-run the SHA256 verification and the boot-log checks after any image change.