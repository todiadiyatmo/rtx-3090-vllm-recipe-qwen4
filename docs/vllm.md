# vLLM recipe: configuration and notes

Applies to [`recipe/qwen4-35b-a3b-fp8-tp4-base.yml`](../recipe/qwen4-35b-a3b-fp8-tp4-base.yml) (Qwen 1207 K3 for the official
Qwen4-35B-A3B-FP8, Swift and ThinkingCap with the 1207 head) and the Cyber overlay, which uses the same settings. The Speedy and DFlash overlays change only the values noted in the [recipe table](../Readme.md#recipe). See [head selection](heads.md) for ThinkingCap preparation or Speedy K4. How to start it: [setup-and-run.md](setup-and-run.md).

## Engine and topology

vLLM runs from the nightly **`vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0`**, digest
`sha256:4e7e3f07a5375eec055616e994157291656b5f87bbd008ad6d7c248901db4086` (pinned in `.env.example` and as the
Compose default). It reports `0.36.0rc1.dev481+g5abeebdb5`, PyTorch 2.14.0+cu132, FlashInfer 0.7.7, Python 3.14,
and ships `sm_86` kernels. Six files from [`recipe/overlay/`](../recipe/overlay/) are mounted over it (see [Patches](#patches)).
The digest is the identity: if you move the engine, re-pin and re-read [Patches](#patches).

**Why TP4 × EP and PP1?** The FP8 checkpoint loads at ~10.11 GiB per GPU under TP4, leaving ~11 GB per 24 GiB card
for the KV pin. Pipeline parallelism would halve the KV pool and add stage bubbles without buying memory this
topology lacks; expert parallel keeps the MoE layers sharded across all four cards.

**Checkpoints:** `ukisai/Swift-Qwen4-35B-A3B-FP8` @ `c9ab7645` and `sergiogmn/Qwen4-35B-A3B-Cyber-FP8` @ `802a9466`
use Qwen's FP8 layout, `config.json`, `.py` files and the same MTP 1207 head, so they run with identical settings.
Reference: `Qwen/Qwen4-35B-A3B-FP8` revision `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` (the
"MTP 1207" revision). Its MTP head has a conditional acceptance of 70–95% at draft position 3 — the reason this recipe runs `n=3`.

## Configuration

| Setting | Value | Notes |
|---|---|---|
| Engine | vLLM nightly `5abeebdb` @ digest + 6 overlay files | Overlays see [Patches](#patches) |
| Parallelism | TP=4, PP=1, expert parallel | `--tensor-parallel-size 4 --pipeline-parallel-size 1 --enable-expert-parallel` |
| Weights / activations | FP8 checkpoint, BF16 activations | `--dtype bfloat16` |
| Engram / PLE table | host RAM, pinned | `--engram-config={"cpu_offload": true}`; host peaks near 58 GB |
| KV cache | FP8 e4m3, fixed per-GPU pin | `--kv-cache-dtype fp8_e4m3` + `--kv-cache-memory-bytes 11000000000`; pool 1,633,024 tok at n=3 (1,642,811 at the released cap). Ampere has no native FP8 math; the kernel decodes bytes to BF16 inside attention |
| Context limit | 378,528 | `--max-model-len 378528`; native ceiling is 1,048,576. One full-length context uses ~1/4.34 of the pool; six concurrent sessions fit at ~262K each |
| Concurrency | 6 sequences | `--max-num-seqs 6` |
| Prefill batch budget | 1,024 tokens | `--max-num-batched-tokens 1024`, chunked prefill on |
| Prefix caching | on | `--enable-prefix-caching --prefix-match-unit 64`, `--prefix-cache-retention-interval None` (dense) + `--enable-mamba-shared-prefix-checkpoint` (the nightly rejects a periodic interval > 0 for hybrid Mamba models; `0` = sparse, see known failure modes) |
| Speculative decoding | MTP, 3 draft tokens, shared index | `--speculative-config={"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}` |
| CUDA graphs | FULL_AND_PIECEWISE + prefill capture sizes to 512 | `prefill_cudagraph_capture_token_sizes` up to 512 made cold prefill 35–45% faster for ~0.3 GiB more graph memory |
| Indexer workspace | 128 MiB | `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (the 512 MiB default does not fit the margin) |
| All-reduce / NCCL | NCCL, P2P allowed, 4 channels | `--disable-custom-all-reduce` (no NVLink), `NCCL_CUMEM_ENABLE=0`, `NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=SYS` |
| Allocator | expandable segments | both `PYTORCH_ALLOC_CONF` and `PYTORCH_CUDA_ALLOC_CONF` (PyTorch and vLLM read different names) |
| Chat template | **none** | The Qwen4 native chat encoder rejects Jinja templates; the checkpoint's built-in encoder is used. See [Known failure modes](#known-failure-modes) |
| Parsers | reasoning `qwen4`, tools `qwen4` | `--reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice`; reasoning returns in a separate field |
| Vision | on, bounded | `--limit-mm-per-prompt={"image":16}`, `--mm-processor-kwargs={"max_pixels":1048576}` |
| Remote code | `--trust-remote-code` | The checkpoint ships its own `.py` tokenizer/chat-encoder/processor files. Use only at a pinned revision whose `.py` files you reviewed. For the Swift and Cyber revisions listed here the `.py` files are byte-identical to the official Qwen ones |
| Container | `ipc: host`, `SYS_PTRACE`, `seccomp=unconfined`, `shm_size 16gb` | Needed by the engram/PLE offload CUDA IPC path (`pidfd_getfd`); use on a trusted host |
| Logging / restart | json-file 50 MB × 5, `restart: "no"` | Bounded logs; failures stay visible on first deployment |

### GPU-to-GPU transfers (P2P)

The reference rig uses a patched NVIDIA driver that lets the GPUs exchange data directly instead of through
system RAM. The `.env` defaults (`NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=SYS`) permit P2P but cannot add it to a
driver that lacks it: **without driver-level P2P set `NCCL_P2P_DISABLE=1`** — multi-GPU communication then goes
through system RAM and will be slower. TP4 all-reduce happens on every layer, so benchmark your own setup; do not
assume the reference speeds carry over.

## Patches

Six Python files from [`recipe/overlay/`](../recipe/overlay/) are bind-mounted read-only over the copies inside
the image (in-image root `/usr/local/lib/python3.14/dist-packages/`). No rebuild, no fork; the files keep their
upstream Apache-2.0 SPDX headers.

| Files | Upstream PRs (open at release time) | Effect |
|---|---|---|
| `models/qwen4_exp/common/qsa.py`, `models/qwen4_exp/nvidia/model.py` | [#72130](https://github.com/vllm-project/vllm/pull/72130) (closed unmerged, ported) | Packed QSA+GDN caches: block size 1088 → 320, KV pool +1.5%, cold prefill +5.5…+24.7% |
| `parser/qwen4.py`, `parser/qwen3.py` | [#73349](https://github.com/vllm-project/vllm/pull/73349), [#71944](https://github.com/vllm-project/vllm/pull/71944), [#74816](https://github.com/vllm-project/vllm/pull/74816) | Literal `</function>`, CRLF and inline `<parameter=` text inside tool-call arguments stay intact |
| `renderers/qwen4.py` | [#73730](https://github.com/vllm-project/vllm/pull/73730) | `tool_reference` blocks expanded before native encoding |
| `v1/core/single_type_kv_cache_manager.py` | [#75294](https://github.com/vllm-project/vllm/pull/75294) | KV offload and MTP no longer reuse a recurrent-state block before it is copied |

Notes:

- Drop each file once its PR lands in the build you run. The boot log prints the attention block size and the KV
  pool; check both after any change.
- Verify the mounts with `sha256sum -c` on the host and inside the container before trusting a benchmark
  (commands in [recipe/overlay/README.md](../recipe/overlay/README.md)).

## Known failure modes

- **Adding a chat template.** The Qwen4 native renderer rejects any Jinja template: every chat completion fails
  with HTTP 400 (`VLLMValidationError: Qwen4 native chat encoding does not accept a Jinja chat template`). The
  recipe has no template flag on purpose.
- **Periodic prefix-cache retention on the nightly.** `--prefix-cache-retention-interval` > 0 fails config
  validation for hybrid Mamba models on this nightly; use `None` (dense) with `--enable-mamba-shared-prefix-checkpoint`.
- **Sparse retention `0` misses on branched follow-ups.** With `--prefix-cache-retention-interval 0` the first
  follow-up that branches from a long prefix (sub-agent, edited history) sometimes recomputes the whole prompt.
  `None` keeps a checkpoint per block: on the reference rig (Speedy K4) every branched follow-up hit
  the cache (50K 0.09–0.13 s, 100K 0.15–0.18 s) with the KV pool unchanged (1,184,213 tokens) and decode unchanged.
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
- **Overlay checksum drift.** The six mounted files replace image files; after an engine update the mounts may
  shadow different content. Re-run the SHA256 verification and the boot-log checks after any image change.
