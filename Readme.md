# Qwen4-35B-A3B-FP8 on 4× RTX 3090

**One base Compose file plus three overlays** (Speedy K4, omp-v3 MTP, Cyber); see the [recipe table](#recipe). [Build and verify the head](docs/heads.md) before selecting its overlay. See [custom patches and overlays](#custom-patches-and-overlays) for the changes to vLLM.

The charts show ThinkingCap FP8 with Speedy K4. **C8 means chunked prefill with an 8,192-token budget per scheduler step, not concurrency 8.** Up to **6 sequences** share that budget. An individual prefill chunk can be smaller.

![Qwen4-35B-A3B-FP8 on 4× RTX 3090: config, hardware and results](docs/img/summary.svg)

Recipes for running **Qwen4-35B-A3B** (35B MoE, hybrid attention with a sparse QSA indexer and GDN linear-attention
layers, MTP draft head, vision) on four 24 GiB Ampere GPUs such as the **NVIDIA RTX 3090**, with vLLM:
tensor + expert parallel (TP4 × EP), FP8 KV cache with a fixed per-GPU pin, original Qwen MTP (K3) or Speedy M2 (K4), and the engram/PLE table pinned in host RAM.

The engine digest, checkpoint revisions and five overlay files are pinned. It is not a claim
that every engine version or every Ampere GPU can run this model.

## System requirements

| | vLLM recipe |
|---|---|
| GPUs | 4× 24 GiB Ampere or newer (reference: 4× RTX 3090 @ 200 W, PCIe, no NVLink) |
| Host RAM | **≥ 64 GiB** (peak ~58 GB with the engram/PLE table pinned in RAM) |
| Disk (NVMe) | ~60 GB per checkpoint + ~26 GB image + compile caches |
| Software | Docker Engine, Compose v2, NVIDIA Container Toolkit, driver for the CUDA 13.2 image, `hf` CLI (`pip install -U "huggingface_hub[cli]"`) |
| Optional | GPU P2P via a patched driver; without one set `NCCL_P2P_DISABLE=1` in `.env` ([details](docs/vllm.md#gpu-to-gpu-transfers-p2p)) |

## omp-v3 K3 throughput

21 Dec 2026 · [omp-v3 profile](recipe/omp-v3/README.md) (Qwen FP8 + omp-v3 LoRA merged + matched MTP head, KV FP8, 8 GB pin, 8,192 tokens per step), same server with K4 and K3. Decode tok/s per stream (aggregate), median of 3 runs, 800 output tokens, temperature 0, `reasoning_effort: low`, `ignore_eos`. C = concurrent streams. Acceptance = accepted / drafted tokens, mean tokens per verification step.

| Cell | K4 | K3 | K3 vs K4 | Acceptance K4 | Acceptance K3 |
|---|---:|---:|---:|---|---|
| C1 prose | 185.2 | **197.4** | +6.6% | 35.5% · 2.42 | 44.2% · 2.33 |
| C1 code | **236.6** | 229.5 | −3.0% | 51.9% · 3.08 | 58.2% · 2.75 |
| C4 prose | 123.9 (495.4) | **142.7 (570.8)** | +15.2% | 34.8% · 2.39 | 45.1% · 2.35 |
| C4 code | 157.8 (631.2) | **161.2 (644.7)** | +2.2% | 50.0% · 3.00 | 59.3% · 2.78 |
| C6 prose | 110.3 (662.1) | **122.0 (732.2)** | +10.6% | 35.6% · 2.42 | 45.6% · 2.37 |
| C6 code | 137.0 (821.9) | **148.1 (888.4)** | +8.1% | 50.4% · 3.02 | 62.1% · 2.86 |

KV pool 1,184,213 (K4) vs 1,194,634 tokens (K3). Decode differences below ±11% are within the run-to-run noise of this rig; K3 is the shipped choice because it wins the parallel cells and keeps the larger pool. The same K3 server with upstream fixes [#75342](https://github.com/vllm-project/vllm/pull/75342), [#75415](https://github.com/vllm-project/vllm/pull/75415) and [#71075](https://github.com/vllm-project/vllm/pull/71075) ported on top measured within −3.5…+8.4% of these K3 numbers, so they are not shipped as overlays.

## ThinkingCap FP8 · Speedy K4 throughput

![Speedy K4 on 4× RTX 3090: 8,192 tokens per step, up to 6 sequences. Single-stream cold prefill and decode at 10K, 50K and 100K, plus a separate live sample.](docs/img/baseline-tps.svg)

15 Dec 2026 · One cold request per prompt length, 512 output tokens each. The separate live sample covers 24 completed requests including deployment checks. It uses server-side phase times and excludes cached prompt tokens. [Configuration and measurement limits](docs/gdn.md).

## Historical baseline · Qwen K3

Measured on the reference rig in one session (7 Dec 2026, v1.0.0: `qwen4` image + O2/P1 overlays, official Qwen checkpoint): MTP n=3, both overlays on, max-model-len 344,064
(the released file ships 378,528 — boot-verified, not re-benchmarked), sampler 1.0 / 0.95 / 20 / 0,
4× RTX 3090 @ 200 W, [club-3090](https://github.com/noonghunna/club-3090) harness.

| Metric | Value |
|---|---:|
| Decode prose / code, solo (tok/s) | 193.9 / **260.5** |
| Decode at 10K / 100K context (tok/s) | 262.9 / 248.7 |
| Cold prefill 10K / 100K (tok/s) | 6,444 / 5,917 |
| Six concurrent streams, hot / cold (tok/s, aggregate) | 779.3 / 313.0 |
| Time to first token, short prompt (ms) | 71 / 74 |
| KV cache in VRAM | **1,633,024 tok · FP8** (1,642,811 at the released 378,528 cap) |
| MTP acceptance, tool calls (mean tokens/step, ceiling 4.0) | 3.65 |
| Tool-call correctness | 60/60 streaming requests |
| Boot to healthy | ~2.3 min |

**FP8 KV on Ampere.** The attention KV is stored as FP8 e4m3, about half the bytes per token of FP16. Ampere has
no native FP8 math, so the kernel decodes the bytes to BF16 inside attention; quality measured on par with BF16 KV.
The pool size is set by an explicit per-GPU pin (`--kv-cache-memory-bytes`), not by a utilization fraction: 11 GB
per GPU buys ~1.64M tokens while leaving ~1.3 GiB VRAM headroom per card.

**Why MTP n=3 and this checkpoint revision.** The pinned revision `aeea6b31` ("MTP 1207") refreshes the MTP head;
its conditional acceptance at the third draft position reaches 70–95%, which is what makes a third draft token pay
for itself: decode code +12.7% and deep-context decode +19.7…+24.5% over n=2, for a KV pool cost of 0.96%.

## Recipe

All profiles use nightly `5abeebdb`, TP4 × EP, KV FP8, vision and native Qwen4 encoding (no Jinja). [Setup and run](docs/setup-and-run.md).

[`qwen4-35b-a3b-fp8-tp4-base.yml`](recipe/qwen4-35b-a3b-fp8-tp4-base.yml) holds the image, GPUs, overlay mounts, environment, port and health check, and runs Qwen 1207 K3 from `MODEL_DIR`. An overlay is a second `-f` file on top of it that replaces only the model mount and the `command`:

```bash
dc=(docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml)
"${dc[@]}" up -d vllm                                                   # base: Qwen 1207 K3
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml up -d vllm        # or one overlay
```

| Compose | Model directory (`.env`) | MTP | KV per GPU | Tokens per step (`--max-num-batched-tokens`) | Max concurrency (`--max-num-seqs`) |
|---|---|---:|---:|---:|---:|
| [base](recipe/qwen4-35b-a3b-fp8-tp4-base.yml) | `MODEL_DIR`: Qwen, Swift or ThinkingCap + 1207 head | K3 | 11 GB | 1,024 | 6 |
| [+ speedy](recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml) · [C8](docs/gdn.md) | `SPEEDY_DIR`: [backbone + Speedy M2 head](docs/heads.md) | K4 | 8 GB | **8,192** | **6** |
| [+ omp-v3-mtp](recipe/qwen4-35b-a3b-fp8-tp4-omp-v3-mtp.yml) · C8 | `OMP_V3_DIR`: [omp-v3 LoRA merge + matched head](recipe/omp-v3/README.md) | K3 | 8 GB | **8,192** | **6** |
| [+ cyber](recipe/qwen4-35b-a3b-fp8-tp4-cyber.yml) | `CYBER_DIR`: Cyber FP8 snapshot | K3 | 11 GB | 1,024 | 6 |

Run one profile at a time; all share the project name `qwen4-35b-a3b-fp8-tp4`, so `down` works with any of the file sets. Pinned checkpoints:

| Checkpoint | Revision | Notes |
|---|---|---|
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `aeea6b31` | Official, "MTP 1207" head |
| [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | `c9ab7645` | Swift fine-tune; 28 of 33 shards byte-identical to Qwen FP8; MTP head = Qwen 1207 |
| [`sergiogmn/Qwen4-35B-A3B-Cyber-FP8`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-FP8) | `802a9466` | Cyber fine-tune; MTP head = Qwen 1207 |
| [`bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8) | `df738b74` | ThinkingCap fine-tune; replace the bundled older head with Qwen 1207 or Speedy M2 |

Changing K alone does not swap weights. All eight combinations passed a tensor-schema check, not eight server benchmarks. See [GDN measurements](docs/gdn.md) for the scope of the GPU tests.

## Custom patches and overlays

The base file mounts these **five files** (every overlay inherits them) read-only over nightly `5abeebdb`. The links point to the exact files shipped here. Verify them against [SHA256SUMS](recipe/overlay/SHA256SUMS) before starting the server.

| Overlay file | Source | What changes |
|---|---|---|
| [QSA · `qsa.py`](recipe/overlay/vllm/models/qwen4_exp/common/qsa.py) | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Packs QSA and GDN cache pages to reduce padding. |
| [NVIDIA model · `model.py`](recipe/overlay/vllm/models/qwen4_exp/nvidia/model.py) | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Uses the packed cache layout on NVIDIA GPUs; the two files reduce the attention block size from 1,088 to 320. |
| [Qwen4 parser · `qwen4.py`](recipe/overlay/vllm/parser/qwen4.py) | [#73349](https://github.com/vllm-project/vllm/pull/73349) + [#71944](https://github.com/vllm-project/vllm/pull/71944) + [#74816](https://github.com/vllm-project/vllm/pull/74816) | Preserves literal `</function>` text, CRLF line endings and inline `<parameter=` text in tool arguments. |
| [Parser helpers · `qwen3.py`](recipe/overlay/vllm/parser/qwen3.py) | [#71944](https://github.com/vllm-project/vllm/pull/71944) + [#74816](https://github.com/vllm-project/vllm/pull/74816) | Supplies the argument parsing helpers used by Qwen4. |
| [Qwen4 renderer · `qwen4.py`](recipe/overlay/vllm/renderers/qwen4.py) | [#73730](https://github.com/vllm-project/vllm/pull/73730) | Expands `tool_reference` blocks before native encoding. |
FlashInfer GDN prefill on Ampere ([#63284](https://github.com/vllm-project/vllm/pull/63284)) is upstream in this nightly, so the two GDN overlay files and the local `VLLM_EXPERIMENTAL_GDN_SM86_CP` opt-in of the previous release are gone. See [GDN notes](docs/gdn.md) and [overlay verification](recipe/overlay/README.md).

## Documentation

- [docs/setup-and-run.md](docs/setup-and-run.md): download, configure, start, verify and stop; test harness.
- [docs/vllm.md](docs/vllm.md): vLLM configuration and why each setting is there, the five overlays, measured
  results, known failure modes.

## Changelog

Version names point at the engine build the recipe was made with.

- **Unreleased — 22 Dec 2026 (layout).** Compose split into one base file and three overlays: `qwen4-35b-a3b-fp8-tp4-base.yml` (Qwen 1207 K3, replaces `yml-qwen4-35b-a3b-fp8-tp4.yml`) plus `-speedy.yml` (replaces `speedy-k4.yml`), `-omp-v3-mtp.yml` (replaces `omp-v3-k3.yml`) and the new `-cyber.yml`. Settings per profile are unchanged; each overlay reads its own model directory variable (`SPEEDY_DIR`, `OMP_V3_DIR`, `CYBER_DIR`). The Speedy file no longer publishes a fixed test port. Only `config` was checked for the new layout; the Cyber profile was last served on `b9409713`.

- **Unreleased — 22 Dec 2026.** Engine moved to vLLM nightly `5abeebdb` (digest-pinned; it includes [#63284](https://github.com/vllm-project/vllm/pull/63284), [#75342](https://github.com/vllm-project/vllm/pull/75342), [#75415](https://github.com/vllm-project/vllm/pull/75415) and [#71075](https://github.com/vllm-project/vllm/pull/71075)). Overlays seven → five: the two GDN files and the SM86 CP opt-in are dropped; #72130, #73349, #71944 and #73730 are re-ported onto `5abeebdb`, and the parser now also carries [#74816](https://github.com/vllm-project/vllm/pull/74816) (inline `<parameter=` text in arguments). Checked with the omp-v3 K3 profile: KV pool 1,194,634 tokens (unchanged), decode and cold prefill within run-to-run noise of `b9409713`, tool calls, the parser edge cases (`</function>`, CRLF, inline tags) and vision pass. The Qwen 1207 K3 and Speedy K4 files were updated the same way but not re-booted on `5abeebdb`; the throughput charts and tables are from `b9409713`.

- **Unreleased — 21 Dec 2026.** New omp-v3 K3 profile: [build script](recipe/omp-v3/build.py) merges the omp-v3 LoRA (250 BF16 tensors) into Qwen FP8 and attaches its matched MTP head as FP8, with a checksum manifest; the omp-v3 Compose file runs it with KV FP8, an 8 GB pin, 8,192 tokens per step and K3. K3 vs K4 throughput on this checkpoint added above. Compose files no longer carry comments; each setting is explained in [docs/vllm.md](docs/vllm.md).

- **Unreleased — 15 Dec 2026.** ThinkingCap, two MTP choices, a cross-backbone head graft utility and FlashInfer GDN overlays. Speedy K4 now uses C8; the explicit CP branch remains experimental.
  Prefix-cache retention `0` → `None` (dense) in both Compose files: branched follow-ups from a long prefix no longer recompute the prompt; KV pool and decode unchanged (tested 19 Dec 2026 on ThinkingCap + Speedy K4).

- **v1.1.0 — 12 Dec 2026.** Engine moved to vLLM nightly `b9409713` (digest-pinned). One yml for three
  checkpoints (Qwen FP8, Swift FP8, Cyber FP8). Overlays now five files: #72130 (kept), #73349, #71944, #73730;
  O2 dropped (upstream). Prefix-cache retention 0 + shared-prefix checkpoints (the nightly rejects a periodic
  interval for hybrid models). No new benchmark numbers; the tables above are from v1.0.0.
- **v1.0.0 — 10 Dec 2026.** First release. Matches the configuration the author runs in daily use on the
  reference rig: image `vllm/vllm-openai:qwen4` (upstream `f247de72`, digest-pinned) with the O2 and P1 overlays, checkpoint
  `Qwen/Qwen4-35B-A3B-FP8` rev `aeea6b31` (MTP 1207), MTP n=3, max-model-len 378,528, KV pin 11 GB per GPU.

## Acknowledgements

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): the original model.
- [vLLM](https://github.com/vllm-project/vllm) and the authors of the upstream PRs the overlays port:
  [#71906](https://github.com/vllm-project/vllm/pull/71906),
  [#72079](https://github.com/vllm-project/vllm/pull/72079),
  [#72080](https://github.com/vllm-project/vllm/pull/72080),
  [#72130](https://github.com/vllm-project/vllm/pull/72130),
  [#73349](https://github.com/vllm-project/vllm/pull/73349),
  [#71944](https://github.com/vllm-project/vllm/pull/71944),
  [#73730](https://github.com/vllm-project/vllm/pull/73730).
- [ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) and
  [sergiogmn](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-FP8): the fine-tuned checkpoints.
- [noonghunna/club-3090](https://github.com/noonghunna/club-3090): community recipes and the benchmark harness.
- **todiadiyatmo / Tonjoo**: integration, benchmarking, validation on four RTX 3090s.

## License

This repository is **MIT** (see [`LICENSE`](LICENSE)). The five files under `recipe/overlay/` are modified copies
of vLLM source and stay under **Apache License 2.0** (full text:
[`recipe/overlay/LICENSE`](recipe/overlay/LICENSE)) with their upstream SPDX headers. Model weights (Apache
License 2.0, per the checkpoint's own `LICENSE`) and the `vllm/vllm-openai` image (Apache License 2.0) are not
distributed here.
