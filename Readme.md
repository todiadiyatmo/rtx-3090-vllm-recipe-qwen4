# Qwen4-35B-A3B-FP8 on 4× RTX 3090

![Qwen4-35B-A3B-FP8 on 4× RTX 3090: config, hardware and throughput](docs/img/summary.svg)

Ready-to-run Docker Compose recipes for **Qwen4-35B-A3B-FP8** (35B MoE, hybrid QSA + GDN attention, MTP draft head, vision) on four 24 GiB Ampere GPUs (**4× RTX 3090**, PCIe, no NVLink) using vLLM `nightly 5abeebdb`, TP4 × EP, FP8 KV cache, and the engram/PLE table pinned in host RAM.

- **Recommended profile:** `+ dflash-offload` (DFlash K5 drafter and 32 GiB of KV offload in host RAM). **1,020 tok/s** aggregate on code at C=6, **1.24M** FP8 KV tokens on the GPUs, and no lost context with six 130K-token sessions.
- **Less host RAM:** `+ omp-v3-mtp` runs the same model with MTP K3 and no KV offload.
- **Reproducible by default:** engine digest, Hugging Face checkpoint revisions, and all five vLLM overlay files are pinned with checksums.

## Recipe

One base Compose file ([`qwen4-35b-a3b-fp8-tp4-base.yml`](recipe/qwen4-35b-a3b-fp8-tp4-base.yml)) plus five profile overlays. Every profile uses nightly `5abeebdb`, TP4 × EP, FP8 KV cache, vision, and native Qwen4 encoding (no Jinja). See [docs/setup-and-run.md](docs/setup-and-run.md) for `.env` setup and model downloads.

```bash
dc=(docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml)

# Recommended: omp-v3 + DFlash K5 + 32 GiB KV offload
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-dflash-offload.yml up -d vllm

# Other profiles (run one at a time)
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-omp-v3-mtp.yml up -d vllm     # omp-v3 + matched MTP K3
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-dflash.yml up -d vllm         # omp-v3 + DFlash K5, no offload
"${dc[@]}" up -d vllm                                                   # base: Qwen 1207 K3
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml up -d vllm        # Speedy M2 K4
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-cyber.yml up -d vllm         # Cyber FP8 K3
```

| Profile | Model directory (`.env`) | Draft | KV pin / GPU | Budget (`--max-num-batched-tokens`) | Max seqs |
|---|---|---:|---:|---:|---:|
| [**`+ dflash-offload`**](recipe/qwen4-35b-a3b-fp8-tp4-dflash-offload.yml) *(recommended)* | `OMP_V3_DIR` and `DFLASH_DIR` | DFlash K5 | 8 GB + 32 GiB host RAM | **8,192** | **6** |
| [`+ omp-v3-mtp`](recipe/qwen4-35b-a3b-fp8-tp4-omp-v3-mtp.yml) | `OMP_V3_DIR` ([build guide](recipe/omp-v3/README.md)) | K3 | 8 GB | **8,192** | **6** |
| [`+ dflash`](recipe/qwen4-35b-a3b-fp8-tp4-dflash.yml) | `OMP_V3_DIR` and `DFLASH_DIR` | DFlash K5 | 8 GB | **8,192** | **6** |
| [`base`](recipe/qwen4-35b-a3b-fp8-tp4-base.yml) | `MODEL_DIR` (Qwen, Swift, or ThinkingCap + 1207 head) | K3 | 11 GB | 1,024 | 6 |
| [`+ speedy`](recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml) | `SPEEDY_DIR` ([head graft guide](docs/heads.md)) | K4 | 8 GB | **8,192** | **6** |
| [`+ cyber`](recipe/qwen4-35b-a3b-fp8-tp4-cyber.yml) | `CYBER_DIR` (Cyber FP8 snapshot) | K3 | 11 GB | 1,024 | 6 |

All profiles share the Compose project name `qwen4-35b-a3b-fp8-tp4`, so `down` works with any file set. `8,192` is the chunked-prefill token budget per scheduler step shared across up to 6 concurrent sequences (not concurrency 8).

### Pinned checkpoints

| Checkpoint | Revision | Notes |
|---|---|---|
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `aeea6b31` | Official base checkpoint ("MTP 1207" head); input for `omp-v3` |
| [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | `c9ab7645` | Swift fine-tune (uses Qwen 1207 MTP head) |
| [`sergiogmn/Qwen4-35B-A3B-Cyber-FP8`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-FP8) | `802a9466` | Cyber fine-tune (uses Qwen 1207 MTP head) |
| [`bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8) | `df738b74` | ThinkingCap fine-tune; graft Qwen 1207 or Speedy M2 head ([docs/heads.md](docs/heads.md)) |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `162f0a55` | DFlash drafter for `+ dflash-offload` and `+ dflash` (790 MB, Apache-2.0) |

## Throughput (`omp-v3` · MTP K3)

Measured on 4× RTX 3090 @ 200 W (PCIe P2P, FP8 KV, 8 GB/GPU pin → **1,194,634** KV tokens, max context **378,528**, 8,192 tokens/step). Decode: median of 3 runs, 800 output tokens, temperature 0, `reasoning_effort: low`, `ignore_eos`. `C` = concurrent streams.

| Cell | K4 per stream (agg) | **K3 per stream (agg)** | K3 vs K4 | Acceptance K3 |
|---|---:|---:|---:|---|
| C1 prose | 185.2 | **197.4** | +6.6% | 44.2% · 2.33× |
| C1 code | 236.6 | **229.5** | −3.0% | 58.2% · 2.75× |
| C4 prose | 123.9 (495.4) | **142.7 (570.8)** | +15.2% | 45.1% · 2.35× |
| C4 code | 157.8 (631.2) | **161.2 (644.7)** | +2.2% | 59.3% · 2.78× |
| C6 prose | 110.3 (662.1) | **122.0 (732.2)** | +10.6% | 45.6% · 2.37× |
| C6 code | 137.0 (821.9) | **148.1 (888.4)** | +8.1% | 62.1% · 2.86× |

On `nightly 5abeebdb` (same `omp-v3` K3 profile):
- **Single-stream decode:** `230.6 tok/s` code, `194.1 tok/s` prose, short-prompt TTFT `53–61 ms`.
- **Cold prefill (FlashInfer GDN):** `8,483 tok/s` @ 31K · `7,213 tok/s` @ 177K · `6,258 tok/s` @ 366K.
- **FP8 KV on Ampere:** attention KV is stored as FP8 e4m3 (decoded to BF16 inside attention) and sized via an explicit per-GPU pin (`--kv-cache-memory-bytes`), leaving ~2.9 GiB VRAM headroom per card under load.

## DFlash and KV offload

`+ dflash-offload` runs the `omp-v3` model with a DFlash drafter and copies KV cache blocks to host RAM. Download the drafter, then start the profile:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/Qwen4-35B-A3B-Dflash2
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-dflash-offload.yml up -d vllm
```

| Variable | Default | Meaning |
|---|---|---|
| `DFLASH_DIR` | `./models/Qwen4-35B-A3B-Dflash2` | Drafter |
| `DFLASH_TOKENS` | `5` | Draft length |
| `KV_OFFLOAD_GIB` | `32` | Host RAM for the KV cache, `+ dflash-offload` only |

Per-stream tok/s, code / prose, all measured on the same night with the settings above:

| | MTP K3 | DFlash K5 | **DFlash K5 + offload** |
|---|---:|---:|---:|
| C1 | 217.0 / 184.0 | 309.6 / 196.7 | **280.7 / 206.2** |
| C4 | 166.3 / 133.9 | 206.8 / 143.4 | **200.6 / 142.3** |
| C6 | 138.7 / 115.1 | 178.8 / 125.6 | **170.0 / 122.0** |
| GPU KV tokens (FP8) | 1,194,634 | 1,238,465 | 1,238,465 |
| Tool-call cases passed | 39 of 40 | 40 of 40 | 40 of 40 |

Long sessions, with and without offload:

| | DFlash K5 | **DFlash K5 + offload** |
|---|---:|---:|
| Six growing 130K-token sessions: contexts lost | 21 of 30 | **0 of 30** |
| Time to first token there, median / longest | 24.5 s / 83.9 s | **1.2 s / 1.9 s** |
| Fourteen 111K-token sessions in turn: revisits served from cache | 2 of 17 | **7 of 17** |

- **Use `+ dflash` without offload for short contexts only.** The two profiles also differ in `--prefix-cache-retention-interval` (`0` with offload, `None` without), so not all of the gain has to come from the offload.
- **The offload copies what the GPUs hold, it does not add to it.** Past about 1.4M tokens of open sessions, the oldest ones are computed again (about 15 s for 111K tokens). Raise `KV_OFFLOAD_GIB` if you have the RAM.
- **Prefix cache hits are coarser than with MTP.** DFlash does not work with `--prefix-match-unit 64`, so hits end at cache block boundaries.
- **The drafter's own KV cache stays BF16** (`--kv-cache-dtype-skip-layers sliding_window`). Its FP8 kernel does not compile on Ampere.
- **[`recipe/dflash/config.json`](recipe/dflash/config.json) replaces the drafter's config.** It adds `aux_hidden_state`, which this checkpoint needs.

## System requirements

| Requirement | Details |
|---|---|
| GPUs | 4× 24 GiB Ampere or newer (reference: 4× RTX 3090 @ 200 W, PCIe, no NVLink) |
| Host RAM | **≥ 64 GiB** (~58 GB peak with the engram/PLE table pinned in RAM). **≥ 96 GiB** for `+ dflash-offload` |
| Disk (NVMe) | ~60 GB per checkpoint + ~26 GB container image + compile cache |
| Software | Docker Engine, Compose v2, NVIDIA Container Toolkit, CUDA 13.2-compatible driver, `hf` CLI |
| Optional | GPU P2P via patched driver; without it set `NCCL_P2P_DISABLE=1` in `.env` ([details](docs/vllm.md#gpu-to-gpu-transfers-p2p)) |

## Custom overlays (5 files)

The base Compose file mounts five read-only files over `vllm/vllm-openai:nightly-5abeebdb` (FlashInfer GDN Ampere support [#63284](https://github.com/vllm-project/vllm/pull/63284) is already upstream). Verify against [`SHA256SUMS`](recipe/overlay/SHA256SUMS) before starting.

| Overlay file | Upstream PR | Purpose |
|---|---|---|
| [`common/qsa.py`](recipe/overlay/vllm/models/qwen4_exp/common/qsa.py) | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Packs QSA and GDN cache pages to reduce padding. |
| [`nvidia/model.py`](recipe/overlay/vllm/models/qwen4_exp/nvidia/model.py) | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Enables packed hybrid cache layout on NVIDIA GPUs (block size 1,088 → 320). |
| [`parser/qwen4.py`](recipe/overlay/vllm/parser/qwen4.py) | [#73349](https://github.com/vllm-project/vllm/pull/73349) · [#71944](https://github.com/vllm-project/vllm/pull/71944) · [#74816](https://github.com/vllm-project/vllm/pull/74816) | Preserves literal `</function>`, CRLF line endings, and inline `<parameter=` text in tool arguments. |
| [`parser/qwen3.py`](recipe/overlay/vllm/parser/qwen3.py) | [#71944](https://github.com/vllm-project/vllm/pull/71944) · [#74816](https://github.com/vllm-project/vllm/pull/74816) | Argument-parsing helpers used by the Qwen4 tool parser. |
| [`renderers/qwen4.py`](recipe/overlay/vllm/renderers/qwen4.py) | [#73730](https://github.com/vllm-project/vllm/pull/73730) | Expands `tool_reference` blocks before native Qwen4 encoding. |

## Documentation

- [`docs/setup-and-run.md`](docs/setup-and-run.md) — download checkpoints, configure `.env`, start, verify, and stop.
- [`docs/vllm.md`](docs/vllm.md) — vLLM flag rationale, overlay details, and known failure modes.
- [`docs/heads.md`](docs/heads.md) — cross-backbone MTP head grafting and checksum verification.
- [`docs/gdn.md`](docs/gdn.md) — FlashInfer GDN behavior and scope of GPU measurements.
- [`recipe/omp-v3/README.md`](recipe/omp-v3/README.md) — merging the `omp-v3` LoRA and matched FP8 MTP head.

## Acknowledgements

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) for the base model.
- [vLLM](https://github.com/vllm-project/vllm) and the authors of upstream PRs [#63284](https://github.com/vllm-project/vllm/pull/63284), [#71944](https://github.com/vllm-project/vllm/pull/71944), [#72130](https://github.com/vllm-project/vllm/pull/72130), [#73349](https://github.com/vllm-project/vllm/pull/73349), [#73730](https://github.com/vllm-project/vllm/pull/73730), [#74816](https://github.com/vllm-project/vllm/pull/74816).
- [ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8), [sergiogmn](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-FP8), and [bottlecapai](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8) for the fine-tuned checkpoints.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for the DFlash drafter.
- [noonghunna/club-3090](https://github.com/noonghunna/club-3090) for community recipes and benchmark harness inspiration.
- **todiadiyatmo / Tonjoo** — integration, benchmarking, and validation on 4× RTX 3090.

## License

MIT ([`LICENSE`](LICENSE)). The five files under `recipe/overlay/` are modified copies of vLLM source and remain under **Apache License 2.0** ([`recipe/overlay/LICENSE`](recipe/overlay/LICENSE)). Model weights and the `vllm/vllm-openai` image are not distributed here.
