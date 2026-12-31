# Qwen4-35B-A3B-FP8 on 4× RTX 3090

![Qwen4-35B-A3B-FP8 on 4× RTX 3090: config, hardware and throughput](docs/img/summary.svg)

Ready-to-run Docker Compose recipes for **Qwen4-35B-A3B-FP8** (35B MoE, hybrid QSA + GDN attention, MTP draft head, vision) on four 24 GiB Ampere GPUs (**4× RTX 3090**, PCIe, no NVLink) using vLLM `nightly 5abeebdb`, TP4 × EP, and the engram/PLE table pinned in host RAM.

- **Recommended profile:** `+ speedy-offload` (ThinkingCap with a multilingual LoRA, Speedy MTP K4, BF16 KV cache and 40 GiB of KV offload in host RAM). In daily use as a coding agent MTP K4 decoded **238 tok/s** per stream and DFlash K5 155, although DFlash is faster in short benchmarks.
- **More KV room:** `+ speedy-offload-kvfp8` runs the same model with an FP8 KV cache, 1.18 instead of 0.65 million tokens on the GPUs ([speeds](#bf16-or-fp8-kv-cache)).
- **Most KV room:** `+ speedy-hisparse` (BF16) and `+ speedy-hisparse-kvfp8` (FP8) keep the KV cache in host RAM, up to **4.57 million tokens** ([details](#hisparse-with-a-bf16-or-fp8-kv-cache)).
- **Short code answers:** `+ dflash-offload` runs the same model with a DFlash K5 drafter.
- **Agnes 3.1 Flash:** `+ agnes` and `+ agnes-hisparse` serve this 48-layer Qwen4 model with the same image and overlays ([details](#agnes-31-flash)).
- **Less host RAM:** `+ speedy`, without KV offload.
- **Reproducible by default:** engine digest, Hugging Face checkpoint revisions, and all vLLM overlay files are pinned with checksums.

## Recipe

One base Compose file ([`qwen4-35b-a3b-fp8-tp4-base.yml`](recipe/qwen4-35b-a3b-fp8-tp4-base.yml)) plus ten profile overlays. Every profile uses nightly `5abeebdb` (`c389fd6fa` for the three HiSparse profiles), TP4 × EP, vision, and native Qwen4 encoding (no Jinja). See [docs/setup-and-run.md](docs/setup-and-run.md) for `.env` setup and model downloads.

```bash
dc=(docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml)

# Recommended: ThinkingCap + multilingual LoRA + Speedy K4 + 40 GiB KV offload
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-offload.yml up -d vllm

# Other profiles (run one at a time)
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-offload-kvfp8.yml up -d vllm # as above, FP8 KV cache, 24 GiB KV offload
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-hisparse.yml up -d vllm       # KV cache in host RAM, BF16
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-hisparse-kvfp8.yml up -d vllm # KV cache in host RAM, FP8
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-dflash-offload.yml up -d vllm # as recommended, DFlash K5, FP8 KV cache, 32 GiB KV offload
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-dflash.yml up -d vllm         # DFlash K5, no offload
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-agnes.yml up -d vllm          # Agnes 3.1 Flash + MTP K3
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-agnes-hisparse.yml up -d vllm # Agnes 3.1 Flash, KV cache in host RAM, BF16
"${dc[@]}" up -d vllm                                                   # base: Qwen 1207 K3
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml up -d vllm        # Speedy M2 K4
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-cyber.yml up -d vllm         # Cyber FP8 K3
```

| Profile | Model directory (`.env`) | Draft | KV pin / GPU | Budget (`--max-num-batched-tokens`) | Max seqs |
|---|---|---:|---:|---:|---:|
| [**`+ speedy-offload`**](recipe/qwen4-35b-a3b-fp8-tp4-speedy-offload.yml) *(recommended)* | `SPEEDY_DIR` ([build guide](recipe/speedy/README.md)) | K4 | 8 GB (BF16) + 40 GiB host RAM | **8,192** | **6** |
| [`+ speedy-offload-kvfp8`](recipe/qwen4-35b-a3b-fp8-tp4-speedy-offload-kvfp8.yml) | `SPEEDY_DIR` | K4 | 8 GB (FP8) + 24 GiB host RAM | **8,192** | **6** |
| [`+ speedy-hisparse`](recipe/qwen4-35b-a3b-fp8-tp4-speedy-hisparse.yml) | `SPEEDY_DIR` | K3 | 8 GB + 48 GiB host RAM (BF16) | **8,192** | **6** |
| [`+ speedy-hisparse-kvfp8`](recipe/qwen4-35b-a3b-fp8-tp4-speedy-hisparse-kvfp8.yml) | `SPEEDY_DIR` | K3 | 8 GB + 56 GiB host RAM (FP8) | **8,192** | **6** |
| [`+ dflash-offload`](recipe/qwen4-35b-a3b-fp8-tp4-dflash-offload.yml) | `SPEEDY_DIR` and `DFLASH_DIR` | DFlash K5 | 8 GB + 32 GiB host RAM | **8,192** | **6** |
| [`+ dflash`](recipe/qwen4-35b-a3b-fp8-tp4-dflash.yml) | `SPEEDY_DIR` and `DFLASH_DIR` | DFlash K5 | 8 GB | **8,192** | **6** |
| [`base`](recipe/qwen4-35b-a3b-fp8-tp4-base.yml) | `MODEL_DIR` (Qwen, Swift, or ThinkingCap + 1207 head) | K3 | 11 GB | 1,024 | 6 |
| [`+ speedy`](recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml) | `SPEEDY_DIR` ([head graft guide](docs/heads.md)) | K4 | 8 GB | **8,192** | **6** |
| [`+ cyber`](recipe/qwen4-35b-a3b-fp8-tp4-cyber.yml) | `CYBER_DIR` (Cyber FP8 snapshot) | K3 | 11 GB | 1,024 | 6 |
| [`+ agnes`](recipe/qwen4-35b-a3b-fp8-tp4-agnes.yml) | `AGNES_DIR` (Agnes 3.1 Flash FP8) | K3 | 8 GB | **8,192** | **6** |
| [`+ agnes-hisparse`](recipe/qwen4-35b-a3b-fp8-tp4-agnes-hisparse.yml) | `AGNES_DIR` | K3 | 5.5 GB + 48 GiB host RAM (BF16) | **8,192** | **6** |

All profiles share the Compose project name `qwen4-35b-a3b-fp8-tp4`, so `down` works with any file set. The KV cache is FP8, except in `+ speedy-offload`, `+ speedy-hisparse` and `+ agnes-hisparse`. `8,192` is the chunked-prefill token budget per scheduler step shared across up to 6 concurrent sequences (not concurrency 8).

### Pinned checkpoints

| Checkpoint | Revision | Notes |
|---|---|---|
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `aeea6b31` | Official base checkpoint ("MTP 1207" head) |
| [`ukisai/Swift-Qwen4-35B-A3B-FP8`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | `c9ab7645` | Swift fine-tune (uses Qwen 1207 MTP head) |
| [`sergiogmn/Qwen4-35B-A3B-Cyber-FP8`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-FP8) | `802a9466` | Cyber fine-tune (uses Qwen 1207 MTP head) |
| [`bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8) | `df738b74` | ThinkingCap fine-tune; graft Qwen 1207 or Speedy M2 head ([docs/heads.md](docs/heads.md)) |
| [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | `7aa8b663` | LoRA on the `lm_head`, merged by [`merge_lora.py`](recipe/speedy/README.md#multilingual-lora) (Apache-2.0) |
| [`todiadiyatmo/Agnes-3.1-Flash-FP8`](https://huggingface.co/todiadiyatmo/Agnes-3.1-Flash-FP8) | `main` | FP8 version of [`Agnes-AI/Agnes-3.1-Flash`](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) for `+ agnes` and `+ agnes-hisparse` (Apache-2.0) |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `162f0a55` | DFlash drafter for `+ dflash-offload` and `+ dflash` (790 MB, Apache-2.0) |

## Recommended profile

Build the checkpoint once with the [Speedy guide](recipe/speedy/README.md): ThinkingCap, the Speedy M2 head, then the [multilingual LoRA](recipe/speedy/README.md#multilingual-lora).

Measured on 4× RTX 3090 @ 225 W with `KV_OFFLOAD_GIB=40`, max context 378,528, 800 output tokens, temperature 0, `reasoning_effort: low`:

| | tok/s |
|---|---:|
| C1 code / prose, per stream | **259.6 / 187.9** |
| C4 code / prose, per stream | **183.8 / 136.5** |
| C6 code / prose, per stream | **169.4 / 122.4** |
| Decode with 57K / 116K tokens of context | 317 / 299 |
| New prompt of 57,361 tokens | 8,953 (6.4 s) |
| New prompt of 115,793 tokens | 8,500 (13.6 s) |

- **GPU KV cache:** 647,178 tokens in BF16. The least free GPU memory in the test was 2,797 MiB.
- **Power:** 225 W reads prompts 32 to 34% faster than 200 W.
- **`KV_OFFLOAD_GIB` defaults to `40` here.** `24` suits hosts with less RAM and is not tested.
- **The multilingual LoRA** keeps stray Chinese characters out of answers in other languages.
- **DFlash or MTP?** The 238 and 155 tok/s above come from the server logs of one day or less for each drafter, not from a controlled comparison. The draft tokens were accepted 54% of the time with MTP K4 and 18% with DFlash K5.

## BF16 or FP8 KV cache

`+ speedy-offload` and `+ speedy-offload-kvfp8` run the same model and differ only in the KV cache type and the default offload size. FP8 is built into vLLM and needs no extra files; attention reads it back as BF16. Measured at 225 W on different days, `KV_OFFLOAD_GIB` 40 for BF16 and 24 for FP8. Decode is code / prose, per stream:

| | BF16 (`+ speedy-offload`) | FP8 (`+ speedy-offload-kvfp8`) |
|---|---:|---:|
| GPU KV tokens | 647,178 | **1,184,213** |
| C1 | **259.6 / 187.9** | 225.0 / 177.1 |
| C4 | 183.8 / 136.5 | 177.1 / 131.3 |
| C6 | 169.4 / 122.4 | 160.3 / 117.3 |

## HiSparse, with a BF16 or FP8 KV cache

HiSparse keeps the KV cache of running requests in host RAM and leaves only the index on the GPUs. The KV cache then holds several times more tokens than the GPUs can.

| | BF16 (`+ speedy-hisparse`) | FP8 (`+ speedy-hisparse-kvfp8`) |
|---|---:|---:|
| KV tokens | 1,903,570 | **4,573,880** |
| Host RAM for the pool (`HISPARSE_HOST_GIB`) | 40 GiB | 48 GiB |
| Pool per million tokens | 21.0 GiB | **10.5 GiB** |
| Host RAM for the offload tier (`OFFLOAD_BYTES`) | 8 GiB | 8 GiB |
| Without HiSparse, on the GPUs only | 647,178 | 1,184,213 |

- **FP8** holds twice as many tokens in the same RAM and reads new prompts 8 to 14% faster. **BF16** stores the KV cache without conversion.
- **Host RAM: 128 GiB or more** with these defaults. Lower `HISPARSE_HOST_GIB` for less, for example `21` for about 1.0 million tokens in BF16 or 2.0 million in FP8.
- **The pool lives in `/dev/shm`,** which Linux limits to half of the RAM by default. It has to hold the whole pool.
- **The offload tier stores the recurrent state,** 465 MB for each long session in FP8. The default 8 GiB hold about 18 sessions. Raise `OFFLOAD_BYTES` if you return to more.
- **The engram/PLE table is read from NVMe,** not pinned in RAM. Keep the checkpoint on a fast NVMe drive.
- **Different image and overlay.** All HiSparse profiles run nightly `c389fd6fa` with 22 more files from [`recipe/overlay-hisparse`](recipe/overlay-hisparse/README.md). Sharing the pool between two GPUs is experimental and not part of vLLM.

```bash
(cd recipe/overlay-hisparse && sha256sum -c SHA256SUMS)
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-hisparse.yml up -d vllm        # BF16
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-speedy-hisparse-kvfp8.yml up -d vllm  # FP8
```

| Variable | Default | Meaning |
|---|---|---|
| `HISPARSE_HOST_GIB` | `40` in BF16, `48` in FP8 | Host RAM for the KV cache |
| `OFFLOAD_BYTES` | `8589934592` | Host RAM for the recurrent state |
| `KV_CACHE_BYTES` | `8000000000`, `5500000000` in `+ agnes-hisparse` | GPU memory per card for the index and state. Lower it if a card runs out of memory |
| `HISPARSE_VLLM_IMAGE` | pinned nightly `c389fd6fa` | Another image needs a new overlay |

Measured at 225 W per card with MTP K3, max context 378,528 and the settings above, using a BF16 engram table on NVMe. Decode is code / prose, per stream, 800 output tokens, temperature 0:

| | BF16 | FP8 |
|---|---:|---:|
| C1 | 153.1 / 115.0 | 197.0 / 142.5 |
| C4 | 145.9 / 94.9 | 153.2 / 107.4 |
| C6 | 135.8 / 89.3 | 134.9 / 96.0 |
| New prompt of 57,361 tokens | 8,778 tok/s | 9,877 tok/s |
| New prompt of 174,240 tokens | 7,986 tok/s | 9,140 tok/s |
| New prompt of 291,070 tokens | not measured | 8,406 tok/s |
| Sixteen 270K-token sessions in turn: revisits served from cache | not measured | 19 of 19 |
| Time to first token on those revisits | not measured | 0.34 to 0.48 s |
| Least free GPU memory | 2,823 MiB in shorter tests | 1,113 MiB |

Decode is slower than in `+ speedy-offload`. Use HiSparse when your sessions no longer fit on the GPUs.

## Agnes 3.1 Flash

[Agnes 3.1 Flash](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) uses the Qwen4-35B-A3B architecture with 48 layers instead of 40. The [FP8 checkpoint](https://huggingface.co/todiadiyatmo/Agnes-3.1-Flash-FP8) uses the Qwen4 names in its config, so vLLM loads it as a Qwen4 model without a plugin.

```bash
hf download todiadiyatmo/Agnes-3.1-Flash-FP8 --local-dir models/Agnes-3.1-Flash-FP8
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-agnes.yml up -d vllm           # KV cache on the GPUs, FP8
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-agnes-hisparse.yml up -d vllm  # KV cache in host RAM, BF16
```

- **Draft head:** the checkpoint's own MTP head with K3. No graft is needed.
- **Engram/PLE table:** 41 GB in BF16. `+ agnes` pins it in host RAM and `+ agnes-hisparse` reads it from NVMe.
- **GPU memory:** the extra layers take more memory on each card than Qwen4. `+ agnes` leaves about 240 MiB free on the fullest card with the default 8 GB. Lower `KV_CACHE_BYTES` if a card runs out of memory.
- **KV capacity:** 997,220 tokens in `+ agnes` and 1,610,757 in `+ agnes-hisparse`. When the active sessions together exceed it, their cache is dropped and each turn is computed again. Six sessions of 170K tokens already exceed `+ agnes`; use `+ agnes-hisparse` for that load.
- **`reasoning_effort`:** `low`, `high`, `xhigh`, or `none` to turn thinking off. `minimal`, `medium` and `max` return HTTP 400.
- **HiSparse settings** are the ones in [the section above](#hisparse-with-a-bf16-or-fp8-kv-cache).

## DFlash and KV offload

`+ dflash-offload` runs the [recommended checkpoint](#recommended-profile) with a DFlash drafter and an FP8 KV cache, and copies KV cache blocks to host RAM. Build the checkpoint, download the drafter, then start the profile:

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/Qwen4-35B-A3B-Dflash2
"${dc[@]}" -f recipe/qwen4-35b-a3b-fp8-tp4-dflash-offload.yml up -d vllm
```

| Variable | Default | Meaning |
|---|---|---|
| `DFLASH_DIR` | `./models/Qwen4-35B-A3B-Dflash2` | Drafter |
| `DFLASH_TOKENS` | `5` | Draft length |
| `KV_OFFLOAD_GIB` | `32` | Host RAM for the KV cache. `40` in `+ speedy-offload`, `24` in `+ speedy-offload-kvfp8` |

Measured at 200 W per card with the settings above, 800 output tokens, temperature 0. Decode is code / prose, per stream:

| | `+ dflash-offload` |
|---|---:|
| C1 | **265.5 / 184.5** |
| C4 | **198.1 / 131.9** |
| C6 | **158.6 / 113.8** |
| GPU KV tokens (FP8) | 1,238,465 |
| Six growing 130K-token sessions: contexts lost | 0 of 30 |
| Time to first token there, median / longest | 1.0 s / 1.9 s |
| Least free GPU memory | 1,745 MiB |

- **Use `+ dflash` without offload for short contexts only.** Several long sessions push each other out of the GPU cache and are computed again. Its speed with this checkpoint is not measured.
- **The offload copies what the GPUs hold, it does not add to it.** Past about 1.4M tokens of open sessions, the oldest ones are computed again. Raise `KV_OFFLOAD_GIB` if you have the RAM.
- **Prefix cache hits are coarser than with MTP.** DFlash does not work with `--prefix-match-unit 64`, so hits end at cache block boundaries.
- **The drafter's own KV cache stays BF16** (`--kv-cache-dtype-skip-layers sliding_window`). Its FP8 kernel does not compile on Ampere.
- **[`recipe/dflash/config.json`](recipe/dflash/config.json) replaces the drafter's config.** It adds `aux_hidden_state`, which this checkpoint needs.

## System requirements

| Requirement | Details |
|---|---|
| GPUs | 4× 24 GiB Ampere or newer (reference: 4× RTX 3090 @ 200 to 225 W, PCIe, no NVLink) |
| Host RAM | **≥ 64 GiB** (~58 GB peak with the engram/PLE table pinned in RAM). **≥ 96 GiB** for `+ dflash-offload`, about 112 GiB (estimated) for `+ speedy-offload` with the default 40 GiB. **≥ 96 GiB** (estimated) for `+ agnes`. **≥ 128 GiB** for the HiSparse profiles with their defaults |
| Disk (NVMe) | ~60 GB per checkpoint (88 GB for Agnes) + ~26 GB container image + compile cache |
| Software | Docker Engine, Compose v2, NVIDIA Container Toolkit, CUDA 13.2-compatible driver, `hf` CLI |
| Optional | GPU P2P via patched driver; without it set `NCCL_P2P_DISABLE=1` in `.env` ([details](docs/vllm.md#gpu-to-gpu-transfers-p2p)) |

## Custom overlays (6 files)

The base Compose file mounts six read-only files over `vllm/vllm-openai:nightly-5abeebdb` (FlashInfer GDN Ampere support [#63284](https://github.com/vllm-project/vllm/pull/63284) is already upstream). Verify against [`SHA256SUMS`](recipe/overlay/SHA256SUMS) before starting. The HiSparse profiles add [22 more files](recipe/overlay-hisparse/README.md).

| Overlay file | Upstream PR | Purpose |
|---|---|---|
| [`common/qsa.py`](recipe/overlay/vllm/models/qwen4_exp/common/qsa.py) | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Packs QSA and GDN cache pages to reduce padding. |
| [`nvidia/model.py`](recipe/overlay/vllm/models/qwen4_exp/nvidia/model.py) | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Enables packed hybrid cache layout on NVIDIA GPUs (block size 1,088 → 320). |
| [`parser/qwen4.py`](recipe/overlay/vllm/parser/qwen4.py) | [#73349](https://github.com/vllm-project/vllm/pull/73349) · [#71944](https://github.com/vllm-project/vllm/pull/71944) · [#74816](https://github.com/vllm-project/vllm/pull/74816) | Preserves literal `</function>`, CRLF line endings, and inline `<parameter=` text in tool arguments. |
| [`parser/qwen3.py`](recipe/overlay/vllm/parser/qwen3.py) | [#71944](https://github.com/vllm-project/vllm/pull/71944) · [#74816](https://github.com/vllm-project/vllm/pull/74816) | Argument-parsing helpers used by the Qwen4 tool parser. |
| [`renderers/qwen4.py`](recipe/overlay/vllm/renderers/qwen4.py) | [#73730](https://github.com/vllm-project/vllm/pull/73730) | Expands `tool_reference` blocks before native Qwen4 encoding. |
| [`core/single_type_kv_cache_manager.py`](recipe/overlay/vllm/v1/core/single_type_kv_cache_manager.py) | [#75294](https://github.com/vllm-project/vllm/pull/75294) | Keeps recurrent-state blocks until the offload has copied them, so MTP cannot reuse them too early. |

## Documentation

- [`docs/setup-and-run.md`](docs/setup-and-run.md) — download checkpoints, configure `.env`, start, verify, and stop.
- [`docs/vllm.md`](docs/vllm.md) — vLLM flag rationale, overlay details, and known failure modes.
- [`docs/heads.md`](docs/heads.md) — cross-backbone MTP head grafting and checksum verification.
- [`docs/gdn.md`](docs/gdn.md) — FlashInfer GDN behavior and scope of GPU measurements.
- [`recipe/speedy/README.md`](recipe/speedy/README.md) — building the ThinkingCap checkpoint with the Speedy head and the multilingual LoRA.

## Acknowledgements

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) for the base model.
- [vLLM](https://github.com/vllm-project/vllm) and the authors of upstream PRs [#63284](https://github.com/vllm-project/vllm/pull/63284), [#71944](https://github.com/vllm-project/vllm/pull/71944), [#72130](https://github.com/vllm-project/vllm/pull/72130), [#73349](https://github.com/vllm-project/vllm/pull/73349), [#73730](https://github.com/vllm-project/vllm/pull/73730), [#74816](https://github.com/vllm-project/vllm/pull/74816), [#75294](https://github.com/vllm-project/vllm/pull/75294), and for HiSparse [#56953](https://github.com/vllm-project/vllm/pull/56953), [#73372](https://github.com/vllm-project/vllm/pull/73372), [#73440](https://github.com/vllm-project/vllm/pull/73440), [#75056](https://github.com/vllm-project/vllm/pull/75056), [#78298](https://github.com/vllm-project/vllm/pull/78298), [#78539](https://github.com/vllm-project/vllm/pull/78539).
- [DevDock-AI](https://huggingface.co/DevDock-AI/Qwen4-35B-A3B-Speedy-MTP) for the Speedy MTP head and [LPFchan](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) for the multilingual LoRA.
- [ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8), [sergiogmn](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-FP8), and [bottlecapai](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8) for the fine-tuned checkpoints.
- [Agnes AI](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash) for Agnes 3.1 Flash.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for the DFlash drafter.
- [noonghunna/club-3090](https://github.com/noonghunna/club-3090) for community recipes and benchmark harness inspiration.
- **todiadiyatmo / Tonjoo** — integration, benchmarking, and validation on 4× RTX 3090.

## License

MIT ([`LICENSE`](LICENSE)). The files under `recipe/overlay/` and `recipe/overlay-hisparse/` are modified copies of vLLM source and remain under **Apache License 2.0** ([`recipe/overlay/LICENSE`](recipe/overlay/LICENSE)). Model weights and the `vllm/vllm-openai` image are not distributed here.
