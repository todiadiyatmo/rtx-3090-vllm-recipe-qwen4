# FlashInfer GDN prefill on RTX 3090

[vLLM #63284](https://github.com/vllm-project/vllm/pull/63284) (SM8.x GDN selector and metadata builder) is merged and ships in the pinned nightly `5abeebdb`, so no GDN file is overlaid any more. FlashInfer is `0.7.7`. The expected startup messages on SM86 are `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)` and `GDN spec decode kernel: cuda`.

**K3** keeps the 1,024-token budget and 11 GB KV/GPU. **Speedy K4 C8** and **omp-v3 K3** use an 8,192-token budget, 8,000,000,000 KV bytes/GPU and six sequences. The local `VLLM_EXPERIMENTAL_GDN_SM86_CP=1` opt-in of the `b9409713` release was part of the overlaid GDN file and is gone with it; the variable has no effect on `5abeebdb`.

The measurements below were taken on `b9409713` with the overlaid files. On `5abeebdb` the omp-v3 K3 profile kept the same KV pool (1,194,634 tokens) and decode/prefill within run-to-run noise.

## What was measured on 15 December 2026

Single RTX 3090, synthetic BF16 GDN inputs, Q/K/V heads 4/4/8, head dimension 128, indexed FP32 state, one 8,192-token sequence. Three warmups and fifteen timed CUDA events per block. The standalone non-CP / explicit CP / non-CP medians were **0.980 / 0.700 / 0.987 ms**. GPU traces showed one fused kernel versus four CP kernels. MN precompute used 99,840 of 101,376 bytes of opt-in shared memory per block. Relative L2 errors vs non-CP were 0.33% for output and 0.23% for state, with a separate non-CP continuation check. These are single-call results, not model throughput or a quality benchmark.

With four 24 GiB GPUs, ThinkingCap Speedy K4, six sequences and an **11 GB** KV pin per GPU, the 8,192-token server exhausted device memory on a 126 MiB allocation. At **8 GB**, it served 1,184,213 KV tokens with at least 2,339 MiB free observed in the test. Cold prefill was 8,795 / 8,652 / 8,277 tok/s for synthetic prompts near 10K / 50K / 100K, one sample each. The explicit CP completion marker was not observed in that test. These numbers are not an isolated CP gain or a controlled comparison with live traffic.

## Rollback

Drain first. To return to `b9409713` with the GDN overlays, restore the complete recipe of the previous release (including its overlays and checksum file), keeping the same model directory. To undo C8 as well, restore the K4 recipe at `53cfa48`, keeping the same model directory. Recreate and verify 1,024 batched tokens, 11 GB KV/GPU, six sequences and no CP opt-in. Do not combine the 11 GB pin with the 8,192-token budget on the reference setup.
