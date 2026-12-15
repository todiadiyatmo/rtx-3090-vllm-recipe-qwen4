# FlashInfer GDN prefill on RTX 3090

Both Compose profiles include the SM8.x GDN selector and metadata builder from [vLLM #63284](https://github.com/vllm-project/vllm/pull/63284) at `f50484bbc4c5fd3b018340e7fb520a66899c50bc`, ported onto the pinned `b9409713` image. Use the finished files and [verify their hashes](../recipe/overlay/README.md). FlashInfer is `0.7.6.post1`. The expected startup message on SM86 is `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`.

**Leave the batch budget at 1,024.** This profile uses standard FlashInfer prefill. It does not force chunk parallelism (CP). A 100K prompt is split into smaller scheduler steps. The CP eligibility threshold of 8,192 applies to a step, not the whole prompt. For rollback to the previous Triton selection on this image, remove both GDN bind mounts together and recreate the service after draining it. Keep the five other overlays.

## What was measured on 15 December 2026

Single RTX 3090, synthetic BF16 GDN inputs, Q/K/V heads 4/4/8, head dimension 128, indexed FP32 state, one 8,192-token sequence. Three warmups and fifteen timed CUDA events per block. The standalone non-CP / explicit CP / non-CP medians were **0.980 / 0.700 / 0.987 ms**. GPU traces showed one fused kernel versus four CP kernels. MN precompute used 99,840 of 101,376 bytes of opt-in shared memory per block. Relative L2 errors vs non-CP were 0.33% for output and 0.23% for state, with a separate non-CP continuation check. These are single-call results, not model throughput or a quality benchmark.

With four 24 GiB GPUs, ThinkingCap Speedy K4, six sequences and an 11 GB KV pin per GPU, the experimental 8,192-token server profile exhausted device memory on a 126 MiB allocation. The microbenchmark gain is **not** available in the shipped 1,024-token profile. We did not lower the cache pin or ship a forced-CP override. No new model-level speedup is claimed.
