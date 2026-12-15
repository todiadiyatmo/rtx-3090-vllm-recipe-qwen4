# FlashInfer GDN prefill on RTX 3090

Both Compose profiles include the SM8.x GDN selector and metadata builder from [vLLM #63284](https://github.com/vllm-project/vllm/pull/63284) at `f50484bbc4c5fd3b018340e7fb520a66899c50bc`, ported onto the pinned `b9409713` image. Use the finished files and [verify their hashes](../recipe/overlay/README.md). FlashInfer is `0.7.6.post1`. The expected startup message on SM86 is `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`.

**K3** keeps the 1,024-token budget and 11 GB KV/GPU. **Speedy K4 C8** uses an 8,192-token budget, 8,000,000,000 KV bytes/GPU, six sequences and `VLLM_EXPERIMENTAL_GDN_SM86_CP=1`. The local opt-in requests CP for a single full 8,192-token SM86 TP4 BF16 prefill with 4/4/8 heads, no checkpoint or mixed decode and compatible output. Other steps keep the existing selection. The threshold applies to a step, not the whole prompt. A selector log alone does not prove CP ran.

## What was measured on 15 December 2026

Single RTX 3090, synthetic BF16 GDN inputs, Q/K/V heads 4/4/8, head dimension 128, indexed FP32 state, one 8,192-token sequence. Three warmups and fifteen timed CUDA events per block. The standalone non-CP / explicit CP / non-CP medians were **0.980 / 0.700 / 0.987 ms**. GPU traces showed one fused kernel versus four CP kernels. MN precompute used 99,840 of 101,376 bytes of opt-in shared memory per block. Relative L2 errors vs non-CP were 0.33% for output and 0.23% for state, with a separate non-CP continuation check. These are single-call results, not model throughput or a quality benchmark.

With four 24 GiB GPUs, ThinkingCap Speedy K4, six sequences and an **11 GB** KV pin per GPU, the 8,192-token server exhausted device memory on a 126 MiB allocation. At **8 GB**, it served 1,184,213 KV tokens with at least 2,339 MiB free observed in the test. Cold prefill was 8,795 / 8,652 / 8,277 tok/s for synthetic prompts near 10K / 50K / 100K, one sample each. The explicit CP completion marker was not observed in that test. These numbers are not an isolated CP gain or a controlled comparison with live traffic.

## C8 rollback

Drain first. Restore the complete previous K4 recipe at `53cfa48` (including its overlays and checksum file), keeping the same model directory. Recreate and verify 1,024 batched tokens, 11 GB KV/GPU, six sequences and no CP opt-in. Do not combine the 11 GB pin with the 8,192-token budget on the reference setup.
