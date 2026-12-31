# FlashInfer GDN prefill on RTX 3090

[vLLM #63284](https://github.com/vllm-project/vllm/pull/63284) (SM8.x GDN selector and metadata builder) ships in the pinned nightly `5abeebdb`, so no GDN file is overlaid. FlashInfer is `0.7.7`. The expected startup messages on SM86 are `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)` and `GDN spec decode kernel: cuda`.

The base file and the Cyber overlay use a 1,024-token budget and 11 GB of KV cache per GPU. The other overlays use an 8,192-token budget and 8 GB (`--kv-cache-memory-bytes 8000000000`). All use six sequences.

**Do not combine the 11 GB pin with the 8,192-token budget.** On four 24 GiB GPUs that server ran out of memory. At 8 GB it kept at least 2,339 MiB free under load.
