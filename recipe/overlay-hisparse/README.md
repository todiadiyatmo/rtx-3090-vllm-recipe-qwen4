# recipe/overlay-hisparse: HiSparse for Qwen4 on Ampere

22 files for `vllm/vllm-openai:nightly-c389fd6fa`, mounted by the two `speedy-hisparse` profiles and `agnes-hisparse` on top of
[recipe/overlay](../overlay/README.md). Mount them together. The other profiles do not use them.

HiSparse keeps the KV rows of running requests in host RAM and copies only the rows that the sparse attention selects to
the GPU. An offload tier next to it stores the recurrent state.

| Change | Files | Source |
|---|---|---|
| Every cache group that lives only on the GPU is offloaded next to HiSparse | `config/attention.py`, `offloading/config.py`, `v1/hisparse/layout.py` | https://github.com/vllm-project/vllm/pull/73372 |
| Each cache group is offloaded with its own size | `offloading/*`, `v1/kv_offload/*` | https://github.com/vllm-project/vllm/pull/56953 at `3ab252a0f9` |
| Smaller Mamba specs are padded to the attention page | `platforms/interface.py` | https://github.com/vllm-project/vllm/pull/73440 |
| Recurrent-state blocks stay reserved until they are copied, also with MTP | `v1/core/single_type_kv_cache_manager.py` | https://github.com/vllm-project/vllm/pull/75294 |
| Page count that a restored prompt needs | `v1/core/single_type_kv_cache_manager.py` | https://github.com/vllm-project/vllm/pull/78539 |
| The KV tail is restored for index loads in the same step | `v1/hisparse/coordinator.py` | https://github.com/vllm-project/vllm/pull/78298 |
| No NaN in the shared null block after a GDN prefill | `mamba/gdn/qwen_gdn_linear_attn.py` | https://github.com/vllm-project/vllm/pull/75056 |
| Rows of a prefill step are copied to the GPU in pieces | `v1/hisparse/backend.py` | New |
| Two GPUs share one host pool | `v1/hisparse/layout.py`, `v1/hisparse/runtime.py`, `v1/core/kv_cache_planning.py`, `v1/kv_cache_interface.py`, `hisparse/worker.py`, `models/qwen4_exp/nvidia/qsa.py` | New |

## The shared host pool

Qwen4 has two KV heads. With four GPUs, cards 0 and 1 hold the same head, and so do cards 2 and 3. Stock vLLM still
gives every card its own copy in host RAM. Here each pair shares one pool, so `HISPARSE_HOST_GIB` is also what the pools
really take, instead of half of it. The first card of a pair writes, and both read.

It needs `ipc: host` and room in `/dev/shm` for the whole pool. It is on when every KV connector is `HiSparseConnector`
or `OffloadingConnector`. Look for this line in the log:

```
HiSparse host pool: 40.00 GiB per replica holds ... tokens; pinning 20.00 GiB per 2 TP ranks, which share it.
```

The change is experimental and exists only in this repository.

## Checksums

```bash
(cd recipe/overlay-hisparse && sha256sum -c SHA256SUMS)
```

`STOCK_SHA256SUMS` lists the same files as they are in the image. Compare against it before you move to another nightly.
