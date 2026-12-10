# recipe/overlay — four vLLM source files for the pinned `qwen4` image

The recipe bind-mounts these four files read-only over the copies inside
`vllm/vllm-openai:qwen4` (upstream build `f247de72`, Python 3.14). No image
rebuild is involved. All four `.py` files come from vLLM (Copyright contributors
to the vLLM project) under **Apache License 2.0** — full text in
[`LICENSE`](LICENSE) in this folder — and are modified copies (O2/P1 patches plus
the import shim), with their upstream SPDX headers kept.

| File here | Mounted over (inside the image) | Patch | Upstream PRs |
|---|---|---|---|
| `hyperconnection.py` | `vllm/models/qwen4_exp/nvidia/hyperconnection.py` | O2 | [#71906](https://github.com/vllm-project/vllm/pull/71906), [#72079](https://github.com/vllm-project/vllm/pull/72079), [#72080](https://github.com/vllm-project/vllm/pull/72080) |
| `hc.py` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` | O2 | same as above |
| `qsa.py` | `vllm/models/qwen4_exp/common/qsa.py` | P1 | [#72130](https://github.com/vllm-project/vllm/pull/72130) (open at release time) |
| `model.py` | `vllm/models/qwen4_exp/nvidia/model.py` | P1 | same as above |

Full in-image paths start with `/usr/local/lib/python3.14/dist-packages/`.

**What each patch does** (measured on 4× RTX 3090, see [docs/vllm.md](../../docs/vllm.md#patches)):

- **O2** — Triton HyperConnection kernels for `sm_8x`: up+gate-mix from 32 tokens
  (#71906), one tile per stream + scalar injection in `hc_combine_norm` (#72079),
  Split-K `hc_down_silu` for decode batches (#72080). Cold prefill +3…+7%,
  decode solo +1…+1.5%. All three merged upstream 5–8 Dec 2026, i.e. they are
  present in any vLLM build from 8 Dec 2026 or later — but NOT in the pinned
  `qwen4` image (built 3–4 Dec 2026).
- **P1** — `get_packed_hybrid_block_size` for packed QSA+GDN caches: attention
  block size **1088 → 320**, which also moves the KV pool up ~1.5% and made cold
  prefill +5.5…+24.7% (trade-off: 6-stream cold burst −5.8%, gone when the prefix
  cache is warm). `qsa.py` also carries a small import shim for
  `get_default_pp_partition` (only used when PP > 1, which this recipe is not).

**Verify the mounts before trusting a benchmark:**

```bash
sha256sum -c SHA256SUMS                      # here, on the host (inside recipe/overlay/)

# from the repository root, with the service running:
docker compose --project-directory "$PWD" --env-file .env -f recipe/yml-qwen4-35b-a3b-fp8-tp4.yml \
  exec vllm sha256sum \
  /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py \
  /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/hc.py \
  /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/common/qsa.py \
  /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/model.py
```

**Removing the overlays later:** the O2 pair can go away with any engine build
that post-dates #72080 (8 Dec 2026). P1 can go away when #72130 merges. When you
remove P1, the attention block size returns to 1088 and
`--prefix-cache-retention-interval` **must** return to 2176 (2× block) — the
recipe's 640 would be wrong. The boot log prints the block size and the KV pool;
check both after any change.