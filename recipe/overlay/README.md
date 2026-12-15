# recipe/overlay — seven vLLM source files for nightly `b9409713`

The recipe bind-mounts these files read-only over the copies inside
`vllm/vllm-openai:nightly-b94097132064dde40977bb3fd8d4dc211c30f623` (Python 3.14). Paths here mirror the
package: `vllm/...` here = `/usr/local/lib/python3.14/dist-packages/vllm/...` in the image. All files are
modified copies of vLLM source (Copyright contributors to the vLLM project) under **Apache License 2.0**
([`LICENSE`](LICENSE)), upstream SPDX headers kept. No image rebuild.

| File | Upstream PR (open at release time) | Effect |
|---|---|---|
| `vllm/models/qwen4_exp/common/qsa.py`, `vllm/models/qwen4_exp/nvidia/model.py` | [#72130](https://github.com/vllm-project/vllm/pull/72130) | Packed QSA+GDN caches: attention block size 1088 → 320, larger KV pool, faster cold prefill |
| `vllm/parser/qwen4.py` | [#73349](https://github.com/vllm-project/vllm/pull/73349) + [#71944](https://github.com/vllm-project/vllm/pull/71944) (merged by hand) | Literal `</function>` and CRLF inside tool-call arguments stay intact |
| `vllm/parser/qwen3.py` | [#71944](https://github.com/vllm-project/vllm/pull/71944) | Argument helpers used by the Qwen4 parser |
| `vllm/renderers/qwen4.py` | [#73730](https://github.com/vllm-project/vllm/pull/73730) | `tool_reference` blocks are expanded before native encoding |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, `vllm/v1/attention/backends/gdn_attn.py` | [#63284](https://github.com/vllm-project/vllm/pull/63284) at `f50484bbc4c5fd3b018340e7fb520a66899c50bc`, applied to `b9409713` | [FlashInfer SM8.x GDN prefill and metadata](../../docs/gdn.md) |

The GDN attention file also includes the local C8 experiment, **not part of #63284**. Only the Speedy K4 Compose sets `VLLM_EXPERIMENTAL_GDN_SM86_CP=1`. This is an opt-in request, not proof of dispatch.

The O2 overlay of v1.0.0 (HyperConnection kernels, #71906/#72079/#72080) is gone: those PRs are in this nightly.
Drop a file once its PR lands in the nightly you run.

**Verify before trusting a run:**

```bash
(cd recipe/overlay && sha256sum -c SHA256SUMS)       # on the host, from the repository root

docker compose --project-directory "$PWD" --env-file .env -f recipe/yml-qwen4-35b-a3b-fp8-tp4.yml \
  exec vllm sh -c 'cd /usr/local/lib/python3.14/dist-packages && sha256sum \
  vllm/models/qwen4_exp/common/qsa.py vllm/models/qwen4_exp/nvidia/model.py \
  vllm/parser/qwen3.py vllm/parser/qwen4.py vllm/renderers/qwen4.py'
```
