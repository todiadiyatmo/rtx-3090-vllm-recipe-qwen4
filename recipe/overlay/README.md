# recipe/overlay — six vLLM source files for nightly `5abeebdb`

The recipe bind-mounts these files read-only over the copies inside
`vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0` (Python 3.14). Paths here mirror the
package: `vllm/...` here = `/usr/local/lib/python3.14/dist-packages/vllm/...` in the image. All files are
modified copies of vLLM source (Copyright contributors to the vLLM project) under **Apache License 2.0**
([`LICENSE`](LICENSE)), upstream SPDX headers kept. No image rebuild.

| File | Upstream PR (open at release time) | Effect |
|---|---|---|
| `vllm/models/qwen4_exp/common/qsa.py`, `vllm/models/qwen4_exp/nvidia/model.py` | [#72130](https://github.com/vllm-project/vllm/pull/72130) (closed unmerged, ported) | Packed QSA+GDN caches: attention block size 1088 → 320, larger KV pool, faster cold prefill |
| `vllm/parser/qwen4.py` | [#73349](https://github.com/vllm-project/vllm/pull/73349) + [#71944](https://github.com/vllm-project/vllm/pull/71944) + [#74816](https://github.com/vllm-project/vllm/pull/74816) | Literal `</function>`, CRLF and inline `<parameter=` text inside tool-call arguments stay intact |
| `vllm/parser/qwen3.py` | [#71944](https://github.com/vllm-project/vllm/pull/71944) + [#74816](https://github.com/vllm-project/vllm/pull/74816) | Argument helpers used by the Qwen4 parser |
| `vllm/renderers/qwen4.py` | [#73730](https://github.com/vllm-project/vllm/pull/73730) | `tool_reference` blocks are expanded before native encoding |
| `vllm/v1/core/single_type_kv_cache_manager.py` | [#75294](https://github.com/vllm-project/vllm/pull/75294) | With KV offload and MTP, a recurrent-state block stays reserved until the offload has taken it. Fixes [#76065](https://github.com/vllm-project/vllm/issues/76065). No effect without offload |

Drop a file once its PR lands in the nightly you run.

**Verify before trusting a run:**

```bash
(cd recipe/overlay && sha256sum -c SHA256SUMS)       # on the host, from the repository root

docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml \
  exec vllm sh -c 'cd /usr/local/lib/python3.14/dist-packages && sha256sum \
  vllm/models/qwen4_exp/common/qsa.py vllm/models/qwen4_exp/nvidia/model.py \
  vllm/parser/qwen3.py vllm/parser/qwen4.py vllm/renderers/qwen4.py \
  vllm/v1/core/single_type_kv_cache_manager.py'
```
