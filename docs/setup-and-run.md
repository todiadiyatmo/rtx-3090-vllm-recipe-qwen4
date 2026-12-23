# Setup and run

These commands use the **base file** (Qwen 1207 K3). For ThinkingCap, prepare the [1207 head](heads.md) first. For an overlay, add its file after the base: `-f recipe/qwen4-35b-a3b-fp8-tp4-speedy.yml` ([build](../recipe/speedy/README.md)), `-omp-v3-mtp.yml` ([build](../recipe/omp-v3/README.md)), `-dflash-offload.yml` ([drafter](../Readme.md#dflash-and-kv-offload)) or `-cyber.yml` (set `CYBER_DIR`). Run one profile at a time.

One engine. Run everything from this repository's root. Every Compose call sets `--project-directory` and
`--env-file` so paths resolve the same way regardless of where the yml lives.

1. **Settings and weights**

   ```bash
   pip install -U "huggingface_hub[cli]"   # provides the hf CLI used below
   cp .env.example .env      # set VLLM_API_KEY (long random); check MODEL_DIR / SERVED_MODEL_NAME / HOST_PORT
   mkdir -p models
   hf download Qwen/Qwen4-35B-A3B-FP8 \
     --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
     --local-dir ./models/Qwen4-35B-A3B-FP8
   # or Swift (base file, point MODEL_DIR at it) or Cyber (cyber overlay, CYBER_DIR):
   #   hf download ukisai/Swift-Qwen4-35B-A3B-FP8 --revision c9ab7645f3b6189146df38466aa398f662292976 --local-dir ./models/Swift-Qwen4-35B-A3B-FP8
   #   hf download sergiogmn/Qwen4-35B-A3B-Cyber-FP8 --revision 802a946648f356251cec29bcc72373f0a8ad0619 --local-dir ./models/Qwen4-35B-A3B-Cyber-FP8
   ```

   Run long downloads inside `screen`. The container runs offline (`HF_HUB_OFFLINE=1`), so an incomplete download
   is not repaired at boot. The pinned revision is the "MTP 1207" update of 7 Dec 2026: shards 01–30 are unchanged
   from earlier revisions, shards 31–33 (plus the checkpoint `README.md`) carry the refreshed MTP head that makes
   `num_speculative_tokens: 3` pay off. An older revision boots fine but decodes slower under MTP.

   **Do not add a chat template.** The Qwen4 native chat encoder rejects Jinja templates; a `--chat-template`
   flag makes every chat completion fail with HTTP 400. The checkpoint's built-in encoder is used as-is.

2. **Overlay check** (five files are bind-mounted into the image; verify they are intact)

   ```bash
   (cd recipe/overlay && sha256sum -c SHA256SUMS)
   ```

3. **Validate and pull** (no build step; the image is a public tag, pinned by digest in `.env`)

   ```bash
   docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml config --quiet
   docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml pull vllm
   ```

   The image is a vLLM nightly (`5abeebdb`, ~25 GB on disk), pinned by digest in `.env`. Moving from the
   `b9409713` release recompiles CUDA graphs on the first boot. If you move to
   another engine build, re-pin `VLLM_IMAGE` and re-check [Patches](vllm.md#patches): drop each overlay file
   whose PR the new build already contains.

4. **Start** (only on idle GPUs; nothing else may hold the four cards)

   ```bash
   docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml up -d vllm
   docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml logs -f vllm
   ```

   Boot to healthy: about 2–3 minutes with warm compile caches (137 s measured); the first boot on a machine
   also builds CUDA graphs and takes longer. Check the log for `block_size=320` (the #72130 overlay is active),
   `GPU KV cache size: 1,6xx,xxx tokens`, `num_speculative_tokens: 3`, an engram/PLE line with
   `weight_device=cpu` and `pinned=True`, and the absence of OOM/traceback lines before benchmarking.
   The fine-tunes boot and size the KV pool exactly like the official checkpoint.

5. **Verify inference, not just health**

   Compose reads `.env` only for itself; export it into the shell first so `$VLLM_API_KEY` below is set:

   ```bash
   set -a; . ./.env; set +a
   curl -fsS http://127.0.0.1:8000/health
   curl -fsS --max-time 300 http://127.0.0.1:8000/v1/chat/completions \
     -H "Authorization: Bearer $VLLM_API_KEY" -H 'Content-Type: application/json' \
     -d '{"model":"'"$SERVED_MODEL_NAME"'","max_tokens":4000,"messages":[{"role":"user","content":"What is 7 multiplied by 8?"}]}'
   curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/v1/models   # must be 401 without a key
   ```

   Expect a coherent answer with `finish_reason: stop` and the reasoning in a separate `reasoning` field.
   To verify prefix caching, send an identical prompt of at least ~3,200 tokens twice and require
   `usage.prompt_tokens_details.cached_tokens > 0` on the second call; short prompts never touch the cache path.
   To verify tool calls, send one request with a single function definition and require a well-formed
   `tool_calls` argument object (the `qwen4` tool parser, not `qwen3_coder`).

6. **Stop, keeping the logs**

   ```bash
   mkdir -p logs
   docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml logs --no-color > "logs/vllm-$(date +%Y%m%d-%H%M%S).log"
   docker compose --project-directory "$PWD" --env-file .env -f recipe/qwen4-35b-a3b-fp8-tp4-base.yml down
   ```

   The base file declares the Compose project name (`qwen4-35b-a3b-fp8-tp4`), so `down` here cannot remove another
   stack's containers, and it stops an overlay profile too. Keep `HOST_IP=127.0.0.1` unless a TLS/auth proxy is in front.

## Testing

Speed, stability and answer quality were measured with the
[club-3090](https://github.com/noonghunna/club-3090) benchmark scripts. The paths below belong to that repository.

| Test | Command | What it checks |
|---|---|---|
| Speed | `scripts/bench.sh` | Prompt processing at 10K/90K tokens, text and code generation, and time to the first token. Generation tests use 3 warm-ups and 5 measured runs. |
| Depth | `scripts/probe-hotcold.py` | Cold prefill and prefix-cache-warm decode at 10K/50K/100K context. |
| Concurrency | `scripts/probe-parallel.py` | Aggregate tok/s over six concurrent requests, cold and warm. |
| Tool calls | `scripts/stream-toolcall-probe.py --thinking on --tool-choice both --repeat 3` | 60 streaming tool-call tests. |
| Answer quality | `scripts/quality-test.sh --medium` | 75 scenarios across 5 test packs, scored by `benchlocal-cli`. |

**Authentication** (the server requires a key): of these scripts, only `quality-test.sh` supports an API key
(set `API_KEY` or pass `--api-key`). For the other scripts, use a proxy that adds the `Authorization` header,
or a local test server with authentication disabled. Do not expose a keyless server publicly.
