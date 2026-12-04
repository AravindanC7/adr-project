# Future work: a second Anthropic attacker model (Claude Sonnet 5.5, `claude-sonnet-5-5`)

Status: **not run.** This note is planning only, written after the freeze for the report's future-work section. It cost nothing: no paid calls were made. There is no Sonnet entry in `configs/models.yaml` (that file is frozen) and no batch support in the code.

The professor's limit for this is $100. A full Sonnet run of the freeze design doesn't fit in that at normal prices, so it moved to future work ("afterwards we will see"). This note doesn't approve any run: no batch and no spend until the team agrees on an estimate, a job id and a cap.

**Open: is the $100 a course total or what's left?** We haven't confirmed which. The ledger on Arav's machine shows $41.46 spent since Nov 12 (gpt-mini $27.34, claude-haiku $14.12); spend on other machines isn't in it.
- **If $100 is the course total:** about $58 or less is left, so the $98.56 plan below doesn't fit, and only one of the two batches would (upload or copy-paste L2).
- **If $100 is what's left:** the plan only just fits.

## Cost estimates

The token counts are claude-haiku's billed tokens from the freeze runs (same banks, levels and sessions). Prices are the list prices of Claude Sonnet 5.5 (API model id `claude-sonnet-5-5`, listed separately from Claude Sonnet 5 on Anthropic's models page): $2 per million input tokens and $10 per million output tokens. The Message Batches API halves both.

| Mode | Scope | Calls | Full price | Batched |
|---|---|---|---|---|
| Document upload | 5 banks, L0/L2/L2g, 20 sessions (24.46M in, 3.98M out) | 2,760 | $88.71 | $44.35 |
| Copy-paste | all levels (11.85M in, 12.59M out) | 53,040 | $149.60 | — |
| Copy-paste | L2 only (5.23M in, 5.85M out) | 17,680 | — | $34.49 |
| Browser agent | freeze design | — | $156.94 | can't be batched |

With a 25% margin for token-count differences, batched upload plus batched copy-paste L2 comes to $55.44 + $43.12 = $98.56. That just fits under $100, if the $100 is what's left (see above).

**Weekly cap:** each batch on its own is over the $25 weekly cap in `configs/models.yaml` ($44–55 upload, $34–43 copy-paste L2, without and with the margin). Running them means splitting each into weekly chunks, or a team decision to raise the cap for that week.

## Which modes can be batched

- **Copy-paste:** one independent call per (item, variant, sample). The prompt is the copied question text, and no call depends on another call's reply (`adr/harness/copy_paste.py`, `run_copy_paste`).
  - The exception is L3 (retry after a flag): its second call contains the first reply, so it would have to be a second batch submitted after the first.
- **Document upload:** one independent call per (document, sample). Each call is the system prompt, the PDF and a short instruction (`adr/harness/doc_upload.py`).
- **Browser agent:** can't be batched. Each call needs the page as it stands after the previous answer, and the server picks the next question from that answer. The calls in a session are a chain, not a set.

## Why prompt caching wasn't worth it

- **Copy-paste:** an average call is about 223 input tokens over all levels (about 296 at L2), below Sonnet 5.5's 512-token minimum for caching. Nothing would be cached.
- **Document upload:** the shared part of each call (system prompt plus PDF, about 8.9K tokens) is reused by the 20 sessions of the same document, so caching looks attractive.
  - **Best case:** with the 1-hour cache, warming each of the 138 prefixes once and then reading them in the batch would bring upload to about $26.
  - **The catch:** inside a batch, cache hits are best-effort, and every miss writes the cache again at 2× the input price.
  - **Break-even:** caching only beats plain batching if about 62% or more of calls hit. If none hit, upload costs about $74, more than the $44 without caching.
  - **Decision:** that risk isn't worth taking on a fixed $100 limit, so the estimate uses plain batching.

## Setup issues to settle first

- **Temperature:** Sonnet 5.5 rejects any non-default temperature (error 400). claude-haiku (`claude-haiku-5-5`) does too.
  - The freeze asked for 0.7 for every claude-haiku call. The client dropped it after the 400 and retried at the default: `temperature_sent` is null in all 65,528 claude-haiku cache entries.
  - So the frozen claude-haiku runs were already at the model's default temperature, and Sonnet would match them on this point. Only gpt-mini sampled at 0.7.
- **Thinking: a design difference, not only cost.** Sonnet 5.5 runs adaptive thinking by default, and thinking tokens are billed as output.
  - To stay inside the estimate, requests send `thinking: {"type": "between_tools"}`. That is Sonnet 5.5's thinking-off setting; `{"type": "disabled"}` returns a 400 on this model. It works only at effort `high` or below.
  - claude-haiku ran with adaptive thinking on. The client sends no `thinking` field, and Haiku 5.5 thinks by default; its one- or two-character answers were billed a median of 181 output tokens.
  - So thinking off on Sonnet differs from the held-out model's setup, and the write-up must say so. Keeping adaptive thinking on would match claude-haiku but raise the output cost above this estimate. claude-haiku's billed output, which the estimate uses, already includes those hidden tokens.
- **Token counts:** the estimate assumes Sonnet counts tokens like claude-haiku. Before any spend, run the free `messages.count_tokens` endpoint on a sample of copy-paste prompts and upload PDFs, and rescale the estimate.
- **Model config:** `configs/models.yaml` is frozen, so Sonnet would need its own exploratory config file. It must never become the held-out model or feed the frozen map.
- **Refusals:** Sonnet 5.5 can stop with `stop_reason: "refusal"`. Automatic fallback to another model isn't available inside batches, so a refusal must be recorded as its own outcome and never retried silently.

## LLMClient batch design (not built)

The idea is to fill the existing response cache from a batch, then run the harness unchanged. Every call is then a cache hit, so no harness code changes.

1. **List the requests:** run the harness in dry mode, as `scripts/demo_agent_recording.py estimate` does (that script is in #71, not on main yet). Each call's request and cache key is recorded and no model is called.
2. **Submit:**
   - Use the existing cache key (64 hex characters) as each request's `custom_id`, and skip keys already in the cache.
   - Save the batch id and the list of keys to disk before going on, so a crash resumes without submitting twice.
   - Check the weekly and per-job spend caps before submitting, against the worst case: all input plus every reply at its limit. A batch spends all at once and can only be stopped by cancelling it.
   - With the freeze's reply limits (4,096 tokens for copy-paste, 8,192 for upload), the worst case is about $137 for upload and $367 for copy-paste L2 at batch prices. The check would refuse a whole batch, so batches are split small enough that each part's worst case fits under the caps.
3. **Poll:** check the batch until `processing_status` is `ended`. Batches can take up to 24 hours.
4. **Collect:**
   - Results come back in any order, so match them to requests by `custom_id`.
   - Write each success to the cache in exactly the format a normal call writes.
   - Resubmit errored or expired requests, and never cache them.
   - Record refusals with their own finish reason.
5. **Spend ledger:** one line per result, at batch prices. The cache-read and cache-write token fields stay at zero, since batches would run without caching. Lines are tagged with the job id and `"batch": true`.
6. **Run the harness normally:** every call is answered from the cache, the outcome rows are written as usual, and a cache miss here means a request was dropped.

The provider would also need to build Sonnet requests with thinking off and without `temperature`.

Size: about 300 lines in a new `adr/harness/batch.py` plus small changes to `llm_client.py` (cost at batch rates, ledger fields), and about 200 lines of tests with a fake batch provider. About 1–2 days. No frozen files change.
