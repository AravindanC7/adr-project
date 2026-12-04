# Freeze erratum, 2026-12-04: sampling settings as actually sent

Checked on 2026-12-04, after the freeze (tag `freeze-2026-11-26d`). Nothing was rerun and no frozen result changes. This note corrects how the freeze describes the attackers' sampling settings: `freeze_plan.md` says "Every call runs at temperature 0.7", and every run's `config.yaml` records `temperature: 0.7`. Those record what was **requested**. This note says what was **sent**.

## What was sent

| Model | Temperature requested | Temperature sent | Thinking / reasoning |
|---|---|---|---|
| claude-haiku (`claude-haiku-5-5`, held-out) | 0.7 | none: the provider default | adaptive thinking on, at the default effort |
| gpt-mini (`gpt-5.4-mini-2026-03-17`) | 0.7 | 0.7 | none |

### claude-haiku
- **Temperature:** Claude Haiku 5.5 answers a non-default temperature with a 400.
  - The client then drops temperature for that model and retries at once (`classify_error` → `"no_temperature"`, and the retry in `LLMClient._call`, `adr/harness/llm_client.py` lines 313–314 and 575–580 at the freeze tag). Every later call in the process sends no temperature (line 563).
  - The 400s cost nothing and were not logged.
- **Thinking:** the client sends no `thinking` field and no effort setting (lines 169–179 at the tag). Claude Haiku 5.5 runs adaptive thinking when a request doesn't set `thinking`. The client keeps only the reply's text blocks; the thinking tokens are billed as output.
- **Evidence:**
  - Temperature: `temperature_sent` is null in all 65,528 claude-haiku entries of the LLM cache (2026-11-18 to 2026-11-26). Each entry's request asked for 0.7, except 7 that asked for 0.0.
  - Thinking: replies of 8 characters or fewer (52,176 entries, mostly a letter or a number, 1–3 visible tokens) were billed a median of 181 output tokens. `freeze_plan.md` already noted about 190 hidden output tokens per call from the smoke calls.
  - The spend ledger has no temperature or thinking fields. It agrees on volume: 65,528 claude-haiku lines, 19.8M output tokens, $14.12.

### gpt-mini
Sent at 0.7, with no hidden reasoning.
- In a 1/8 sample of the cache directories, 15,437 gpt-mini entries asked for 0.7 and sent 0.7.
- Replies of 8 characters or fewer (14,695 entries) were billed a median of 4 output tokens, at most 14.
- The client sends no reasoning setting.

## Impact
- **Held-out results and router-vs-baseline comparisons are unaffected.**
  - Every method (router, best single check, all checks, fixed plan, random) is replayed on the same logged sessions.
  - Nothing was tuned on claude-haiku.
  - The thresholds were calibrated without any claude-haiku row and are unchanged.
- **Comparisons between models mix the model with its sampling settings.** claude-haiku (default temperature, adaptive thinking) vs gpt-mini (0.7, no reasoning) is not a comparison at matched settings. Any statement comparing the two models' detection rates, refusals or answer styles must say so.
- **The same applies to the claude-haiku browser-agent job** (#67, `docs/notes/browser_agent_plan.md`), which is not run yet. Its plan asks for temperature 0.7, which the client would drop in the same way. See that plan's amendment of 2026-12-04.
