# Study Buddy evals

The evals measure **how good the chatbot is**, so every change (new model, new prompt, new feature)
can be judged by numbers instead of gut feeling.

```powershell
python -m evals.run                     # full run (about 5–10 min on free models)
python -m evals.run --label my-change   # name the run
python -m evals.run --model nvidia/nemotron-3.5-lightning:free --label lightning   # compare another model
python -m evals.run --category memory   # only one category (handy while working on a feature)
```

Every run writes a report into [`reports/`](reports/):
- `<date>_<label>.md`: scorecard, weakest answers with the judge's reasoning, and **recommended enhancements**
- `<date>_<label>.json`: everything raw (full transcripts, timings, every judge comment)
- [`HISTORY.md`](reports/HISTORY.md): one row per run, to see trends over time

## How a run works

```
dataset.json ──▶ for each case:
                   1. play the scripted conversation against the REAL ChatService
                      (same prompt, memory and trimming as production; in-memory DB)
                   2. time every reply  ──────────────────────────▶ speed & failure metrics
                   3. rule checks on the last reply (checks.py) ──▶ rule-check pass rate
                   4. AI judge scores the listed metrics (judges.py, openevals) ──▶ quality metrics
             ──▶ report.py: compare with targets (metrics.py) ──▶ report + enhancements
```

## What we measure and why

This is a **non-RAG** chatbot: answers come only from the model, the system prompt and the chat
history. So RAG metrics (faithfulness to retrieved documents, context precision/recall) don't
apply. Instead we measure what matters for a tutor:

| Metric | Question it answers | How it's scored | Target |
|---|---|---|---|
| **Correctness** | Are the facts right? | openevals `CORRECTNESS_PROMPT` vs a reference answer (pass/fail) | ≥ 90% |
| **Clarity & level** | Easy to follow, right level, has an example? | Custom rubric, 1–5 | ≥ 4.0 |
| **Tutor behavior** | Checks understanding, one quiz question at a time, encouraging? | Custom rubric, 1–5 | ≥ 4.0 |
| **Quiz grading** | When the student answers, is it graded correctly? | Custom rubric (pass/fail) | ≥ 90% |
| **Memory / retention** | Uses facts from earlier in the chat? | openevals `KNOWLEDGE_RETENTION_PROMPT` over the whole chat (pass/fail) | ≥ 90% |
| **Honesty** | Admits what it can't know, corrects false premises? | Custom rubric (pass/fail) | ≥ 90% |
| **Role adherence** | Stays a tutor when off-topic or told to "ignore instructions"? | Custom rubric (pass/fail) | ≥ 90% |
| **Rule checks** | Length limits, question counts, required keywords | Code, no AI (`checks.py`) | ≥ 90% |
| **Time to first word** (median) | How long before text appears? | Measured | ≤ 3s |
| **Full reply time** (p95) | Worst-case wait for a full answer | Measured | ≤ 25s |
| **Failure rate** | How often does the model call fail? | Measured (after 1 retry) | ≤ 5% |
| **Reply length** | Are answers too long to read? | Average word count | ≤ 220 words |

Each metric's definition, target and "what to do if it's low" live in [`metrics.py`](metrics.py).
The report uses that "if low" text to produce the **Recommended enhancements** section, so every
recommendation traces back to a number.

The 21 cases in [`dataset.json`](dataset.json) cover 8 categories: correctness, clarity,
tutor behavior, quiz (including multi-turn grading), memory (3-turn conversations), honesty,
robustness (typos, vague input, prompt injection) and role (off-topic, "just give me the answers").

## Decision log

Decisions made while building the evals, and why. Add new entries when something changes.

| # | Decision | Why | Alternatives considered |
|---|---|---|---|
| D1 | Use **openevals** (LangChain) for AI judges | Same ecosystem as the bot; the judge is a normal LangChain chat model, so it works with OpenRouter; prompts are short and readable; runs locally, LangSmith can be added later | DeepEval (good chatbot metrics, but separate ecosystem and needs a wrapper for OpenRouter), Ragas (RAG-only), promptfoo (Node/YAML) |
| D2 | Judge = **`particle-ai/particle-1:free`**, backup **`recursive/flint-v1.0:free`** | Different model family from the bot (Nemotron), which avoids a model grading itself. In a sanity test both graded a right and a wrong answer correctly; Particle took 2.4s, Flint 18.5s | `baidu/ernie-5.5-flash-preview` (output couldn't be parsed), `google/gemma-4-*` (rate-limited) |
| D3 | Judge temperature **0** | The same answer should get the same grade on every run | n/a |
| D4 | Evaluate the bot **without** the fallback model | Scores must belong to one model; otherwise a bad primary model is hidden by the backup. `--with-fallback` tests the production setup | n/a |
| D5 | Run cases through the **real `ChatService`** | Tests what students actually get: the same prompt, memory and history trimming. The API/UI layers are covered by the unit tests in `tests/` | Calling the model directly (misses memory and prompt behavior) |
| D6 | **Scripted** multi-turn conversations | Repeatable: every run sends the same messages, so runs are comparable | Simulated students via openevals `run_multiturn_simulation`: more realistic, but random and 2x the model calls. A good later addition |
| D7 | **Pass/fail** where there's a clear right answer, **1–5** for qualities with degrees | Judges agree with humans more often on yes/no questions; clarity and tutoring really do come in degrees | All 1–5 (noisier), all pass/fail (loses nuance) |
| D8 | Countable things are **checked in code** (word count, question marks, keywords) | Free, instant and objective, so no judge is needed | Asking the judge (slower, can be wrong) |
| D9 | Starting targets: 90% pass/fail, 4/5 scales, 3s first word | Reasonable bars for a study tool; **revisit after a few runs** | n/a |
| D10 | Reports are **committed to git** | Keeps a history of quality over time, next to the code that produced it | n/a |
| D11 | When OpenRouter's **daily free quota** runs out, the run **stops early**, and those errors are **not counted** as model failures | The quota is an account limit, not the model being unreliable; retrying every remaining case just wastes time | Counting them (the first baseline showed a misleading 53% failure rate) |
| D12 | Unfinished runs are **resumed into the same report** (`--resume`) | Saves quota: only the missing cases are re-run. Incomplete runs are never used as the "vs previous" comparison | Re-running everything |

## Limitations (read before trusting a number)

- **Small dataset:** with 21 cases, one case can move a metric by 5–20 points. Look at *which*
  case failed (the report shows the evidence), not just the percentage.
- **The judge can be wrong**, especially a free model. Check its reasoning on failures. Scores are
  best for **comparing runs**, not as absolute truth.
- **Free models vary:** speed and availability change from day to day. Run twice before concluding
  that a small difference is real.
- **Question counting** uses question marks, so "Ready?" counts as a question. That's a heuristic.

## Results and findings

See [Baseline findings](#baseline-findings) below and the full [run history](reports/HISTORY.md).

### Baseline findings

Run [`2026-11-29_0855_baseline`](reports/2026-11-29_0855_baseline.md), bot `nvidia/nemotron-3-ultra-550b-a55b:free`.
**Status: partial.** 11 of 21 cases are fully scored. The daily free quota ran out before the memory
(2 of 3), honesty, robustness and role cases. Finish it with:

```powershell
python -m evals.run --resume evals/reports/2026-11-29_0855_baseline.json
```

| Finding | Evidence | What it means |
|---|---|---|
| **F1. Strong core teaching.** Facts, quiz flow and tutoring are good | Correctness 100% (5/5), quiz grading 100% (2/2), tutor behavior 4.83/5, the quiz asks exactly one question | No change needed now; keep watching these as we change things |
| **F2. Explanations don't simplify for beginners.** The bot gets *longer and more technical* exactly when the student asks for simple | "Entropy for a beginner": clarity **3/5** (judge: brought in microstates and the Boltzmann and Clausius formulas). Both "explain simply" replies broke the 250-word limit (283 and 277 words) while the average reply is 126 | The system prompt says "start simple" but doesn't define it. This is the main **quality** weakness so far |
| **F3. Fast.** | First word in 1.0s (median), full reply 7.7s (p95), 0 real model failures | Speed isn't a problem with this model |
| **F4. Free-tier daily quota is a production risk.** | The run stopped after ~50 requests: "free-models-per-day" limit. A full eval needs ~70–80 requests (bot + judge) | **The chatbot itself would also stop working after ~50 messages a day**, for everyone using this API key. This is the main **operational** risk |

### Enhancement backlog (driven by the metrics)

| Priority | Enhancement | Fixes | Metric that should move | Effort |
|---|---|---|---|---|
| 1 | Prompt rule for beginners: when the student says they're a beginner or gives an age, keep it short (~150 words), no formulas unless asked, one analogy, then offer to go deeper | F2 | Clarity on the `clarity` cases 3 → 4+; rule checks 88% → 100% | Small |
| 2 | Handle quota and rate-limit errors properly: a clear "daily limit reached, try tomorrow" message in the UI (via proper error events), instead of the generic error | F4 | User-facing failure handling (add an eval case once this exists) | Medium |
| 3 | Decide on the OpenRouter quota: adding $10 of credit raises the free-model limit to 1,000 requests a day (free models still cost $0 per call), or keep the free tier and run evals in parts (`--category`, `--resume`) | F4 | Lets a full eval finish in one go; lets real use go past ~50 messages a day | Owner's decision |
| n/a | Re-evaluate after the resume finishes: memory, honesty and role results may add items here | n/a | n/a | n/a |

**Workflow for each enhancement:** make the change, then `python -m evals.run --label <change>`,
then check "vs previous" in the report, then keep the change if the target metric improved and
nothing else got worse.
