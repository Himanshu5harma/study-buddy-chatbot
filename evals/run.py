"""Run the Study Buddy evals and write a report.

Usage (from the project folder, with the venv active):
    python -m evals.run                                  # full run with the model from .env
    python -m evals.run --model nvidia/nemotron-3.5-lightning:free --label lightning
    python -m evals.run --category memory --category quiz   # only some categories
    python -m evals.run --case fact-binary-search           # a single case

How it works, per case:
  1. Play the scripted conversation against the REAL ChatService (same prompt,
     memory and trimming as production), using an in-memory database.
  2. Time every reply (time to first chunk, total time) and record failures.
  3. Run the rule checks on the last reply.
  4. Ask the AI judge to score the metrics listed for that case.
Then aggregate everything into evals/reports/<timestamp>_<label>.md (+ .json).

The bot model is called WITHOUT the fallback model, so the scores belong to
exactly one model. Use --with-fallback to test the production setup instead.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.chat_service import ChatService
from app.config import get_settings
from app.llm import _make_model, build_chat_model
from app.memory import SQLiteStore
from evals.checks import run_checks, word_count
from evals.judges import JUDGE_SPECS, build_evaluators, make_judge_model
from evals.report import write_report

EVALS_DIR = Path(__file__).parent
DEFAULT_JUDGE = "particle-ai/particle-1:free"
DEFAULT_JUDGE_FALLBACK = "recursive/flint-v1.0:free"
QUOTA_SKIPPED = "skipped: daily free-model quota reached"


def is_quota_error(message: str) -> bool:
    """OpenRouter's daily cap on free-model requests (resets daily); not a model failure."""
    return "free-models-per-day" in message or message.startswith(QUOTA_SKIPPED)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Study Buddy evals")
    p.add_argument("--model", help="Bot model to evaluate (default: LLM_MODEL from .env)")
    p.add_argument("--with-fallback", action="store_true", help="Use the production primary+fallback setup")
    p.add_argument("--judge", default=DEFAULT_JUDGE, help="Judge model")
    p.add_argument("--judge-fallback", default=DEFAULT_JUDGE_FALLBACK, help="Judge used if the main judge fails")
    p.add_argument("--category", action="append", help="Only run these categories (repeatable)")
    p.add_argument("--case", action="append", help="Only run these case ids (repeatable)")
    p.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between model calls (free-tier rate limits)")
    p.add_argument("--label", default="", help="Short name for this run, used in the report file name")
    p.add_argument("--resume", type=Path, help="Report .json of an unfinished run: re-run only its failed/skipped "
                                                 "cases and update that same report")
    return p.parse_args()


def load_cases(args) -> tuple[dict, list[dict]]:
    data = json.loads((EVALS_DIR / "dataset.json").read_text(encoding="utf-8"))
    cases = data["cases"]
    if args.category:
        cases = [c for c in cases if c["category"] in args.category]
    if args.case:
        cases = [c for c in cases if c["id"] in args.case]
    return data, cases


def as_text(conversation: list[dict]) -> str:
    """Format a conversation for the judge prompt."""
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in conversation)


async def play_conversation(svc: ChatService, case: dict, delay: float) -> tuple[list[dict], list[dict], str | None]:
    """Send each scripted user turn to the bot. Returns (conversation, timings, error)."""
    conversation, timings = [], []
    session = f"eval-{case['id']}"
    for turn in case["turns"]:
        conversation.append({"role": "user", "content": turn})
        last_error = None
        for attempt in range(2):  # one retry, e.g. after a rate limit
            start, first, parts = time.perf_counter(), None, []
            try:
                async for chunk in svc.stream(session, turn):
                    if first is None and chunk:
                        first = time.perf_counter()
                    parts.append(chunk)
                reply = "".join(parts)
                if not reply.strip():
                    raise RuntimeError("empty reply")
                end = time.perf_counter()
                timings.append({"ttft": (first or end) - start, "total": end - start, "ok": True})
                conversation.append({"role": "assistant", "content": reply})
                last_error = None
                break
            except Exception as e:  # noqa: BLE001 - we want to record any failure
                last_error = f"{type(e).__name__}: {str(e)[:200]}"
                quota = is_quota_error(last_error)
                timings.append({"ok": False, "error": last_error, "quota": quota})
                if quota:  # retrying won't help until the daily quota resets
                    return conversation, timings, last_error
                await asyncio.sleep(10)
        if last_error:
            return conversation, timings, last_error
        await asyncio.sleep(delay)
    return conversation, timings, None


async def judge_case(case: dict, conversation: list[dict], evaluators: dict, fallback_evaluators: dict, delay: float) -> dict:
    """Score every metric listed for this case. Falls back to the backup judge on errors."""
    reply = conversation[-1]["content"]
    before = as_text(conversation[:-1])
    scores = {}
    for metric in case["evals"]:
        _, _, needs = JUDGE_SPECS[metric]
        if needs == "conversation":
            kwargs = {"outputs": conversation}
        else:
            kwargs = {"inputs": before, "outputs": reply, "reference_outputs": case.get("reference", "")}
        result = None
        for judge_name, evs in (("main", evaluators), ("fallback", fallback_evaluators)):
            try:
                r = await evs[metric](**kwargs)
                result = {"score": r["score"], "comment": r.get("comment", ""), "judge": judge_name}
                break
            except Exception as e:  # noqa: BLE001
                result = {"score": None, "comment": f"judge error: {type(e).__name__}: {str(e)[:150]}", "judge": judge_name}
                await asyncio.sleep(3)
        scores[metric] = result
        await asyncio.sleep(delay / 2)
    return scores


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles + emoji
    args = parse_args()
    settings = get_settings()
    data, cases = load_cases(args)

    previous, run_id = None, None
    if args.resume:
        # Finish an earlier run: same model/judge settings, only the unfinished cases.
        previous = json.loads(args.resume.read_text(encoding="utf-8"))
        prev_run = previous["run"]
        run_id = prev_run["run_id"]
        args.with_fallback = prev_run["bot_model"].endswith("(+fallback)")
        args.model = prev_run["bot_model"].replace(" (+fallback)", "")
        args.judge, args.judge_fallback, args.label = prev_run["judge_model"], prev_run["judge_fallback"], prev_run["label"]
        args.category, args.case = prev_run["filters"]["category"], prev_run["filters"]["case"]
        data, cases = load_cases(args)
        unfinished = {r["id"] for r in previous["results"]
                      if r["error"] or any(v["score"] is None for v in r["scores"].values())}
        cases = [c for c in cases if c["id"] in unfinished]
        if not cases:
            sys.exit(f"Nothing to resume: every case in {args.resume.name} already finished.")
    if not cases:
        sys.exit("No cases matched the filters.")

    model_name = args.model or settings.llm_model
    bot = build_chat_model(settings) if args.with_fallback else _make_model(settings, model_name)
    evaluators = build_evaluators(make_judge_model(settings, args.judge))
    fallback_evaluators = build_evaluators(make_judge_model(settings, args.judge_fallback))

    action = f"Resuming {run_id}:" if previous else "Evaluating"
    print(f"{action} {model_name}{' (+fallback)' if args.with_fallback else ''} on {len(cases)} cases, judge={args.judge}\n")
    results = []
    quota_hit = False
    run_start = time.perf_counter()
    for i, case in enumerate(cases, 1):
        if quota_hit:  # don't keep hammering the API; mark the rest for --resume
            results.append({"id": case["id"], "category": case["category"], "conversation": [], "timings": [],
                            "error": QUOTA_SKIPPED, "checks": [], "scores": {}})
            print(f"[{i:2}/{len(cases)}] {case['id']:<28} SKIPPED (daily quota)")
            continue
        store = SQLiteStore(":memory:")  # fresh memory for every case
        svc = ChatService(bot, store, settings.max_history_tokens)
        conversation, timings, error = await play_conversation(svc, case, args.delay)
        store.close()

        result = {"id": case["id"], "category": case["category"], "conversation": conversation,
                  "timings": timings, "error": error, "checks": [], "scores": {}}
        if not error:
            reply = conversation[-1]["content"]
            result["words"] = word_count(reply)
            result["checks"] = run_checks(reply, case.get("checks", {}))
            result["scores"] = await judge_case(case, conversation, evaluators, fallback_evaluators, args.delay)

        status = "ERROR " + error if error else " ".join(
            f"{k}={v['score']}" for k, v in result["scores"].items()
        ) + f" | checks {sum(c['passed'] for c in result['checks'])}/{len(result['checks'])}"
        print(f"[{i:2}/{len(cases)}] {case['id']:<28} {status}")
        results.append(result)
        judge_quota = any(is_quota_error(str(v["comment"])) for v in result["scores"].values() if v["score"] is None)
        if (error and is_quota_error(error)) or judge_quota:
            quota_hit = True
            print("\nDaily free-model quota reached; skipping the remaining cases.")

    if previous:
        # Merge: replace the unfinished cases, keep everything else, preserve dataset order.
        new = {r["id"]: r for r in results}
        results = [new.get(r["id"], r) for r in previous["results"]]

    run_info = {
        "bot_model": model_name + (" (+fallback)" if args.with_fallback else ""),
        "judge_model": args.judge,
        "judge_fallback": args.judge_fallback,
        "dataset_version": data["version"],
        "cases": len(cases),
        "filters": {"category": args.category, "case": args.case},
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "max_history_tokens": settings.max_history_tokens,
        "duration_s": round(time.perf_counter() - run_start + (previous["run"]["duration_s"] if previous else 0), 1),
        "label": args.label,
    }
    md_path = write_report(run_info, results, EVALS_DIR / "reports", run_id=run_id)
    print(f"\nReport written to {md_path}")
    if any(r["error"] for r in results):
        json_path = md_path.with_suffix(".json").relative_to(Path.cwd()) if md_path.is_relative_to(Path.cwd()) else md_path.with_suffix(".json")
        print(f"Some cases didn't finish. When the quota resets, run:\n  python -m evals.run --resume {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
