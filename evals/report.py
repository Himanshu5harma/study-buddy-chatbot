"""Turn raw eval results into a Markdown report + JSON, and keep a run history.

Each report answers three questions:
  1. How good is the bot?            -> scorecard vs targets
  2. Where exactly does it fail?     -> weakest cases with the judge's reasoning
  3. What should we change next?     -> enhancements derived from metrics below target
"""

import hashlib
import json
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

from app.prompts import STUDY_BUDDY_SYSTEM_PROMPT
from evals.metrics import ALL_METRICS, OPS_METRICS, QUALITY_METRICS, format_target, format_value, meets_target


def _git_version() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def _normalize(metric: str, score) -> float | None:
    """Map any score to 0..1 so categories can be compared (pass=1, fail=0, 1-5 -> 0..1)."""
    if score is None:
        return None
    if QUALITY_METRICS[metric].kind == "scale":
        return (float(score) - 1) / 4
    return 1.0 if score else 0.0


def compute_summary(results: list[dict]) -> dict:
    """Aggregate per-case results into one value per metric."""
    summary: dict[str, dict] = {}
    for key, metric in QUALITY_METRICS.items():
        vals = [r["scores"][key]["score"] for r in results if key in r["scores"] and r["scores"][key]["score"] is not None]
        if vals:
            value = statistics.mean(float(v) for v in vals) if metric.kind == "scale" else sum(1 for v in vals if v) / len(vals)
            summary[key] = {"value": value, "n": len(vals)}

    ok_timings = [t for r in results for t in r["timings"] if t.get("ok")]
    # Daily-quota errors are an account limit, not model unreliability, so they don't count as failures.
    all_turns = [t for r in results for t in r["timings"] if not t.get("quota")]
    checks = [c for r in results for c in r["checks"]]
    words = [r["words"] for r in results if "words" in r]
    if checks:
        summary["rule_checks"] = {"value": sum(c["passed"] for c in checks) / len(checks), "n": len(checks)}
    if ok_timings:
        summary["ttft_p50"] = {"value": statistics.median(t["ttft"] for t in ok_timings), "n": len(ok_timings)}
        summary["total_p95"] = {"value": _percentile([t["total"] for t in ok_timings], 0.95), "n": len(ok_timings)}
    if all_turns:
        summary["failure_rate"] = {"value": sum(1 for t in all_turns if not t.get("ok")) / len(all_turns), "n": len(all_turns)}
    if words:
        summary["avg_words"] = {"value": statistics.mean(words), "n": len(words)}
    for key, item in summary.items():
        item["meets_target"] = meets_target(ALL_METRICS[key], item["value"])
    return summary


def _is_full_run(run: dict) -> bool:
    """A comparable run: every case, all of them finished."""
    return not any((run.get("filters") or {}).values()) and run.get("complete", True)


def _unfinished(results: list[dict]) -> list[dict]:
    return [r for r in results if r["error"] or any(v["score"] is None for v in r["scores"].values())]


def _previous_report(reports_dir: Path, current: dict) -> dict | None:
    """Latest earlier FULL run on the same dataset version (partial runs aren't comparable)."""
    if not _is_full_run(current):
        return None
    for p in sorted(reports_dir.glob("*.json"), reverse=True):
        d = json.loads(p.read_text(encoding="utf-8"))
        if p.stem != current["run_id"] and _is_full_run(d["run"]) and d["run"]["dataset_version"] == current["dataset_version"]:
            return d
    return None


def _excerpt(text: str, n: int = 350) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " …"


def build_markdown(run: dict, summary: dict, results: list[dict], previous: dict | None) -> str:
    lines = [f"# Eval report: {run['run_id']}", ""]
    unfinished = _unfinished(results)
    if unfinished:
        ids = ", ".join("`" + r["id"] + "`" for r in unfinished)
        lines += [
            f"> ⚠️ **Incomplete run:** {len(unfinished)} of {len(results)} cases didn't finish "
            f"({ids}). Scores below cover only the finished cases. "
            f"Finish it with `python -m evals.run --resume evals/reports/{run['run_id']}.json`.",
            "",
        ]
    lines += [
        "| Setting | Value |", "|---|---|",
        f"| Date | {run['date']} |",
        f"| Bot model | `{run['bot_model']}` |",
        f"| Judge | `{run['judge_model']}` (backup `{run['judge_fallback']}`) |",
        f"| Code version | `{run['git']}` |",
        f"| System prompt hash | `{run['prompt_hash']}` |",
        f"| Dataset | v{run['dataset_version']}, {run['cases']} cases |",
        f"| Temperature / max tokens / history tokens | {run['temperature']} / {run['max_tokens']} / {run['max_history_tokens']} |",
        f"| Run time | {run['duration_s']}s |",
        "",
    ]

    def table(metrics: dict) -> list[str]:
        out = ["| Metric | Score | Target | Status | Samples | vs previous |", "|---|---|---|---|---|---|"]
        for key, metric in metrics.items():
            if key not in summary:
                continue
            s = summary[key]
            delta = ""
            if previous and key in previous.get("summary", {}):
                diff = s["value"] - previous["summary"][key]["value"]
                if metric.kind in ("bool", "percent"):
                    delta = f"{diff * 100:+.0f} pts"
                elif metric.kind == "scale":
                    delta = f"{diff:+.2f}"
                elif metric.kind == "seconds":
                    delta = f"{diff:+.1f}s"
                else:
                    delta = f"{diff:+.0f}"
            status = "✅ on target" if s["meets_target"] else "❌ below target"
            out.append(f"| {metric.label} | **{format_value(metric, s['value'])}** | {format_target(metric)} | {status} | {s['n']} | {delta} |")
        return out

    lines += ["## Quality scorecard (AI judge)", ""] + table(QUALITY_METRICS) + [""]
    lines += ["## Speed, reliability & rule checks", ""] + table(OPS_METRICS) + [""]
    if previous:
        lines += [f"_\"vs previous\" compares with run `{previous['run']['run_id']}` (bot `{previous['run']['bot_model']}`)._", ""]

    # Per-category view
    lines += ["## By category", "", "| Category | Cases | Avg score (0-100) | Errors |", "|---|---|---|---|"]
    cats: dict[str, list] = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r)
    for cat, rs in cats.items():
        norm = [n for r in rs for k, v in r["scores"].items() if (n := _normalize(k, v["score"])) is not None]
        avg = f"{statistics.mean(norm) * 100:.0f}" if norm else "n/a"
        lines.append(f"| {cat} | {len(rs)} | {avg} | {sum(1 for r in rs if r['error'])} |")
    lines.append("")

    # Enhancements derived from metrics
    lines += ["## Recommended enhancements (from metrics below target)", ""]
    misses = [(k, s) for k, s in summary.items() if not s["meets_target"]]
    if misses:
        for key, s in misses:
            m = ALL_METRICS[key]
            lines.append(f"- **{m.label}** is {format_value(m, s['value'])} (target {format_target(m)}): {m.if_low}")
    else:
        lines.append("- All metrics are on target. Next: add harder cases to the dataset so the evals keep finding weaknesses.")
    lines.append("")

    # Weakest cases with evidence
    lines += ["## Failures & weakest answers (evidence)", ""]
    weak = []
    for r in results:
        for k, v in r["scores"].items():
            n = _normalize(k, v["score"])
            if n is not None and n < 0.75:
                weak.append((n, r, k, v))
    weak.sort(key=lambda x: x[0])
    if not weak:
        lines.append("_No judged answer scored below 75%._")
    for n, r, k, v in weak[:12]:
        lines += [
            f"### `{r['id']}`: {ALL_METRICS[k].label} = {v['score']}",
            f"- **Student's last message:** {_excerpt(r['conversation'][-2]['content'], 200)}",
            f"- **Bot reply:** {_excerpt(r['conversation'][-1]['content'])}",
            f"- **Judge's reasoning:** {_excerpt(str(v['comment']), 500)}",
            "",
        ]

    failed_checks = [(r["id"], c) for r in results for c in r["checks"] if not c["passed"]]
    lines += ["## Failed rule checks", ""]
    lines += [f"- `{cid}`: {c['check']} ({c['detail']})" for cid, c in failed_checks] or ["_None._"]
    lines.append("")

    errors = [r for r in results if r["error"]]
    judge_errors = [(r["id"], k, v["comment"]) for r in results for k, v in r["scores"].items() if v["score"] is None]
    lines += ["## Errors", ""]
    lines += [f"- Bot failed on `{r['id']}`: {r['error']}" for r in errors]
    lines += [f"- Judge failed on `{cid}` / {k}: {c}" for cid, k, c in judge_errors]
    if not errors and not judge_errors:
        lines.append("_None._")
    lines += ["", "_Full transcripts and judge comments are in the matching .json file._", ""]
    return "\n".join(lines)


def update_history(reports_dir: Path) -> None:
    """Rebuild HISTORY.md: one row per run, so trends are visible at a glance."""
    keys = ["correctness", "clarity", "tutor_behavior", "quiz_grading", "memory", "honesty", "role_adherence",
            "rule_checks", "ttft_p50", "failure_rate"]
    header = "| Run | Bot model | " + " | ".join(ALL_METRICS[k].label for k in keys) + " |"
    lines = ["# Eval history", "", "One row per eval run (newest last). Click a run for the full report.", "",
             header, "|" + "---|" * (len(keys) + 2)]
    for p in sorted(reports_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cells = []
        for k in keys:
            s = d["summary"].get(k)
            cells.append(format_value(ALL_METRICS[k], s["value"]) + ("" if s["meets_target"] else " ❌") if s else "")
        note = "" if d["run"].get("complete", True) else " ⚠️ incomplete"
        lines.append(f"| [{d['run']['run_id']}]({p.stem}.md){note} | `{d['run']['bot_model']}` | " + " | ".join(cells) + " |")
    (reports_dir / "HISTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(run_info: dict, results: list[dict], reports_dir: Path, run_id: str | None = None) -> Path:
    """Write <run_id>.md + .json and refresh HISTORY.md. Pass run_id to overwrite a resumed run."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    slug = run_info.get("label") or run_info["bot_model"].split("/")[-1].split(":")[0]
    run_id = run_id or f"{now:%Y-%m-%d_%H%M}_{slug}"
    run = {**run_info, "run_id": run_id, "date": f"{now:%Y-%m-%d %H:%M}", "git": _git_version(),
           "prompt_hash": hashlib.sha256(STUDY_BUDDY_SYSTEM_PROMPT.encode()).hexdigest()[:8],
           "complete": not _unfinished(results)}
    summary = compute_summary(results)
    previous = _previous_report(reports_dir, run)

    (reports_dir / f"{run_id}.json").write_text(
        json.dumps({"run": run, "summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = reports_dir / f"{run_id}.md"
    md_path.write_text(build_markdown(run, summary, results, previous), encoding="utf-8")
    update_history(reports_dir)
    return md_path
