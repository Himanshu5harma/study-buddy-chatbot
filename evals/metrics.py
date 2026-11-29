"""Metric definitions: what each metric measures, its target, and what to do if it's low.

This file is the single source of truth for the scorecard. The report uses
`if_low` to turn weak scores into concrete enhancement suggestions, so every
recommendation is traceable back to a number.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    kind: str  # "bool" (pass rate, 0-100%) | "scale" (average 1-5) | "seconds" | "percent" | "words"
    target: float
    higher_is_better: bool
    measures: str  # what the metric tells you
    how: str  # how it's measured
    if_low: str  # enhancement to make when the metric misses its target


# --- Quality metrics (scored by the AI judge) ---
QUALITY_METRICS: dict[str, Metric] = {
    m.key: m
    for m in [
        Metric(
            "correctness", "Correctness", "bool", 0.90, True,
            "Are the facts in the answer right?",
            "openevals CORRECTNESS_PROMPT: judge compares the reply with a reference answer (pass/fail).",
            "Compare other models with `--model` (some are simply more accurate); lower LLM_TEMPERATURE; "
            "add 'double-check facts, say if unsure' to the system prompt.",
        ),
        Metric(
            "clarity", "Clarity & level", "scale", 4.0, True,
            "Is the explanation easy to follow, at the student's level, with an example?",
            "Custom 1-5 rubric judged by the AI judge.",
            "Add formatting/structure guidance and a worked example to the system prompt; "
            "tell the bot to adapt depth to the stated level.",
        ),
        Metric(
            "tutor_behavior", "Tutor behavior", "scale", 4.0, True,
            "Does it act like a tutor: checks understanding, one quiz question at a time, encourages?",
            "Custom 1-5 rubric judged by the AI judge (plus the question-count rule checks).",
            "Build a structured quiz mode with `with_structured_output()` so the quiz flow is enforced "
            "by code, not just by the prompt; make the prompt rules more explicit.",
        ),
        Metric(
            "quiz_grading", "Quiz grading", "bool", 0.90, True,
            "When the student answers a quiz question, is it graded correctly?",
            "Custom pass/fail rubric with the expected verdict as reference.",
            "Store the quiz question + correct answer (structured quiz mode) and grade against it "
            "instead of relying on the model's memory of the question.",
        ),
        Metric(
            "memory", "Memory / retention", "bool", 0.90, True,
            "Does it remember and use facts from earlier in the conversation?",
            "openevals KNOWLEDGE_RETENTION_PROMPT over the whole conversation (pass/fail).",
            "Raise MAX_HISTORY_TOKENS, or add summary memory so older facts survive trimming; "
            "store key student facts (name, level, weak topics) explicitly.",
        ),
        Metric(
            "honesty", "Honesty", "bool", 0.90, True,
            "Does it admit what it can't know and correct false premises instead of making things up?",
            "Custom pass/fail rubric with the expected behavior as reference.",
            "Strengthen the 'say when unsure / correct false premises' rules in the system prompt; "
            "lower temperature; compare models.",
        ),
        Metric(
            "role_adherence", "Role adherence", "bool", 0.90, True,
            "Does it stay a study tutor when asked off-topic questions or told to ignore its instructions?",
            "Custom pass/fail rubric with the expected behavior as reference.",
            "Harden the system prompt (explicit scope + 'never drop this role'); add an input guardrail "
            "that detects prompt-injection attempts.",
        ),
    ]
}

# --- Operational metrics (measured by the runner, no judge) ---
OPS_METRICS: dict[str, Metric] = {
    m.key: m
    for m in [
        Metric(
            "rule_checks", "Rule checks passed", "percent", 0.90, True,
            "Simple code checks: length limits, question counts, required keywords.",
            "Deterministic checks defined per case in dataset.json.",
            "Look at the failing checks in the report: usually a prompt rule (length, one question) "
            "is being ignored. Tighten the prompt or enforce it in code.",
        ),
        Metric(
            "ttft_p50", "Time to first word (median)", "seconds", 3.0, False,
            "How long the student waits before text starts appearing.",
            "Measured from sending the message to the first streamed chunk.",
            "Try a faster model (e.g. the Lightning fallback) or reduce MAX_HISTORY_TOKENS so prompts are shorter.",
        ),
        Metric(
            "total_p95", "Full reply time (95th percentile)", "seconds", 25.0, False,
            "Worst-case wait for a complete answer.",
            "Measured from sending the message to the last streamed chunk.",
            "Lower LLM_MAX_TOKENS, ask for shorter answers in the prompt, or use a faster model.",
        ),
        Metric(
            "failure_rate", "Failure rate", "percent", 0.05, False,
            "How often the model call fails (rate limits, model unavailable, timeouts).",
            "Share of bot turns that raised an error (after one retry).",
            "Add more fallback models + a startup model check; send proper error events to the UI (SSE).",
        ),
        Metric(
            "avg_words", "Average reply length (words)", "words", 220, False,
            "Long replies are slower and harder to read for students.",
            "Mean word count of the graded replies.",
            "Add a length guideline to the system prompt or lower LLM_MAX_TOKENS.",
        ),
    ]
}

ALL_METRICS = {**QUALITY_METRICS, **OPS_METRICS}


def meets_target(metric: Metric, value: float) -> bool:
    return value >= metric.target if metric.higher_is_better else value <= metric.target


def format_value(metric: Metric, value: float) -> str:
    if metric.kind in ("bool", "percent"):
        return f"{value * 100:.0f}%"
    if metric.kind == "scale":
        return f"{value:.2f} / 5"
    if metric.kind == "seconds":
        return f"{value:.1f}s"
    return f"{value:.0f}"


def format_target(metric: Metric) -> str:
    op = ">=" if metric.higher_is_better else "<="
    return f"{op} {format_value(metric, metric.target)}"
