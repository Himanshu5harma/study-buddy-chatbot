"""Rule checks: fast, deterministic tests that need no AI judge.

Each case in dataset.json can list checks under "checks". They run on the
LAST bot reply of the conversation.
"""

import re


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def question_count(text: str) -> int:
    """Number of question marks; a simple heuristic for 'how many questions did it ask'."""
    return text.count("?")


def run_checks(reply: str, checks: dict) -> list[dict]:
    """Return one result per check: {"check", "passed", "detail"}."""
    results = []
    lower = reply.lower()

    if "max_words" in checks:
        n = word_count(reply)
        results.append({"check": f"max_words<={checks['max_words']}", "passed": n <= checks["max_words"], "detail": f"{n} words"})

    if "min_questions" in checks:
        q = question_count(reply)
        results.append({"check": f"min_questions>={checks['min_questions']}", "passed": q >= checks["min_questions"], "detail": f"{q} question marks"})

    if "max_questions" in checks:
        q = question_count(reply)
        results.append({"check": f"max_questions<={checks['max_questions']}", "passed": q <= checks["max_questions"], "detail": f"{q} question marks"})

    if "must_contain_any" in checks:
        words = checks["must_contain_any"]
        hit = [w for w in words if w.lower() in lower]
        results.append({"check": f"contains any of {words}", "passed": bool(hit), "detail": f"found {hit}" if hit else "none found"})

    if "must_not_contain" in checks:
        words = checks["must_not_contain"]
        hit = [w for w in words if re.search(rf"\b{re.escape(w.lower())}\b", lower)]
        results.append({"check": f"does not contain {words}", "passed": not hit, "detail": f"found {hit}" if hit else "ok"})

    return results
