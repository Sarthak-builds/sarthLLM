# Task metrics for the cleanup model: exact match, CER, over-editing, number preservation, failures.
import re

TASKS = ["punctuation", "typos", "spacing", "combined", "identity"]


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def char_error_rate(prediction, reference):
    if not reference:
        return 0.0 if not prediction else 1.0
    return levenshtein(prediction, reference) / len(reference)


def digits(text):
    return "".join(char for char in text if char.isdigit())


def has_repetition_loop(text, n=3, repeats=3):
    words = text.split()
    for size in range(1, n + 1):
        for start in range(len(words) - size * repeats + 1):
            block = words[start : start + size]
            if all(
                words[start + k * size : start + (k + 1) * size] == block for k in range(repeats)
            ):
                return True
    return False


def is_failure(prediction, reference, saw_eos=True):
    length_ratio = len(prediction) / max(len(reference), 1)
    return (not saw_eos) or has_repetition_loop(prediction) or not 0.9 <= length_ratio <= 1.1


def guard_edit(source, prediction, saw_eos, length_range=(0.6, 1.5), max_change=0.5):
    """Safety net for the Editor: an edit should stay close to its input. Returns (text, guarded);
    when the output ran on, looped, changed size wildly or rewrote most characters, the input is
    returned unchanged, so the Editor is never worse than doing nothing."""
    ratio = len(prediction) / max(len(source), 1)
    bad = (
        not saw_eos
        or not prediction.strip()
        or has_repetition_loop(prediction)
        or not length_range[0] <= ratio <= length_range[1]
        or char_error_rate(prediction, source) > max_change
    )
    return (source, True) if bad else (prediction, False)


def rule_based_fix(task, text):
    """A small deterministic baseline: spacing cleanup only (other tasks stay copy-only)."""
    if task not in ("spacing", "combined"):
        return text
    fixed = re.sub(r"-\n", "", text)
    fixed = re.sub(r"\s+", " ", fixed).strip()
    return fixed


def summarize(pairs):
    """pairs: list of dicts with prediction, reference, source, task, saw_eos."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    exact = sum(p["prediction"].strip() == p["reference"].strip() for p in pairs) / n
    cer = sum(char_error_rate(p["prediction"], p["reference"]) for p in pairs) / n
    numbers = sum(digits(p["prediction"]) == digits(p["source"]) for p in pairs) / n
    failures = (
        sum(is_failure(p["prediction"], p["reference"], p.get("saw_eos", True)) for p in pairs) / n
    )
    result = {
        "n": n,
        "exact_match": exact,
        "cer": cer,
        "number_preservation": numbers,
        "failure_rate": failures,
    }
    identity = [p for p in pairs if p["task"] == "identity"]
    if identity:
        result["over_edit_rate"] = sum(
            p["prediction"].strip() != p["source"].strip() for p in identity
        ) / len(identity)
    return result


def evaluate_rows(rows, predictions, saw_eos=None):
    saw_eos = saw_eos or [True] * len(rows)
    by_task = {}
    for task in TASKS:
        pairs = [
            {
                "prediction": prediction,
                "reference": row["output"],
                "source": row["input"],
                "task": row["task"],
                "saw_eos": eos,
            }
            for row, prediction, eos in zip(rows, predictions, saw_eos)
            if row["task"] == task
        ]
        if pairs:
            by_task[task] = summarize(pairs)

    all_pairs = [
        {
            "prediction": prediction,
            "reference": row["output"],
            "source": row["input"],
            "task": row["task"],
            "saw_eos": eos,
        }
        for row, prediction, eos in zip(rows, predictions, saw_eos)
    ]
    copy_pairs = [
        {
            "prediction": row["input"],
            "reference": row["output"],
            "source": row["input"],
            "task": row["task"],
            "saw_eos": True,
        }
        for row in rows
    ]
    rule_pairs = [
        {
            "prediction": rule_based_fix(row["task"], row["input"]),
            "reference": row["output"],
            "source": row["input"],
            "task": row["task"],
            "saw_eos": True,
        }
        for row in rows
    ]
    return {
        "model": summarize(all_pairs),
        "baseline_copy": summarize(copy_pairs),
        "baseline_rule": summarize(rule_pairs),
        "by_task": by_task,
    }
