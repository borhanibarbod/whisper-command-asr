"""Corpus metrics adapted from the Voice Action evaluation runners."""

import re


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def normalize(text, corpus):
    # Historical SLURP scorer: lower-case, punctuation -> spaces. EdAcc uses the
    # same transparent project scorer after removing annotated non-speech tags.
    if corpus == "EdAcc":
        text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def score(row, prediction):
    ref, hyp = (
        normalize(row["reference"], row["corpus"]),
        normalize(prediction, row["corpus"]),
    )
    out = {
        "word_edits": distance(ref, hyp),
        "ref_words": len(ref),
        "char_edits": distance(" ".join(ref), " ".join(hyp)),
        "ref_chars": len(" ".join(ref)),
        "empty_reference": not bool(ref),
    }
    if row["corpus"] == "SLURP":
        spans = [normalize(e, "SLURP") for e in row.get("entities", [])]
        spans = [e for e in spans if e]

        def contains(s):
            return any(hyp[i : i + len(s)] == s for i in range(len(hyp) - len(s) + 1))

        out.update(
            entity_misses=sum(not contains(s) for s in spans), entity_total=len(spans)
        )
    return out


def evaluate(rows, corpus):
    totals = {name: {} for name in ("baseline", "adapted")}
    seen = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(field), str) for field in ("id", "reference", *totals)
        ):
            raise ValueError(
                f"Row {i} requires string id, reference, baseline and adapted"
            )
        key = row["id"].strip()
        if not key or key in seen:
            raise ValueError(f"Empty or duplicate id at row {i}")
        seen.add(key)
        entities = row.get("entities", [])
        if not isinstance(entities, list) or not all(
            isinstance(x, str) for x in entities
        ):
            raise ValueError(f"Invalid entities at row {i}")
        for name, counts in totals.items():
            for field, value in score(dict(row, corpus=corpus), row[name]).items():
                counts[field] = counts.get(field, 0) + value
    if not seen or not totals["baseline"]["ref_words"]:
        raise ValueError("At least one reference word is required")
    for counts in totals.values():
        counts["wer"] = counts["word_edits"] / counts["ref_words"]
        counts["cer"] = counts["char_edits"] / counts["ref_chars"]
        if counts.get("entity_total"):
            counts["entity_miss_rate"] = (
                counts["entity_misses"] / counts["entity_total"]
            )
    return dict(
        corpus=corpus,
        recordings=len(seen),
        **totals,
        delta_wer_pp=100 * (totals["adapted"]["wer"] - totals["baseline"]["wer"]),
    )
