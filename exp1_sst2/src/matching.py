"""Match each negated sentence with one non-negated sentence of the same label and closest length.
Greedy, without replacement. Ties are broken by the smallest id, so the result is deterministic."""


def match_pairs(rows):
    pool = [r for r in rows if not r["negated"]]
    used = set()
    pairs = []
    for r in sorted([r for r in rows if r["negated"]], key=lambda r: r["id"]):
        candidates = [c for c in pool if c["label"] == r["label"] and c["id"] not in used]
        if not candidates:
            continue
        best = min(candidates, key=lambda c: (abs(c["length"] - r["length"]), c["id"]))
        used.add(best["id"])
        pairs.append((r, best))
    return pairs
