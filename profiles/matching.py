"""Rank suggestions. Cosine similarity is not a probability."""
from collections import Counter


def rank(voices, gallery):
    suggestions = {}
    for label, samples in voices.items():
        if not gallery or not samples:
            continue
        scores = []
        for pid, (name, vectors) in gallery.items():
            # One vote per excerpt. Repeated enrollment must not count as more votes.
            matches = [max(sum(a*b for a, b in zip(v, ref)) for ref in vectors)
                       for v, _, _ in samples]
            scores.append((sum(matches)/len(matches), pid, name, min(matches)))
        scores.sort(reverse=True)
        top, pid, name, weakest = scores[0]
        margin = top - scores[1][0] if len(scores) > 1 else top
        if top >= 0.5 and margin >= 0.1 and weakest >= 0.35:
            suggestions[label] = (pid, name)
    counts = Counter(name for _, name in suggestions.values())
    ambiguous = Counter(name for name, _ in gallery.values())
    return {label: entry for label, entry in suggestions.items()
            if counts[entry[1]] == 1 and ambiguous[entry[1]] == 1}
