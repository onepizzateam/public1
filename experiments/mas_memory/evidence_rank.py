"""Annotation-blind ranking of candidate removals from partitioned memory."""
from collections import Counter
import math
import re


def terms(text):
    return set(re.findall(r"[a-z][a-z0-9]{2,}", text.lower()))


def rank_records(request, records, *, bridge=False):
    """Accept only a request and a mapping of ID to (store, visible text)."""
    words = {rid: terms(value[1]) for rid, value in records.items()}
    counts = Counter(word for vocabulary in words.values() for word in vocabulary)
    weights = {word: math.log((len(words) + 1) / (freq + 1)) for word, freq in counts.items()}
    query = terms(request)
    relevance = {rid: sum(weights[word] for word in sorted(vocabulary & query))
                 for rid, vocabulary in words.items()}
    if bridge:
        transfer = {}
        for rid, vocabulary in words.items():
            strongest = 0.0
            for other, other_words in words.items():
                if records[rid][0] == records[other][0] or not relevance[other]:
                    continue
                shared = sorted((vocabulary & other_words) - query)
                overlap = sum(weights[word] for word in shared)
                strongest = max(strongest, relevance[other] * overlap / (1 + overlap))
            transfer[rid] = strongest
        relevance = {rid: score + transfer[rid] for rid, score in relevance.items()}
    return sorted(records, key=lambda rid: (-relevance[rid], rid))
