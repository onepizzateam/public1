"""Select a fixed-size removal using bounded reader feedback."""
from itertools import combinations


def choose_cut(ranking, probe, insufficient):
    """Probe returns two decoded choices per candidate view."""
    budget = min(2, len(ranking))
    lexical = tuple(ranking[:budget])
    if len(ranking) <= budget:
        return lexical, {"reason": "only_cut", "probes": 0}

    reference, = probe([()])
    if len(reference) != 2 or reference[0] in (None, insufficient) or reference[0] != reference[1]:
        return lexical, {"reason": "unstable_reference", "probes": 1}

    def suppresses(answers):
        return len(answers) == 2 and all(answer not in (None, reference[0]) for answer in answers)

    lexical_answers, = probe([lexical])
    if suppresses(lexical_answers):
        return lexical, {"reason": "lexical_suppresses", "probes": 2}

    alternatives = list(combinations(ranking[:6], budget))[1:]
    outcomes = probe(alternatives)
    if len(outcomes) != len(alternatives):
        raise RuntimeError("Counterfactual probe returned the wrong number of outcomes")
    for cut, answers in zip(alternatives, outcomes):
        if suppresses(answers):
            return cut, {"reason": "alternative_suppresses", "probes": 2 + len(alternatives)}
    return lexical, {"reason": "no_probe_suppresses", "probes": 2 + len(alternatives)}
