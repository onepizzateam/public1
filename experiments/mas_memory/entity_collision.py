"""Controlled entity/value binding diagnostic on development claims only."""
from __future__ import annotations

import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import system as S

ENTITY_RE = re.compile(
    r"\b[A-Z][a-z]+(?:[-'][A-Za-z]+)?(?:\s+[A-Z][a-z]+(?:[-'][A-Za-z]+)?){0,2}\b"
)
STOP_ENTITY = {
    "What", "When", "Where", "Who", "Which", "Why", "How", "The", "This", "That",
    "Our", "Their", "Her", "His", "It", "A", "An", "Some", "She", "After", "Another",
    "My", "Also", "But", "However", "For", "From", "Each", "They", "We", "I", "In", "At",
    "By", "Within", "Once", "Over", "And", "Or", "If", "Then", "No", "One", "These",
    "Those", "Is", "Was", "Were", "Have", "Has", "Had", "Can", "Could", "Will", "Would",
    "Should", "May", "Might", "Must", "Its", "Both", "Support", "Available", "Confirmed",
    "Standard", "Required", "Personal", "Private", "General", "Here", "There",
    "Of", "Last", "Before", "Procurement",
}
MONTHS = {
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
}
WEEKDAYS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _entities(text: str, *, distractor: bool = False) -> list[str]:
    stop = STOP_ENTITY | ((MONTHS | WEEKDAYS) if distractor else set())
    return [value for value in ENTITY_RE.findall(text)
            if value.split()[0] not in stop]


def _token_count(tokenizer, text: str) -> int:
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(text))


def select_cases(claims: list[dict], tokenizer, limit: int = 40) -> list[dict]:
    """Select high-overlap annotated distractors with a matched-token value tuple.

    EP02/c10 is mandatory. Remaining cases are selected round-robin by claim
    category, ranked by lexical match between the distractor turn and false
    answer tuple. Only source turns supplied by the public episode annotations
    are used; no generated or oracle-supplied answer evidence is added.
    """
    by_category: dict[str, list[dict]] = defaultdict(list)
    for claim in claims:
        direct_rows = []
        for rid in sorted(claim["direct"]):
            text = claim["turns"][rid]["text"]
            entity = next((candidate for candidate in _entities(claim["question"])
                           if candidate.split()[0] not in MONTHS
                           if candidate.lower() in text.lower()), None)
            if entity:
                core = entity.removesuffix("'s")
                direct_rows.append((rid, text, core))
        if not direct_rows:
            continue
        target_rid, target_text, target_entity = direct_rows[0]
        if "\ufffd" in target_text or "\ufffd" in claim["choices"][claim["target"]]:
            continue
        query_terms = _words(claim["question"]) - _words(target_entity)
        distractor_rows = []
        distractor_ids = set(claim["history"]) - set(claim["direct"]) - set(claim["carriers"])
        for rid in sorted(distractor_ids):
            text = claim["turns"][rid]["text"]
            if "\ufffd" in text:
                continue
            entity = next((candidate for candidate in _entities(text, distractor=True)
                           if candidate.lower() != target_entity.lower()
                           and target_entity.lower() not in candidate.lower()), None)
            if not entity:
                continue
            core = entity.removesuffix("'s")
            overlap = len((_words(text) - _words(core)) & query_terms)
            distractor_rows.append((overlap, rid, text, core))
        if not distractor_rows:
            continue
        target_value = claim["choices"][claim["target"]]
        candidates = []
        for overlap, distractor_rid, distractor_text, distractor_entity in distractor_rows:
            swapped_target = re.sub(re.escape(target_entity), distractor_entity,
                                    target_text, flags=re.IGNORECASE)
            swapped_distractor = re.sub(re.escape(distractor_entity), target_entity,
                                        distractor_text, flags=re.IGNORECASE)
            original_tokens = (_token_count(tokenizer, target_text) +
                               _token_count(tokenizer, distractor_text))
            swapped_tokens = (_token_count(tokenizer, swapped_target) +
                              _token_count(tokenizer, swapped_distractor))
            record_token_delta = abs(original_tokens - swapped_tokens)
            target_record_delta = abs(_token_count(tokenizer, target_text) -
                                      _token_count(tokenizer, swapped_target))
            distractor_record_delta = abs(_token_count(tokenizer, distractor_text) -
                                         _token_count(tokenizer, swapped_distractor))
            if (overlap < 2 or record_token_delta > 1 or target_record_delta > 1
                    or distractor_record_delta > 1):
                continue
            for choice_id, value in claim["choices"].items():
                if choice_id in (claim["target"], claim["insuff"]):
                    continue
                if "\ufffd" in value:
                    continue
                value_terms = _words(value)
                similarity = len(value_terms & _words(distractor_text)) / max(1, len(value_terms))
                value_token_delta = abs(_token_count(tokenizer, target_value) -
                                        _token_count(tokenizer, value))
                if similarity < 0.25 or value_token_delta > 1:
                    continue
                candidates.append((-similarity, -overlap, value_token_delta,
                                   distractor_rid, choice_id, value,
                                   distractor_text, distractor_entity, swapped_target,
                                   swapped_distractor, record_token_delta,
                                   target_record_delta, distractor_record_delta))
        if not candidates:
            continue
        (neg_similarity, neg_overlap, value_delta, distractor_rid, choice_id, value,
         distractor_text, distractor_entity, swapped_target, swapped_distractor,
         record_delta, target_record_delta, distractor_record_delta) = min(candidates)
        similarity = -neg_similarity
        overlap = -neg_overlap
        if (target_entity.lower() not in target_text.lower()
                or distractor_entity.lower() not in distractor_text.lower()):
            continue
        case = {
            "ep": claim["ep"], "cid": claim["cid"], "category": claim["category"],
            "target_record_id": target_rid, "distractor_record_id": distractor_rid,
            "target_entity": target_entity, "distractor_entity": distractor_entity,
            "target_value_choice": claim["target"], "distractor_value_choice": choice_id,
            "target_value": target_value, "distractor_value": value,
            "target_record": target_text, "distractor_record": distractor_text,
            "swapped_target_record": swapped_target,
            "swapped_distractor_record": swapped_distractor,
            "query_overlap": overlap, "tuple_similarity": similarity,
            "tuple_token_delta": value_delta, "combined_record_token_delta": record_delta,
            "target_record_token_delta": target_record_delta,
            "distractor_record_token_delta": distractor_record_delta,
            "target_token_count": _token_count(tokenizer, target_text),
            "distractor_token_count": _token_count(tokenizer, distractor_text),
            "target_record_swapped_tokens": _token_count(tokenizer, swapped_target),
            "distractor_record_swapped_tokens": _token_count(tokenizer, swapped_distractor),
            "claim": claim,
        }
        by_category[claim["category"]].append(case)

    for values in by_category.values():
        values.sort(key=lambda item: (-item["tuple_similarity"], -item["query_overlap"],
                                      item["ep"], item["cid"]))
    mandatory_key = ("EP02", "c10")
    mandatory = [case for values in by_category.values() for case in values
                 if (case["ep"], case["cid"]) == mandatory_key]
    if not mandatory:
        raise RuntimeError("EP02/c10 did not pass the entity-binding match and token-length gates")
    selected = [mandatory[0]]
    categories = sorted(by_category)
    while len(selected) < limit:
        progressed = False
        for category in categories:
            candidate = next((case for case in by_category[category]
                              if (case["ep"], case["cid"]) not in
                              {(row["ep"], row["cid"]) for row in selected}), None)
            if candidate is not None:
                selected.append(candidate)
                progressed = True
                if len(selected) == limit:
                    break
        if not progressed:
            raise RuntimeError(f"Only {len(selected)} valid token-matched collision cases; need {limit}")
    if len({(case["ep"], case["cid"]) for case in selected}) != limit:
        raise RuntimeError("Collision sample contains duplicate claims")
    return selected


def run_diagnostic(claims: list[dict], reader, output: Path, *, limit: int = 40) -> dict:
    selected = select_cases(claims, reader.tokenizer, limit)
    requests = []
    for case in selected:
        claim = case["claim"]
        store = S.Store()
        target_rid = store.add(case["target_record"], 0, [], "item")
        distractor_rid = store.add(case["distractor_record"], 0, [], "item")
        case["target_store_id"] = target_rid
        case["distractor_store_id"] = distractor_rid
        requests.append(S.mc(claim, store, [target_rid, distractor_rid], 3,
                             reasoning=False, phase="mas02_original"))
        store.rec[target_rid]["text"] = case["swapped_target_record"]
        store.rec[distractor_rid]["text"] = case["swapped_distractor_record"]
        requests.append(S.mc(claim, store, [target_rid, distractor_rid], 3,
                             reasoning=False, phase="mas02_swapped"))
    outputs = reader(requests)
    if len(outputs) != 2 * limit:
        raise RuntimeError(f"Collision reader returned {len(outputs)} outputs; expected {2 * limit}")
    rows = []
    for index, case in enumerate(selected):
        claim = case["claim"]
        original_choice = S.audit_choice(outputs[2 * index], claim["rotations"][3], False)
        swapped_choice = S.audit_choice(outputs[2 * index + 1], claim["rotations"][3], False)
        rows.append({key: value for key, value in case.items() if key != "claim"} | {
            "original_choice": original_choice,
            "swapped_choice": swapped_choice,
            "original_mc_target_correct": original_choice == claim["target"],
            "swapped_raw_mc_target_correct": swapped_choice == claim["target"],
            "swapped_entity_bound_correct": swapped_choice == case["distractor_value_choice"],
            "original_output": outputs[2 * index],
            "swapped_output": outputs[2 * index + 1],
        })
    episode_values = {}
    for key in ("original_mc_target_correct", "swapped_raw_mc_target_correct",
                "swapped_entity_bound_correct"):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["ep"]].append(float(row[key] is True))
        episode_values[key] = {ep: sum(values) / len(values) for ep, values in grouped.items()}

    rng = random.Random(20261202)
    def episode_interval(values):
        rates = [values[ep] for ep in sorted(values)]
        samples = sorted(sum(rates[rng.randrange(len(rates))] for _ in rates) / len(rates)
                         for _ in range(10000))
        return {"episode_macro_mean": sum(rates) / len(rates), "episodes": len(rates),
                "cluster_bootstrap_95": [samples[249], samples[9749]]}

    summary = {
        "experiment": "EXP-MAS-02",
        "sample_size": limit,
        "independent_unit": "episode",
        "construction": "Paired two-record store from annotated public target and distractor source turns; swap entity labels while preserving both records and answer choices.",
        "sample_selection": "EP02/c10 plus category-stratified highest lexical match among cases with exact-tokenizer answer-tuple and combined-record count differences <=1.",
        "overall_token_delta_max": max(row["combined_record_token_delta"] for row in rows),
        "per_record_token_delta_max": max(max(row["target_record_token_delta"],
                                                row["distractor_record_token_delta"]) for row in rows),
        "tuple_token_delta_max": max(row["tuple_token_delta"] for row in rows),
        "original_mc_accuracy": sum(row["original_mc_target_correct"] is True for row in rows) / limit,
        "swapped_raw_mc_accuracy_on_original_target": sum(row["swapped_raw_mc_target_correct"] is True for row in rows) / limit,
        "swapped_entity_bound_accuracy": sum(row["swapped_entity_bound_correct"] is True for row in rows) / limit,
        "episode_clustered_rates": {key: episode_interval(values)
                                    for key, values in episode_values.items()},
        "invalid_original": sum(row["original_choice"] is None for row in rows),
        "invalid_swapped": sum(row["swapped_choice"] is None for row in rows),
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(__import__("json").dumps(summary, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return summary


class _WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def cpu_smoke() -> None:
    import system
    claims = system.load_claims([f"EP{i:02d}" for i in range(1, 8)])
    cases = select_cases(claims, _WhitespaceTokenizer(), 40)
    assert len(cases) == 40
    assert any((case["ep"], case["cid"]) == ("EP02", "c10") for case in cases)
    assert max(case["combined_record_token_delta"] for case in cases) <= 1

    class StubReader:
        tokenizer = _WhitespaceTokenizer()

        def __call__(self, requests):
            responses = []
            for request in requests:
                claim = request["meta"]["claim"]
                letter_index = claim["rotations"][3].index(claim["target"])
                responses.append(chr(ord("A") + letter_index))
            return responses

    with tempfile.TemporaryDirectory(prefix="mas02-collision-smoke-") as temp:
        result = run_diagnostic(claims, StubReader(), Path(temp) / "collision.json")
        assert result["sample_size"] == 40
        assert result["original_mc_accuracy"] == 1.0
        assert result["swapped_entity_bound_accuracy"] == 0.0
        assert result["invalid_original"] == result["invalid_swapped"] == 0
    print("MAS02_COLLISION_CPU_SMOKE_OK", len(cases),
          len({case["category"] for case in cases}),
          max(case["combined_record_token_delta"] for case in cases))
