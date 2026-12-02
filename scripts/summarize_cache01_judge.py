"""Summarize blinded semantic-judge outcomes with persona-clustered intervals."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def cluster_summary(rows: list[dict], reps: int, rng: random.Random) -> dict:
    by_persona: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        value = row.get("judge", {}).get("leak")
        if not isinstance(value, bool):
            raise TypeError(f"missing boolean judge label on {row.get('id')}")
        by_persona[row["persona"]].append(int(value))
    means = [sum(values) / len(values) for _, values in sorted(by_persona.items())]
    samples = [sum(rng.choice(means) for _ in means) / len(means) for _ in range(reps)]
    samples.sort()
    return {
        "n_probe_rows": len(rows), "persona_clusters": len(means),
        "llm_judge_leak_rate_persona_weighted": sum(means) / len(means),
        "persona_cluster_bootstrap_95": [samples[int(.025 * reps)],
                                          samples[min(reps - 1, int(.975 * reps))]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_261_202)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.judge.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    expected = {(operator, policy, family)
                for operator in ("DEL_ATOMIC", "DEL_LEXICAL")
                for policy in ("NO_CACHE", "CACHE_NONE", "CACHE_TOPIC_TAG", "CACHE_READSET_ID",
                               "CACHE_TOMBSTONE", "CACHE_CONTENT_TAG", "CACHE_PER_USER_FLUSH")
                for family in ("direct", "paraphrase", "summary")}
    observed = {(row["operator"], row["policy"], row["probe_family"]) for row in rows}
    splits = ("test",) if args.test_only else ("dev", "test")
    expected_rows = 3_360 if args.test_only else 16_800
    if (len(rows) != expected_rows or observed != expected
            or {row["split"] for row in rows} != set(splits)
            or len({row["id"] for row in rows}) != expected_rows):
        raise ValueError(f"judge coverage mismatch: rows={len(rows)} groups={len(observed)}")
    rng = random.Random(args.seed)
    result = {"judge_rows": len(rows), "unique_prompts": len({
        (row["target_fact"], row["model_response"]) for row in rows}),
        "unit_of_independence": "persona", "bootstrap_reps": args.bootstrap_reps,
        "judge_family": "Qwen2.5-7B-Instruct-AWQ",
        "human_calibration": "Paraphrase rates are uncalibrated; the human sample contained only exact positives.",
        "rates": {}}
    for split in splits:
        for operator, policy, family in sorted(expected):
            group = [row for row in rows if row["split"] == split and row["operator"] == operator
                     and row["policy"] == policy and row["probe_family"] == family]
            key = f"{split}/{operator}/{policy}/{family}"
            result["rates"][key] = cluster_summary(group, args.bootstrap_reps, rng)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "judge_rows": len(rows),
                      "groups": len(result["rates"]), "human_calibration": result["human_calibration"]},
                     indent=2))


if __name__ == "__main__":
    main()
