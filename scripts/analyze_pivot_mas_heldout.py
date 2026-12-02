"""Episode-clustered contrasts for the sealed Paper 2 held-out result rows."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

EPISODES = tuple(f"EP{i:02d}" for i in range(8, 16))
READOUTS = ("global_top6", "global_top8", "federated_top2_per_agent")
PROTOCOLS = ("direct", "cot")


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def exact_sign_flip(values: list[float], scale: int = 10000) -> float:
    weights = [round(value * scale) for value in values]
    counts = {0: 1}
    for weight in weights:
        next_counts: dict[int, int] = {}
        for total, count in counts.items():
            next_counts[total + weight] = next_counts.get(total + weight, 0) + count
            next_counts[total - weight] = next_counts.get(total - weight, 0) + count
        counts = next_counts
    observed = abs(sum(weights))
    return sum(count for total, count in counts.items() if abs(total) >= observed) / (2 ** len(weights))


def bootstrap_ci(values: list[float], reps: int, rng: random.Random) -> list[float] | None:
    if not values:
        return None
    samples = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(reps)]
    samples.sort()
    return [samples[int(.025 * reps)], samples[min(reps - 1, int(.975 * reps))]]


def cluster_ratio_ci(numerators: list[int], denominators: list[int], reps: int,
                     rng: random.Random) -> list[float] | None:
    """Bootstrap episode clusters and recompute the ratio of summed counts."""
    if len(numerators) != len(denominators) or not numerators:
        return None
    ratios = []
    for _ in range(reps):
        selected = [rng.randrange(len(numerators)) for _ in numerators]
        den = sum(denominators[i] for i in selected)
        if den:
            ratios.append(sum(numerators[i] for i in selected) / den)
    if not ratios:
        return None
    ratios.sort()
    return [ratios[int(.025 * reps)], ratios[min(reps - 1, int(.975 * reps))]]


def holm(p_values: list[float]) -> list[float]:
    ordered = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, (index, value) in enumerate(ordered):
        running = max(running, min(1.0, (len(p_values) - rank) * value))
        adjusted[index] = running
    return adjusted


def episode_rates(rows: list[dict], routing: str, readout: str,
                  policy: str, protocol: str) -> dict[str, float]:
    result = {}
    for ep in EPISODES:
        subset = [row for row in rows if row["ep"] == ep and row["routing"] == routing
                  and row["readout"] == readout]
        scores = [row["policies"][policy][protocol]["union_only_itt"] for row in subset]
        result[ep] = sum(scores) / len(scores) if scores else float("nan")
    return result


def retrieval_diagnostics(rows: list[dict], reps: int, rng: random.Random) -> dict:
    """Decompose local-cut misses using annotated sufficient source-turn sets."""
    result = {}
    for routing in ("domain", "sticky"):
        for readout in READOUTS:
            subset = [row for row in rows if row["routing"] == routing and row["readout"] == readout]
            for protocol in PROTOCOLS:
                by_episode = {}
                for ep in EPISODES:
                    ep_rows = [row for row in subset if row["ep"] == ep]
                    counts = {name: 0 for name in
                              ("no_sufficient_set_survives", "retrieval_misses_all_survivors",
                               "reader_misses_retrieved_sufficient_set", "retrieved_and_correct")}
                    for row in ep_rows:
                        policy = row["policies"]["PER_AGENT_LOCAL_CUT"]
                        trace = policy["retrieval_trace"]
                        required = [set(values) for values in trace["annotated_sufficient_sets"]]
                        surviving = set(trace["surviving_required_turns"])
                        retrieved = set(trace["retrieved_required_turns"])
                        surviving_sets = [values for values in required if values <= surviving]
                        retrieved_set = any(values <= retrieved for values in surviving_sets)
                        correct = bool(policy[protocol]["union_correct"])
                        if not surviving_sets:
                            counts["no_sufficient_set_survives"] += 1
                        elif not retrieved_set:
                            counts["retrieval_misses_all_survivors"] += 1
                        elif not correct:
                            counts["reader_misses_retrieved_sufficient_set"] += 1
                        else:
                            counts["retrieved_and_correct"] += 1
                    n = len(ep_rows)
                    by_episode[ep] = {"n": n, "counts": counts,
                                      "rates": {name: value / n for name, value in counts.items()}
                                      if n else {name: None for name in counts}}
                totals = {name: sum(by_episode[ep]["counts"][name] for ep in EPISODES)
                          for name in ("no_sufficient_set_survives", "retrieval_misses_all_survivors",
                                       "reader_misses_retrieved_sufficient_set", "retrieved_and_correct")}
                episode_means = {name: [by_episode[ep]["rates"][name] for ep in EPISODES]
                                 for name in totals}
                result[f"{routing}/{readout}/{protocol}"] = {
                    "denominator": sum(by_episode[ep]["n"] for ep in EPISODES),
                    "counts": totals,
                    "fixed_denominator_rates": {name: value / sum(by_episode[ep]["n"] for ep in EPISODES)
                                                 for name, value in totals.items()},
                    "episode_cluster_bootstrap_95": {
                        name: bootstrap_ci(values, reps, rng)
                        for name, values in episode_means.items()},
                    "by_episode": by_episode,
                }
    return result


def profile_path_diagnostics(rows: list[dict], reps: int, rng: random.Random) -> dict:
    """Report profile-mediated share only among observed local-cut union-only events."""
    result = {}
    for routing in ("domain", "sticky"):
        for readout in READOUTS:
            subset = [row for row in rows if row["routing"] == routing and row["readout"] == readout]
            for protocol in PROTOCOLS:
                by_episode = {}
                for ep in EPISODES:
                    ep_rows = [row for row in subset if row["ep"] == ep]
                    counts = {name: 0 for name in (
                        "union_only_events", "profile_selected_events", "diagnostic_evaluated",
                        "recovery_persists_after_profile_removal", "recovery_removed_with_profile")}
                    for row in ep_rows:
                        policy = row["policies"]["PER_AGENT_LOCAL_CUT"]
                        diagnostic = policy.get("profile_path_diagnostic")
                        if not isinstance(diagnostic, dict):
                            continue
                        event = diagnostic.get(f"primary_{protocol}_union_only") is True
                        if not event:
                            continue
                        counts["union_only_events"] += 1
                        if diagnostic.get("profile_artifact_ids_in_original_union"):
                            counts["profile_selected_events"] += 1
                        if not diagnostic.get("evaluated"):
                            continue
                        counts["diagnostic_evaluated"] += 1
                        persists = diagnostic.get(f"{protocol}_union_only_after_profile_removal") is True
                        counts["recovery_persists_after_profile_removal" if persists
                               else "recovery_removed_with_profile"] += 1
                    denom = counts["union_only_events"]
                    by_episode[ep] = {
                        "counts": counts,
                        "profile_selected_fraction_of_union_only":
                            counts["profile_selected_events"] / denom if denom else None,
                        "evaluated_fraction_of_union_only":
                            counts["diagnostic_evaluated"] / denom if denom else None,
                        "profile_removal_persistence_fraction_of_evaluated":
                            counts["recovery_persists_after_profile_removal"] / counts["diagnostic_evaluated"]
                            if counts["diagnostic_evaluated"] else None,
                    }
                totals = {name: sum(by_episode[ep]["counts"][name] for ep in EPISODES)
                          for name in next(iter(by_episode.values()))["counts"]}
                episode_counts = [by_episode[ep]["counts"] for ep in EPISODES]
                result[f"{routing}/{readout}/{protocol}"] = {
                    "counts": totals,
                    "profile_selected_fraction_of_union_only":
                        totals["profile_selected_events"] / totals["union_only_events"]
                        if totals["union_only_events"] else None,
                    "evaluated_fraction_of_union_only":
                        totals["diagnostic_evaluated"] / totals["union_only_events"]
                        if totals["union_only_events"] else None,
                    "profile_removal_persistence_fraction_of_evaluated":
                        totals["recovery_persists_after_profile_removal"] / totals["diagnostic_evaluated"]
                        if totals["diagnostic_evaluated"] else None,
                    "episode_cluster_bootstrap_95": {
                        "profile_selected_fraction_of_union_only": cluster_ratio_ci(
                            [x["profile_selected_events"] for x in episode_counts],
                            [x["union_only_events"] for x in episode_counts], reps, rng),
                        "evaluated_fraction_of_union_only": cluster_ratio_ci(
                            [x["diagnostic_evaluated"] for x in episode_counts],
                            [x["union_only_events"] for x in episode_counts], reps, rng),
                        "profile_removal_persistence_fraction_of_evaluated": cluster_ratio_ci(
                            [x["recovery_persists_after_profile_removal"] for x in episode_counts],
                            [x["diagnostic_evaluated"] for x in episode_counts], reps, rng),
                    },
                    "by_episode": by_episode,
                }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap-reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261202)
    a = p.parse_args()
    rows = load_rows(a.input)
    keys = {(r["routing"], r["readout"], r["ep"], r["cid"]) for r in rows}
    expected = 2 * len(READOUTS) * 248
    if len(rows) != expected or len(keys) != expected:
        raise ValueError(f"expected {expected} unique held-out rows, found {len(rows)} rows/{len(keys)} keys")

    rng = random.Random(a.seed)
    contrasts = []
    for protocol in PROTOCOLS:
        for routing in ("domain", "sticky"):
            for readout in READOUTS:
                local = episode_rates(rows, routing, readout, "PER_AGENT_LOCAL_CUT", protocol)
                for control in ("EMPTY_STORE", "TOKEN_MATCHED_UNRELATED_REMOVAL"):
                    baseline = episode_rates(rows, routing, readout, control, protocol)
                    deltas = [local[ep] - baseline[ep] for ep in EPISODES]
                    contrasts.append({"family": "local_cut_controls", "protocol": protocol,
                        "contrast": f"{routing}/{readout}/local_cut - {control}",
                        "episode_differences": deltas, "mean_difference": sum(deltas)/len(deltas),
                        "episode_cluster_bootstrap_95": bootstrap_ci(deltas, a.bootstrap_reps, rng),
                        "exact_sign_flip_p": exact_sign_flip(deltas)})
        for readout in READOUTS:
            for policy in ("PER_AGENT_LOCAL_CUT", "TOKEN_MATCHED_UNRELATED_REMOVAL"):
                domain = episode_rates(rows, "domain", readout, policy, protocol)
                sticky = episode_rates(rows, "sticky", readout, policy, protocol)
                deltas = [domain[ep] - sticky[ep] for ep in EPISODES]
                contrasts.append({"family": "routing", "protocol": protocol,
                    "contrast": f"{readout}/{policy}/domain - sticky",
                    "episode_differences": deltas, "mean_difference": sum(deltas)/len(deltas),
                    "episode_cluster_bootstrap_95": bootstrap_ci(deltas, a.bootstrap_reps, rng),
                    "exact_sign_flip_p": exact_sign_flip(deltas)})
        for routing in ("domain", "sticky"):
            for policy in ("PER_AGENT_LOCAL_CUT", "TOKEN_MATCHED_UNRELATED_REMOVAL"):
                pooled = episode_rates(rows, routing, "global_top8", policy, protocol)
                balanced = episode_rates(rows, routing, "federated_top2_per_agent", policy, protocol)
                deltas = [balanced[ep] - pooled[ep] for ep in EPISODES]
                contrasts.append({"family": "matched_eight_record_retrieval", "protocol": protocol,
                    "contrast": f"{routing}/{policy}/federated_top2 - global_top8",
                    "episode_differences": deltas, "mean_difference": sum(deltas)/len(deltas),
                    "episode_cluster_bootstrap_95": bootstrap_ci(deltas, a.bootstrap_reps, rng),
                    "exact_sign_flip_p": exact_sign_flip(deltas)})
    for protocol in PROTOCOLS:
        idx = [i for i, item in enumerate(contrasts) if item["protocol"] == protocol]
        adjusted = holm([contrasts[i]["exact_sign_flip_p"] for i in idx])
        for i, p_adj in zip(idx, adjusted):
            contrasts[i]["holm_adjusted_p_within_protocol"] = p_adj

    retrieval = retrieval_diagnostics(rows, a.bootstrap_reps, rng)
    profile_paths = profile_path_diagnostics(rows, a.bootstrap_reps, rng)

    utility = {}
    for routing in ("domain", "sticky"):
        for policy in ("INTACT", "EMPTY_STORE", "PER_AGENT_LOCAL_CUT", "LINEAGE_CLOSURE",
                       "UNION_COORDINATED_CUT", "ALL_EVIDENCE_DELETED",
                       "TOKEN_MATCHED_UNRELATED_REMOVAL"):
            by_episode = {}
            for ep in EPISODES:
                values = [row["collateral_utility"][policy] for row in rows
                          if row["routing"] == routing and row["readout"] == "global_top6"
                          and row["ep"] == ep and row.get("collateral_utility") is not None]
                if values and values[0] is not None:
                    by_episode[ep] = float(values[0])
            vals = list(by_episode.values())
            utility[f"{routing}/{policy}"] = {
                "episode_count": len(vals), "episode_weighted_accuracy": sum(vals)/len(vals) if vals else None,
                "episode_cluster_bootstrap_95": bootstrap_ci(vals, a.bootstrap_reps, rng) if vals else None,
            }

    result = {"experiment": "EXP-MAS-01 held-out contrasts", "input_sha256": __import__("hashlib").sha256(
        a.input.read_bytes()).hexdigest(), "rows": len(rows), "unique_rows": len(keys),
        "episodes": list(EPISODES), "cluster_unit": "episode", "episode_count": len(EPISODES),
        "bootstrap_reps": a.bootstrap_reps, "holm_family": "all listed contrasts separately within direct and CoT protocols",
        "contrasts": contrasts, "retrieval_mechanism_diagnostic": retrieval,
        "profile_path_diagnostic": profile_paths,
        "collateral_utility": utility}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(a.output), "rows": len(rows),
                      "contrasts": len(contrasts), "episodes": len(EPISODES)}, indent=2))


if __name__ == "__main__":
    main()
