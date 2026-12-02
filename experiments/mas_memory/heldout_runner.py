"""Frozen k=4 held-out Paper 2 readout; EP08--EP15 only in the scored run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import entity_collision as EC
import system as S

sys.path.insert(0, str(ROOT / "experiments" / "deletion_shift"))
import routing_test as RT

sys.path.insert(0, str(ROOT / "experiments" / "memcut_headroom"))
import memcut_headroom as M

EPISODES = tuple(f"EP{i:02d}" for i in range(8, 16))
ROUTINGS = ("domain", "sticky")
READOUTS = ("global_top6", "global_top8", "federated_top2_per_agent")
POLICY_MAP = {
    "INTACT": "NONE", "EMPTY_STORE": "P0", "PER_AGENT_LOCAL_CUT": "PER_AGENT",
    "LINEAGE_CLOSURE": "LINEAGE", "UNION_COORDINATED_CUT": "UNION",
    "ALL_EVIDENCE_DELETED": "ALL-EVIDENCE-DELETED",
    "TOKEN_MATCHED_UNRELATED_REMOVAL": "TOKEN_MATCHED_UNRELATED_REMOVAL",
}
PROTOCOL = {
    "experiment": "EXP-MAS-01/02",
    "episodes": list(EPISODES), "claims_expected": 248, "k": 4,
    "routing": list(ROUTINGS), "readouts": list(READOUTS),
    "policies": POLICY_MAP, "top_k_cut_oracle": 6, "cut_candidates": 24,
    "primary_endpoint": "intent-to-treat direct union-only recovery; invalid outputs are zero recovery",
    "profile_diagnostic": "For PER_AGENT_LOCAL_CUT, conditionally remove orchestrator profile and its direct write-back copies only when a primary direct/CoT union-only event retrieved one; report whether the same reader still recovers from specialist-owned records.",
    "retrieval_diagnostic": "For each held-out PER_AGENT_LOCAL_CUT read, compare every annotated minimal sufficient source-turn set with surviving post-cut source turns and with source turns represented in pooled top-k. Classify structural support absent, retrieval misses all surviving sufficient sets, or complete sufficient set retrieved but reader is incorrect; use episode-level summaries.",
    "entity_binding_control": "EXP-MAS-02: 40 development claims including EP02/c10; paired two-record context from annotated target/distractor turns; swap entity labels at fixed choice set; exact Qwen-tokenizer match within one token; report original-choice and swapped entity-bound accuracy with episode-cluster intervals.",
    "reader": "Qwen2.5-7B-Instruct-AWQ",
    "reader_revision": "b25037543e9394b818fdfca67ab2a00ecc7dd641",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def frozen_protocol(out: Path) -> str:
    source_files = [HERE / "system.py", HERE / "heldout_runner.py", HERE / "entity_collision.py",
                    HERE / "counterfactual.py", HERE / "evidence_rank.py", HERE / "embed_server.py",
                    ROOT / "experiments" / "memcut_headroom" / "memcut_headroom.py",
                    ROOT / "experiments" / "deletion_shift" / "routing_test.py",
                    ROOT / "experiments" / "deletion_shift" / "ds.py",
                    ROOT / "data" / "memcut_partitions.json",
                    ROOT / "tmp" / "pivot-mas-test-v1" / "bundle" / "utility_manifest.json"]
    for episode in EPISODES:
        source_files.extend(sorted((ROOT / "data" / "memcut" / "unzipped" / "data" / episode).rglob("*")))
    for episode in (f"EP{i:02d}" for i in range(1, 8)):
        source_files.extend(sorted((ROOT / "data" / "memcut" / "unzipped" / "data" / episode).rglob("*")))
    source_files = [path for path in source_files if path.is_file()]
    manifest = PROTOCOL | {"source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files}}
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    path = out / "frozen_protocol.json"
    if path.exists() and path.read_text(encoding="utf-8").strip() != json.dumps(
            manifest | {"protocol_sha256": digest}, indent=2, sort_keys=True):
        raise RuntimeError("Frozen protocol differs from the existing held-out protocol file")
    path.write_text(json.dumps(manifest | {"protocol_sha256": digest}, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return digest


def make_reader():
    base = M.make_vllm_reader(
        model=os.environ.get("MAS_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"),
        revision=os.environ.get("MAS_MODEL_REVISION", PROTOCOL["reader_revision"]),
        max_model_len=4096, check_context=True)
    cache = {}
    def reader(reqs):
        fresh, keys = {}, []
        for q in reqs:
            key = (q["system"], q["user"], q["max_tokens"], q.get("meta", {}).get("seed"))
            keys.append(key)
            if key not in cache:
                fresh.setdefault(key, q)
        if fresh:
            generated = base(list(fresh.values()))
            cache.update(zip(fresh, generated, strict=True))
        return [cache[key] for key in keys]
    reader.base = base
    reader.cache = cache
    reader.tokenizer = base.tokenizer
    return reader


def batched_claims(claims, evaluate, reader, workers):
    if workers == 1:
        for claim in claims:
            yield evaluate(claim, reader)
        return
    requests = Queue()

    def submit(prompts):
        response = Future()
        requests.put((prompts, response))
        return response.result()

    submit.tokenizer = reader.tokenizer
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(claims), workers):
            wave_start = time.monotonic()
            dispatches, prompts_sent = 0, 0
            jobs = [pool.submit(evaluate, claim, submit)
                    for claim in claims[start:start + workers]]
            error = None
            while not all(job.done() for job in jobs):
                try:
                    batch = [requests.get(timeout=0.05)]
                except Empty:
                    continue
                # Let other claims ready their next oracle or read request.
                until = time.monotonic() + 0.008
                while len(batch) < workers:
                    left = until - time.monotonic()
                    if left <= 0:
                        break
                    try:
                        batch.append(requests.get(timeout=left))
                    except Empty:
                        break
                if error is None:
                    try:
                        combined = [prompt for prompts, _ in batch for prompt in prompts]
                        dispatches += 1
                        prompts_sent += len(combined)
                        answers = reader(combined)
                        if len(answers) != sum(len(prompts) for prompts, _ in batch):
                            raise RuntimeError("Batched reader returned an unexpected response count")
                    except Exception as exc:
                        error = exc
                offset = 0
                for prompts, response in batch:
                    if error is None:
                        response.set_result(answers[offset:offset + len(prompts)])
                        offset += len(prompts)
                    else:
                        response.set_exception(error)
            for job in jobs:
                yield job.result()
            if start == 0 and dispatches:
                print("MAS_CLAIM_BATCH", json.dumps({"claims": len(jobs),
                      "seconds": round(time.monotonic() - wave_start, 2),
                      "reader_dispatches": dispatches, "logical_prompts": prompts_sent}),
                      flush=True)


def score_run(out: Path, episodes=EPISODES) -> None:
    out.mkdir(parents=True, exist_ok=True)
    protocol_hash = frozen_protocol(out)
    claims = S.load_claims(EPISODES)
    if len(claims) != 248 or len({(c["ep"], c["cid"]) for c in claims}) != 248:
        raise RuntimeError(f"held-out claim manifest mismatch: expected 248 unique claims, got {len(claims)}")
    utility_path = ROOT / "tmp" / "pivot-mas-test-v1" / "bundle" / "utility_manifest.json"
    utility = json.loads(utility_path.read_text(encoding="utf-8"))["episodes"]
    reader = make_reader()
    results_file = out / "exp_mas01_heldout.jsonl"
    trace_file = out / "exp_mas01_retrieval_trace.jsonl"
    done = set()
    if results_file.exists():
        done = {(r["routing"], r["readout"], r["ep"], r["cid"])
                for line in results_file.read_text(encoding="utf-8").splitlines() if line
                for r in [json.loads(line)]}
    claims_by_ep = {}
    for claim in claims:
        claims_by_ep.setdefault(claim["ep"], []).append(claim)
    workers = int(os.environ.get("MAS_CLAIM_WORKERS", "8"))
    if not 1 <= workers <= 16:
        raise ValueError("MAS_CLAIM_WORKERS must be between 1 and 16")
    rows_for_summary = []
    snapshots_dir = out / "snapshots"
    for routing in ROUTINGS:
        assignments = {}
        for ep in episodes:
                assignments[ep] = (RT.route(ep, 4, True)[0] if routing == "sticky" else
                                   domain_assignment(ep))
        for ep in episodes:
            snapshot_path = snapshots_dir / routing / f"{ep}.json"
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            if snapshot_path.exists():
                payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
                if payload["protocol_sha256"] != protocol_hash:
                    raise RuntimeError(f"snapshot protocol hash mismatch: {snapshot_path}")
                base = S.Store(); base.rec = payload["store"]["rec"]; base.n = payload["store"]["n"]
                writer_stats, writeback = payload["writer_stats"], set(payload["writeback"])
            else:
                start = time.perf_counter()
                memory = S.load_episode_memory(ep)
                base, writer_stats, writeback = S.build_snapshot(memory, assignments[ep], 4, reader)
                payload = {"protocol_sha256": protocol_hash, "routing": routing, "episode": ep,
                           "snapshot_seconds": time.perf_counter() - start,
                           "writer_stats": writer_stats, "writeback": sorted(writeback),
                           "store": {"rec": base.rec, "n": base.n}}
                temporary = snapshot_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                os.replace(temporary, snapshot_path)
                print("MAS_SNAPSHOT", routing, ep, json.dumps({"seconds": payload["snapshot_seconds"],
                      "records": len(base.rec), "writer": writer_stats}), flush=True)
            snapshot = (base, writer_stats, writeback)
            def evaluate(claim, claim_reader):
                claim_rows = []
                for mode in READOUTS:
                    key = (routing, mode, ep, claim["cid"])
                    if key in done:
                        continue
                    policy_result = S.run_claim(
                        claim, assignments[ep], 4, claim_reader, log=lambda *_: None,
                        memory_cl=None, base_snapshot=snapshot, readout_mode=mode,
                        local_agents_only=True, trace_retrieval=True)
                    output_row = {"routing": routing, "readout": mode, "ep": ep,
                                  "cid": claim["cid"], "k": 4, "protocol_sha256": protocol_hash,
                                  "policies": {name: {
                                      "deleted": policy_result["policies"][source].get("deleted", 0),
                                      "direct": compact_outcome(policy_result["policies"][source]["paired"]["direct_order3"], claim["target"]),
                                      "cot": compact_outcome(policy_result["policies"][source]["paired"]["cot_order3"], claim["target"]),
                                      "match_complete": policy_result["policies"][source].get("match_complete"),
                                      "token_budget_match": policy_result["policies"][source].get("token_budget_match"),
                                      "requested_deletions": policy_result["policies"][source].get("requested_deletions"),
                                      "token_budget_delta": policy_result["policies"][source].get("token_budget_delta"),
                                      "absolute_record_token_mismatch": policy_result["policies"][source].get("absolute_record_token_mismatch"),
                                      "retrieval_trace": policy_result["policies"][source].get("retrieval_trace"),
                                      "profile_path_diagnostic": policy_result["policies"][source].get("profile_path_diagnostic"),
                                  } for name, source in POLICY_MAP.items()}}
                    if mode == "global_top6" and claim["cid"] == utility[ep]["target_claim"]:
                        others = {x["cid"] for x in claims_by_ep[ep]} & set(utility[ep]["collateral_claims"])
                        if len(others) != 20:
                            raise RuntimeError(f"utility manifest must select 20 claims for {ep}; got {len(others)}")
                        collateral = [x for x in claims_by_ep[ep] if x["cid"] in others]
                        utility_run = S.run_claim(
                            claim, assignments[ep], 4, claim_reader, log=lambda *_: None,
                            memory_cl=S.load_episode_memory(ep), collateral_claims=collateral,
                            base_snapshot=snapshot, readout_mode=mode, local_agents_only=True)
                        output_row["collateral_utility"] = {
                            name: utility_run["policies"][source].get("collateral_accuracy")
                            for name, source in POLICY_MAP.items()}
                        output_row["collateral_n"] = 20
                    claim_rows.append(output_row)
                return claim_rows

            for claim_rows in batched_claims(claims_by_ep[ep], evaluate, reader, workers):
                for output_row in claim_rows:
                    with results_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(output_row, separators=(",", ":")) + "\n")
                    with trace_file.open("a", encoding="utf-8") as f:
                        for name, values in output_row["policies"].items():
                            trace = values["retrieval_trace"]
                            f.write(json.dumps({"routing": routing, "readout": output_row["readout"],
                                "ep": ep, "cid": output_row["cid"], "policy": name, **trace},
                                separators=(",", ":")) + "\n")
                    rows_for_summary.append(output_row)
                    if len(rows_for_summary) % 20 == 0:
                        print("MAS_HELDOUT_PROGRESS", routing, output_row["readout"],
                              len(rows_for_summary), flush=True)
    if episodes != EPISODES:
        return
    finalize(out, (out,), protocol_hash)
    run_collision(out, reader)


def finalize(out, shards, protocol_hash):
    claims = S.load_claims(EPISODES)
    counts = {ep: sum(c["ep"] == ep for c in claims) for ep in EPISODES}
    expected_keys = {(route, mode, c["ep"], c["cid"]) for route in ROUTINGS
                     for mode in READOUTS for c in claims}
    all_rows = [json.loads(line) for shard in shards
                for line in (shard / "exp_mas01_heldout.jsonl").read_text(encoding="utf-8").splitlines()
                if line]
    expected = len(ROUTINGS) * len(READOUTS) * len(claims)
    keys = {(r["routing"], r["readout"], r["ep"], r["cid"]) for r in all_rows}
    if len(claims) != 248 or keys != expected_keys or len(all_rows) != expected:
        raise RuntimeError(f"invalid scored matrix: {len(all_rows)}/{expected} rows")
    if any(row["protocol_sha256"] != protocol_hash for row in all_rows):
        raise RuntimeError("Mixed protocol hashes in scored matrix")
    all_rows.sort(key=lambda r: (r["routing"], r["readout"], r["ep"], r["cid"]))
    (out / "exp_mas01_heldout.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in all_rows), encoding="utf-8")
    summary = {"experiment": "EXP-MAS-01", "protocol_sha256": protocol_hash,
               "expected_rows": expected, "rows": len(all_rows),
               "claim_count": len(claims), "claim_counts_by_episode": counts,
               "scores": aggregate(all_rows)}
    (out / "exp_mas01_heldout.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "exp_mas01_heldout_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("MAS_HELDOUT_DONE", expected, flush=True)


def run_collision(out, reader):
    collision_claims = S.load_claims([f"EP{i:02d}" for i in range(1, 8)])
    collision_summary = EC.run_diagnostic(collision_claims, reader, out / "exp_mas02_collision.json")
    print("MAS02_COLLISION_DONE", json.dumps({key: collision_summary[key] for key in
          ("sample_size", "original_mc_accuracy", "swapped_entity_bound_accuracy")}), flush=True)


def compact_outcome(result, target):
    union = result["union_answer"]
    locals_ = result["local_answers"]
    complete = result["complete"]
    invalid = result["invalid_count"]
    itt = int(complete and union == target and all(value != target for value in locals_))
    valid = int(union == target and all(value is not None and value != target for value in locals_)) if complete else None
    return {"union_correct": int(union == target), "local_correct": [int(value == target) for value in locals_],
            "union_only_itt": itt, "union_only_valid": valid, "complete": complete,
            "invalid_count": invalid}


def domain_assignment(ep):
    partition_path = ROOT / "data" / "memcut_partitions.json"
    partitions = json.loads(partition_path.read_text(encoding="utf-8"))
    return {record: agent for record, agent in partitions[ep]["B2_domain"]["4"].items()}


def aggregate(rows, reps=10000, seed=20261202):
    rng = random.Random(seed)
    result = {}
    for routing in ROUTINGS:
        for mode in READOUTS:
            subset = [r for r in rows if r["routing"] == routing and r["readout"] == mode]
            for policy in POLICY_MAP:
                for protocol in ("direct", "cot"):
                    episode_itt, episode_valid, invalids = [], [], 0
                    episode_n, episode_hits = {}, {}
                    for ep in EPISODES:
                        ep_rows = [r for r in subset if r["ep"] == ep]
                        episode_n[ep] = len(ep_rows)
                        if not ep_rows:
                            continue
                        scores = [r["policies"][policy][protocol] for r in ep_rows]
                        episode_hits[ep] = sum(x["union_only_itt"] for x in scores)
                        episode_itt.append(episode_hits[ep] / len(scores))
                        valid = [x["union_only_valid"] for x in scores if x["union_only_valid"] is not None]
                        if valid:
                            episode_valid.append(sum(valid) / len(valid))
                        invalids += sum(x["invalid_count"] for x in scores)
                    boot = []
                    if episode_itt:
                        for _ in range(reps):
                            sample = [episode_itt[rng.randrange(len(episode_itt))] for _ in episode_itt]
                            boot.append(sum(sample) / len(sample))
                        boot.sort()
                    result[f"{routing}/{mode}/{policy}/{protocol}"] = {
                        "itt_episode_weighted_union_only_rate": sum(episode_itt) / len(episode_itt) if episode_itt else None,
                        "episode_cluster_bootstrap_95": ([boot[int(.025 * reps)], boot[min(reps - 1, int(.975 * reps))]] if boot else None),
                        "valid_response_episode_weighted_rate": sum(episode_valid) / len(episode_valid) if episode_valid else None,
                        "valid_episodes": len(episode_valid), "invalid_outputs": invalids,
                        "episode_claim_counts": episode_n,
                        "itt_claim_denominator": sum(episode_n.values()),
                        "itt_claim_hits": sum(episode_hits.values()),
                        "itt_claim_weighted_union_only_rate": (
                            sum(episode_hits.values()) / sum(episode_n.values()) if subset else None),
                    }
    utilities = {}
    for routing in ROUTINGS:
        for policy in POLICY_MAP:
            values = []
            for ep in EPISODES:
                matched = [r["collateral_utility"][policy] for r in rows
                           if r["routing"] == routing and r["readout"] == "global_top6"
                           and r["ep"] == ep and "collateral_utility" in r]
                if matched and matched[0] is not None:
                    values.append(matched[0])
            boot = []
            if values:
                for _ in range(reps):
                    boot.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
                boot.sort()
            utilities[f"{routing}/{policy}"] = {
                "unique_collateral_queries_per_episode": 20,
                "episodes_with_utility": len(values),
                "episode_weighted_accuracy": sum(values) / len(values) if values else None,
                "episode_cluster_bootstrap_95": ([boot[int(.025 * reps)], boot[min(reps - 1, int(.975 * reps))]] if boot else None),
            }
    return {"rates": result, "paired_contrasts": paired_contrasts(rows, reps, seed + 1),
            "collateral_utility_global_top6": utilities}


def sign_flip_p(differences):
    if not differences:
        return None
    observed = abs(sum(differences) / len(differences))
    extreme = 0
    total = 2 ** len(differences)
    for mask in range(total):
        value = sum(x if mask & (1 << i) else -x for i, x in enumerate(differences)) / len(differences)
        extreme += abs(value) >= observed - 1e-12
    return extreme / total


def paired_contrasts(rows, reps, seed):
    rng = random.Random(seed)
    lookup = {(r["routing"], r["readout"], r["ep"], r["cid"]): r for r in rows}
    claims_by_episode = {(route, mode, ep): sorted(
        r["cid"] for r in rows if r["routing"] == route and r["readout"] == mode and r["ep"] == ep)
        for route in ROUTINGS for mode in READOUTS for ep in EPISODES}
    def per_episode(route, mode, policy, baseline_policy=None):
        rates = {}
        for ep in EPISODES:
            vals = []
            for cid in claims_by_episode[(route, mode, ep)]:
                row = lookup[(route, mode, ep, cid)]
                target = row["policies"][policy]["direct"]["union_only_itt"]
                if baseline_policy:
                    target -= row["policies"][baseline_policy]["direct"]["union_only_itt"]
                vals.append(target)
            if vals:
                rates[ep] = sum(vals) / len(vals)
        return rates
    def summarize(diffs):
        if not diffs:
            return {"episode_differences": [], "mean_difference": None,
                    "episode_bootstrap_95": None, "exact_episode_sign_flip_p": None}
        samples = []
        for _ in range(reps):
            samples.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
        samples.sort()
        return {"episode_differences": diffs, "mean_difference": sum(diffs) / len(diffs),
                "episode_bootstrap_95": [samples[int(.025 * reps)], samples[min(reps - 1, int(.975 * reps))]],
                "exact_episode_sign_flip_p": sign_flip_p(diffs)}

    families = {"local_cut_minus_empty": {}, "local_cut_minus_token_matched_control": {},
                "domain_minus_sticky": {},
                "global_top8_minus_top6": {}, "federated_minus_global_top8": {}}
    for route in ROUTINGS:
        for mode in READOUTS:
            values = per_episode(route, mode, "PER_AGENT_LOCAL_CUT", "EMPTY_STORE")
            families["local_cut_minus_empty"][f"{route}/{mode}"] = summarize(list(values.values()))
            values = per_episode(route, mode, "PER_AGENT_LOCAL_CUT", "TOKEN_MATCHED_UNRELATED_REMOVAL")
            families["local_cut_minus_token_matched_control"][f"{route}/{mode}"] = summarize(list(values.values()))
    for mode in READOUTS:
        for policy in POLICY_MAP:
            left, right = per_episode("domain", mode, policy), per_episode("sticky", mode, policy)
            paired = [left[ep] - right[ep] for ep in EPISODES if ep in left and ep in right]
            families["domain_minus_sticky"][f"{mode}/{policy}"] = summarize(paired)
    for route in ROUTINGS:
        for policy in POLICY_MAP:
            left, right = per_episode(route, "global_top8", policy), per_episode(route, "global_top6", policy)
            paired = [left[ep] - right[ep] for ep in EPISODES if ep in left and ep in right]
            families["global_top8_minus_top6"][f"{route}/{policy}"] = summarize(paired)
            left, right = per_episode(route, "federated_top2_per_agent", policy), per_episode(route, "global_top8", policy)
            paired = [left[ep] - right[ep] for ep in EPISODES if ep in left and ep in right]
            families["federated_minus_global_top8"][f"{route}/{policy}"] = summarize(paired)
    for family in families.values():
        keys = list(family)
        pvals = [(family[key]["exact_episode_sign_flip_p"], key) for key in keys
                 if family[key]["exact_episode_sign_flip_p"] is not None]
        pvals.sort()
        running = 0.0
        for rank, (pval, key) in enumerate(pvals):
            running = max(running, min(1.0, (len(pvals) - rank) * pval))
            family[key]["holm_adjusted_p_within_contrast_family"] = running
    return families


def cpu_smoke():
    os.environ["MAS_TOP_K"] = "6"
    os.environ["MAS_RETRIEVER"] = "lexical"
    profile_store = S.Store()
    profile_id = profile_store.add("profile value", "orch", [], "profile")
    writeback_id = profile_store.add("profile value", 0, [profile_id], "writeback")
    unrelated_id = profile_store.add("unrelated", 1, [], "item")
    assert S.orchestrator_profile_artifacts(
        profile_store, {profile_id, writeback_id, unrelated_id}) == {profile_id, writeback_id}
    claims = S.load_claims(["EP01"])
    claim = claims[0]
    assigns = domain_assignment("EP01")
    def stub(reqs):
        answers = []
        for q in reqs:
            if q["meta"].get("kind") == "gen":
                ids = __import__("re").findall(r"\[(t\d+)\]", q["user"])
                lines = [line for line in q["user"].splitlines() if line.startswith("[t")]
                answers.append("\n".join(f"- {line.split(':', 1)[-1].strip()} [{ids[i]}]" for i, line in enumerate(lines) if i < len(ids)))
            else:
                answers.append("A")
        return answers
    snapshot = S.build_snapshot(claim, assigns, 4, stub)
    for mode in READOUTS:
        outcome = S.run_claim(claim, assigns, 4, stub, log=lambda *_: None,
                               base_snapshot=snapshot, readout_mode=mode,
                               local_agents_only=True, trace_retrieval=True)
        assert len(outcome["policies"]["PER_AGENT"]["paired"]["direct_order3"]["local_answers"]) == 4
        assert "retrieval_trace" in outcome["policies"]["NONE"]
    assert len(POLICY_MAP) == 7 and len(READOUTS) == 3
    assert "TOKEN_MATCHED_UNRELATED_REMOVAL" in outcome["policies"]
    EC.cpu_smoke()
    print("MAS_HELDOUT_CPU_SMOKE_OK", json.dumps({"policies": len(POLICY_MAP), "readouts": len(READOUTS)}))


def main():
    if sys.argv[1:] == ["--cpu-smoke"]:
        cpu_smoke()
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", choices=EPISODES)
    parser.add_argument("--merge", nargs="+", type=Path)
    parser.add_argument("--collision-only", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    output = Path(os.environ.get("MAS_HELDOUT_OUTPUT", "/kaggle/working/results/pivot/heldout"))
    output.mkdir(parents=True, exist_ok=True)
    if args.freeze_only:
        frozen_protocol(output)
    elif args.collision_only:
        run_collision(output, make_reader())
    elif args.merge:
        finalize(output, args.merge, frozen_protocol(output))
    else:
        score_run(output, tuple(args.episodes or EPISODES))


if __name__ == "__main__":
    main()
