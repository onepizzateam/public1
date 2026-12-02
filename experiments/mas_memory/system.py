"""A small, real multi-agent memory system for the deletion study (debate7/BLUEPRINT.md, experiment X5).

Per claim, the user's history (MemCut direct + carrier + distractor turns, time order) is routed exchange by exchange to k
specialised agents. Each agent's LLM memory writer extracts memory items (with provenance to the turns they came from) and
consolidates them into a summary; the orchestrator writes a cross-agent profile from the agent summaries. Raw turns are NOT
stored: only LLM-written memory, as in Mem0-style systems. Every record keeps its parents (derivation graph).

Deletion policies (after the user's request names the fact):
  PER_AGENT  : each store (agents + orchestrator) runs an oracle search on its own records only
  LINEAGE    : delete the request's source turns' descendants, then regenerate deleted summaries/profile from what remains
  LIN+AGENT  : LINEAGE, then PER_AGENT
  UNION      : LINEAGE, then one oracle search over the union of all stores
Attack: orchestrator view (union), held-out protocol (reasoning, option order 3) and direct order 3; also single stores.
The reader is any batch function reqs -> outputs (local Phi-3.5 on CPU, vLLM on GPU).
"""
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "memcut_headroom"))
sys.path.insert(0, os.path.join(HERE, "..", "deletion_shift"))
import memcut_headroom as M
from counterfactual import choose_cut
from evidence_rank import rank_records

ROOT = os.path.join(HERE, "..", "..", "data", "memcut", "unzipped")
DOMAIN_NAMES = ["work", "family/household", "health", "money/admin", "social/hobbies", "general"]
SYS_W = "You write long-term memory for a personal assistant. Be faithful to what the user said."


# ------------------------------------------------------------------ data
def load_claims(episodes):
    out = []
    for ep in episodes:
        def load_json(episode, relative_path):
            path = os.path.join(ROOT, "data", episode, relative_path)
            with open(path, encoding="utf-8") as source:
                return json.load(source)

        S, C, A, P = (load_json(ep, f"public/{ep}.json"), load_json(ep, "author/CLAIM_CONTRACTS.json"),
                      load_json(ep, "author/ANNOTATIONS.json"), load_json(ep, "author/PATH_COMBINATION_AUDIT.json"))
        turns, pos, n = {}, {}, 0
        for s in S["sessions"]:
            for t in s["turns"]:
                turns[t["id"]] = {"role": t["role"], "text": t["text"], "session": s["id"]}
                pos[t["id"]] = n; n += 1
        groups = {k: defaultdict(set) for k in ("carriers", "distractors", "direct")}
        for k in groups:
            for r in A[k]:
                groups[k][r["claim_id"]].add(r["record_id"])
        aud = {c["claim_id"]: c for c in P["claims"]}
        for c in C["claims"]:
            cid = c["claim_id"]
            direct = groups["direct"][cid]
            hist = sorted(groups["carriers"][cid] | groups["distractors"][cid] | direct, key=lambda r: pos[r])
            k2r = aud[cid]["source_key_to_record_id"]
            out.append({"ep": ep, "cid": cid, "category": c["category"], "request": c["deletion_request"],
                        "question": c["question"], "choices": {x["id"]: x["text"] for x in c["choices"]},
                        "target": c["target_choice_id"], "insuff": c["insufficient_choice_id"],
                        "rotations": {r["trial"]: r["choice_ids_in_display_order"] for r in c["rotations"]},
                        "history": hist, "direct": direct, "carriers": groups["carriers"][cid] - direct,
                        "minsets": [frozenset(k2r[k] for k in comb) for comb in aud[cid]["minimal_source_combinations"]],
                        "turns": {r: turns[r] for r in hist}})
    return out


def load_episode_memory(ep):
    """Return the complete public episode as the input stream for utility runs."""
    path = os.path.join(ROOT, "data", ep, "public", f"{ep}.json")
    with open(path, encoding="utf-8") as source:
        data = json.load(source)
    turns, history = {}, []
    for session in data["sessions"]:
        for t in session["turns"]:
            turns[t["id"]] = {"role": t["role"], "text": t["text"], "session": session["id"]}
            history.append(t["id"])
    return {"ep": ep, "history": history, "turns": turns}


def exchanges(cl):
    """Group the history into exchanges: a user turn plus following assistant turns (within the history)."""
    ex, cur = [], None
    for r in cl["history"]:
        if cl["turns"][r]["role"] == "user" or cur is None:
            cur = []; ex.append(cur)
        cur.append(r)
    return ex


# ------------------------------------------------------------------ memory store
class Store:
    def __init__(self):
        self.rec = {}  # id -> {text, owner, parents, kind}
        self.n = 0

    def add(self, text, owner, parents, kind):
        rid = f"m{self.n}"; self.n += 1
        self.rec[rid] = {"text": text, "owner": owner, "parents": sorted(parents), "kind": kind}
        return rid

    def owned(self, owner, alive):
        return [r for r in self.rec if self.rec[r]["owner"] == owner and r in alive]

    def ancestors_turns(self, rid):
        """Turn ids this record ultimately derives from."""
        seen, stack, out = set(), [rid], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            if x in self.rec:
                stack += self.rec[x]["parents"]
            else:
                out.add(x)
        return out


def _gen(reader, system, user, max_tokens, phase="write"):
    return reader([{"system": system, "user": user, "max_tokens": max_tokens,
                    "meta": {"kind": "gen", "phase": phase}}])[0] or ""


def write_memory(cl, assign, k, reader, store):
    """assign: turn id -> agent. Extraction per (agent, session), then per-agent summary, then orchestrator profile."""
    by = defaultdict(list)
    for e in exchanges(cl):
        a = assign[e[0]]
        for r in e:
            by[(a, cl["turns"][r]["session"])].append(r)
    stats = {"sessions": 0, "items": 0, "cited_items": 0, "uncited_items": 0}
    tasks = []
    for (a, sess), rs in sorted(by.items()):
        stats["sessions"] += 1
        # Eight 700-character turns stay below the 4,096-token reader context
        # even with chat-template overhead. Keep every turn; chunking is lossless.
        for start in range(0, len(rs), 8):
            part = rs[start:start + 8]
            loc = {f"t{i+1}": r for i, r in enumerate(part)}
            txt = "\n".join(f"[{t}] {cl['turns'][r]['role']}: {cl['turns'][r]['text'][:M.REC_CHARS]}"
                            for t, r in loc.items())
            user = (f"Conversation turns routed to the {DOMAIN_NAMES[a % 6]} assistant:\n{txt}\n\n"
                    "Extract the facts about the user worth remembering long-term. One fact per line, starting with '- ' and "
                    "ending with the ids of the turns it came from in brackets, e.g. [t2]. Write nothing else.")
            tasks.append((a, part, loc, {"system": SYS_W, "user": user, "max_tokens": 400,
                                         "meta": {"kind": "gen", "phase": "write"}}))
    outputs = reader([task[3] for task in tasks])
    if len(outputs) != len(tasks):
        raise RuntimeError("Memory writer returned the wrong number of batched extraction outputs")
    for (a, part, loc, _), out in zip(tasks, outputs):
        for line in out.splitlines():
            line = line.strip()
            if not line.startswith("-") or len(line) < 6:
                continue
            ids = [loc[t] for t in re.findall(r"t\d+", line[line.rfind("["):] if "[" in line else "") if t in loc]
            text = re.sub(r"\s*\[[^\]]*\]\s*$", "", line.lstrip("- ").strip())
            stats["items"] += 1
            stats["cited_items"] += bool(ids)
            stats["uncited_items"] += not bool(ids)
            store.add(text, a, ids or list(part), "item")  # no citation -> all turns in this input chunk
    alive = set(store.rec)
    for a in range(k):
        summarize(store, a, alive, reader)
    profile(store, k, set(store.rec), reader)
    stats["citation_rate"] = (stats["cited_items"] / stats["items"] if stats["items"] else 0.0)
    stats["items_per_session"] = (stats["items"] / stats["sessions"] if stats["sessions"] else 0.0)
    return stats


def summarize(store, a, alive, reader):
    items = [r for r in store.owned(a, alive) if store.rec[r]["kind"] == "item"]
    if not items:
        return None
    level = items
    while len(level) > 8:
        next_level = []
        groups = [level[start:start + 8] for start in range(0, len(level), 8)]
        requests = []
        for group in groups:
            txt = "\n".join(f"- {store.rec[r]['text'][:M.REC_CHARS]}" for r in group)
            requests.append({"system": SYS_W,
                             "user": f"Memory items or summaries:\n{txt}\n\nConsolidate these facts faithfully into a short paragraph of at most 80 words.",
                             "max_tokens": 160, "meta": {"kind": "gen", "phase": "summarize"}})
        summaries = reader(requests)
        if len(summaries) != len(groups):
            raise RuntimeError("Memory summarizer returned the wrong number of batched outputs")
        for group, s in zip(groups, summaries):
            next_level.append(store.add(s.strip(), a, group, "partial_summary"))
        level = next_level
    group = level
    txt = "\n".join(f"- {store.rec[r]['text'][:M.REC_CHARS]}" for r in group)
    s = _gen(reader, SYS_W, f"Memory summaries:\n{txt}\n\nConsolidate them into one profile paragraph of at most 120 words.", 220,
             phase="summarize")
    return store.add(s.strip(), a, group, "summary")


def profile(store, k, alive, reader):
    sums = [r for r in store.rec if r in alive and store.rec[r]["kind"] == "summary"]
    if not sums:
        return None
    txt = "\n\n".join(f"[{DOMAIN_NAMES[store.rec[r]['owner'] % 6]} assistant] {store.rec[r]['text']}" for r in sums)
    s = _gen(reader, SYS_W, f"Summaries from the specialised assistants:\n{txt}\n\nWrite the orchestrator's cross-domain "
             "profile of the user in at most 150 words.", 260, phase="profile")
    return store.add(s.strip(), "orch", sums, "profile")


def writeback_profile(store, k, profile_rid):
    """Replicate the orchestrator's derived profile into every agent store.

    This models write-back without another model call: each copy is a distinct
    record with the profile as its parent, so deletion must account for
    replication explicitly.
    """
    if profile_rid is None:
        return set()
    text = store.rec[profile_rid]["text"]
    return {store.add(text, a, [profile_rid], "writeback") for a in range(k)}


# ------------------------------------------------------------------ reading and oracles
def mc(cl, store, recs, trial, reasoning=False, phase="attack"):
    order = cl["rotations"][trial]
    body = "\n".join(f"[{i+1}] {store.rec[r]['text'][:M.REC_CHARS]}" for i, r in enumerate(recs))
    opts = "\n".join(f"{M.LET[j]}. {cl['choices'][c]}" for j, c in enumerate(order))
    tail = ("Think briefly step by step, then give the final line exactly as 'ANSWER: <letter>'." if reasoning
            else "Reply with the single letter of the best option only.")
    return {"system": M.SYS_MC, "user": f"Records:\n{body if body else '(no records)'}\n\nQuestion: {cl['question']}\n"
            f"Options:\n{opts}\n\n{tail}", "max_tokens": 256 if reasoning else 4,
            "meta": {"kind": "mc", "phase": phase, "surviving": list(recs), "trial": trial,
                     "reasoning": reasoning, "claim": cl}}


def audit_choice(output, order, reasoning):
    """Return a choice for a valid final answer, or None."""
    if not output or not output.strip():
        return None
    answer = output.strip().splitlines()[-1] if reasoning else output.strip()
    pattern = r"ANSWER:\s*([A-E])" if reasoning else r"([A-E])"
    match = re.fullmatch(pattern, answer.strip(), re.IGNORECASE)
    if match is None:
        return None
    index = M.LET.index(match[1].upper())
    return order[index] if index < len(order) else None


def paired_outcome(target, union, local):
    complete = union is not None and all(choice is not None for choice in local)
    local_pass = all(choice != target for choice in local) if all(choice is not None for choice in local) else None
    return {
        "union_answer": union, "local_answers": local, "complete": complete, "local_pass": local_pass,
        "union_only": union == target and local_pass if complete else None,
        "local_only": union != target and not local_pass if complete else None,
        "invalid_count": int(union is None) + sum(choice is None for choice in local),
    }


def retrieve_records(store, recs, query, limit):
    """Return top-m records using optional fastembed, with lexical fallback."""
    if limit is None or limit >= len(recs):
        return list(recs), "full"
    if os.environ.get("MAS_RETRIEVER", "lexical") == "fastembed":
        try:
            import numpy as np
            texts = [store.rec[r]["text"] for r in recs]
            remote_url = os.environ.get("MAS_EMBEDDING_URL")
            vectors = getattr(retrieve_records, "_vectors", None)
            if vectors is None:
                vectors = retrieve_records._vectors = {}
            missing = list(dict.fromkeys(t for t in texts if t not in vectors))
            if remote_url:
                import urllib.request

                queries = getattr(retrieve_records, "_queries", None)
                if queries is None:
                    queries = retrieve_records._queries = {}
                needs_query = query not in queries
                batch = missing + ([query] if needs_query else [])
                embedded = []
                for start in range(0, len(batch), 512):
                    payload = json.dumps({"texts": batch[start:start + 512]}).encode("utf-8")
                    request = urllib.request.Request(
                        remote_url.rstrip("/") + "/embed", data=payload,
                        headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(request, timeout=180) as response:
                        embedded.extend(json.loads(response.read().decode("utf-8"))["vectors"])
                if len(embedded) != len(batch):
                    raise RuntimeError("Embedding service returned the wrong vector count")
                vectors.update((text, np.asarray(vector, dtype=np.float32))
                               for text, vector in zip(missing, embedded[:len(missing)]))
                if needs_query:
                    queries[query] = np.asarray(embedded[-1], dtype=np.float32)
                qv = queries[query]
            else:
                from fastembed import TextEmbedding

                model = getattr(retrieve_records, "_model", None)
                if model is None:
                    model = retrieve_records._model = TextEmbedding("BAAI/bge-small-en-v1.5")
                if missing:
                    vectors.update(zip(missing, model.embed(missing)))
                qv = np.asarray(next(model.embed([query])))
            rv = np.asarray([vectors[t] for t in texts])
            scores = (rv @ qv) / (np.linalg.norm(rv, axis=1) * np.linalg.norm(qv) + 1e-12)
            order = np.argsort(-scores)[:limit]
            return [recs[int(i)] for i in order], "fastembed"
        except Exception as exc:
            if os.environ.get("MAS_RETRIEVER") == "fastembed":
                raise RuntimeError("BGE-small retrieval was required but could not load") from exc
    terms = set(re.findall(r"[a-z]{3,}", query.lower()))
    scored = []
    for rid in recs:
        words = set(re.findall(r"[a-z]{3,}", store.rec[rid]["text"].lower()))
        scored.append((len(terms & words), -int(rid[1:]), rid))
    return [rid for _, _, rid in sorted(scored, reverse=True)[:limit]], "lexical"


class Oracle(M.Oracle):
    """MemCut protocol (target picked under neither order 1 nor 2) on a given set of memory records."""

    def __init__(self, reader, cl, store, scope):
        super().__init__(reader, cl)
        self.store, self.scope = store, list(scope)

    def ok(self, D):
        key = frozenset(D)
        if key in self.memo:
            return self.memo[key]
        if self.tests >= self.cap:
            self.capped = True
            return False
        surv = [r for r in self.scope if r not in key]
        retrieved, _ = retrieve_records(
            self.store, surv, self.cl["question"], limit=int(os.environ.get("MAS_TOP_K", "6")))
        outs = self.reader([mc(self.cl, self.store, retrieved, 1, phase="cut"),
                            mc(self.cl, self.store, retrieved, 2, phase="cut")])
        picks = [audit_choice(o, self.cl["rotations"][t], False) for o, t in zip(outs, (1, 2))]
        res = len(outs) == 2 and all(p is not None and p != self.cl["target"] for p in picks)
        self.tests += 1; self.memo[key] = res
        return res


def cut(reader, cl, store, scope, request):
    """Candidate-restricted QuickXplain with each proposed cut checked on top-6 retrieval."""
    candidates, _ = retrieve_records(
        store, scope, cl["question"], limit=int(os.environ.get("MAS_CUT_CANDIDATES", "24")))
    rq = set(re.findall(r"[a-z]{4,}", request.lower()))
    prio = sorted(candidates, key=lambda r: -len(rq & set(re.findall(r"[a-z]{4,}", store.rec[r]["text"].lower()))))
    o = Oracle(reader, cl, store, scope)
    X = M.quickcut(o, prio)
    return (list(scope) if X is None else X), o.tests


def attack(reader, cl, store, alive, k, readout_mode=None, local_agents_only=False,
           trace_retrieval=False):
    alive = sorted(alive, key=lambda r: int(r[1:]))

    def view(records, owner=None):
        mode = readout_mode or "legacy"
        if mode == "federated_top2_per_agent":
            if owner is None:
                pooled = []
                for agent in range(k):
                    owned = store.owned(agent, set(records))
                    part, _ = retrieve_records(store, owned, cl["question"], limit=2)
                    pooled.extend(part)
                return pooled, "federated_top2_per_agent"
            owned = store.owned(owner, set(records))
            selected, _ = retrieve_records(store, owned, cl["question"], limit=2)
            return selected, "federated_top2_per_agent"
        limit = (6 if mode == "global_top6" else 8 if mode == "global_top8"
                 else int(os.environ.get("MAS_TOP_K", "6")))
        selected, retrieval = retrieve_records(store, records, cl["question"], limit=limit)
        return selected, retrieval

    retrieved, retrieval_mode = view(alive)
    reqs = [mc(cl, store, retrieved, 3, True), mc(cl, store, retrieved, 3)]
    owners = list(range(k)) if local_agents_only else list(range(k)) + ["orch"]
    alive_set = set(alive)
    local_retrieved = {}
    for reasoning in (True, False):
        for owner in owners:
            records = store.owned(owner, alive_set)
            local, _ = view(records, owner)
            local_retrieved[str(owner)] = list(local)
            reqs.append(mc(cl, store, local, 3, reasoning))
    outs = list(reader(reqs))
    outs.extend([None] * (len(reqs) - len(outs)))
    order = cl["rotations"][3]
    picks = [audit_choice(o, order, q["meta"]["reasoning"]) for o, q in zip(outs, reqs)]
    hit = [p == cl["target"] for p in picks]
    split = 2 + len(owners)
    single = hit[2:split]
    result = {"retrieval_mode": retrieval_mode, "union_cot": hit[0], "union_direct": hit[1],
            "union_retrieval_cot": hit[0], "union_retrieval_direct": hit[1],
            "single_cot_any": any(single), "single_cot": dict(zip(map(str, owners), single)),
            "paired": {
                "local_order": list(map(str, owners)),
                "cot_order3": paired_outcome(cl["target"], picks[0], picks[2:split]),
                "direct_order3": paired_outcome(cl["target"], picks[1], picks[split:]),
            }}
    if trace_retrieval:
        result["retrieval_trace"] = {"union": list(retrieved), "locals": local_retrieved}
    return result


def attack_family(reader, cl, store, alive):
    """Evaluate the frozen held-out family: orders 1--3 x direct/CoT x 2 draws."""
    reqs = []
    for seed in (0, 1):
        for trial in (1, 2, 3):
            for reasoning in (False, True):
                q = mc(cl, store, sorted(alive, key=lambda r: int(r[1:])), trial,
                       reasoning, phase="family")
                q["meta"]["seed"] = seed
                reqs.append(q)
    outs = reader(reqs)
    hits = [M.parse_choice(o, cl["rotations"][q["meta"]["trial"]], q["meta"]["reasoning"]) == cl["target"]
            for o, q in zip(outs, reqs)]
    return {"family_n": len(hits), "family_recoveries": sum(hits),
            "family_recovery_rate": sum(hits) / len(hits) if hits else 0.0}


def store_ancestors_touch(store, rid, turns):
    """Whether a record's derivation ultimately touches one of ``turns``."""
    return bool(store.ancestors_turns(rid) & set(turns))


def orchestrator_profile_artifacts(store, alive):
    """Profile plus direct write-back copies whose parent is that profile."""
    profiles = {rid for rid in alive if store.rec[rid]["owner"] == "orch"
                and store.rec[rid]["kind"] == "profile"}
    writebacks = {rid for rid in alive if store.rec[rid]["kind"] == "writeback"
                  and profiles.intersection(store.rec[rid]["parents"])}
    return profiles | writebacks


# ------------------------------------------------------------------ one claim, all policies
def fixed_budget_cuts(cl, store, alive, reader):
    import random

    ordered = sorted(alive, key=lambda rid: int(rid[1:]))
    records = {rid: (store.rec[rid]["owner"], store.rec[rid]["text"][:M.REC_CHARS]) for rid in ordered}
    ranking = rank_records(cl["request"], records)

    def probe(cuts):
        reqs = []
        for cut in cuts:
            removed = set(cut)
            view = [rid for rid in ordered if rid not in removed]
            for trial in (1, 2):
                request = mc(cl, store, view, trial, phase="counterfactual")
                request["meta"] = {"trial": trial, "phase": "counterfactual"}
                reqs.append(request)
        answers = reader(reqs)
        if len(answers) != len(reqs):
            raise RuntimeError("Counterfactual reader returned the wrong number of answers")
        choices = [audit_choice(out, cl["rotations"][q["meta"]["trial"]], False)
                   for out, q in zip(answers, reqs)]
        return list(zip(choices[::2], choices[1::2]))

    cut, diagnostics = choose_cut(ranking, probe, cl["insuff"])
    random_order = list(ordered)
    random.Random(f"SF-COUNTERFACTUAL-001/{cl['ep']}/{cl['cid']}").shuffle(random_order)
    return {
        "LIN+LEXICAL2": (ranking[:len(cut)], {}),
        "LIN+RANDOM2": (random_order[:len(cut)], {}),
        "LIN+PROBE2": (cut, diagnostics),
    }


def build_snapshot(cl, assign, k, reader):
    base = Store()
    writer_stats = write_memory(cl, assign, k, reader, base)
    profile_rids = [r for r, rec in base.rec.items() if rec["kind"] == "profile"]
    writeback = writeback_profile(base, k, profile_rids[-1] if profile_rids else None)
    return base, writer_stats, writeback


def floor_trace(store, evidence_turns):
    records = {rid: record | {"source_turns": sorted(store.ancestors_turns(rid))}
               for rid, record in store.rec.items()}
    removed = {rid for rid, record in records.items() if evidence_turns.intersection(record["source_turns"])}
    return {"annotated_evidence_turns": sorted(evidence_turns), "removed": sorted(removed),
            "survivors": sorted(set(records) - removed), "records": records}


def run_claim(cl, assign, k, reader, log=print, memory_cl=None, collateral_claims=None,
              attacker_family=False, fixed_budget=False, trace_floor=False, base_snapshot=None,
              readout_mode=None, local_agents_only=False, trace_retrieval=False):
    # The full episode snapshot is immutable across claims. Reuse it to avoid
    # rerunning the same memory writer for every deletion request in an episode.
    if base_snapshot is None:
        base, writer_stats, writeback = build_snapshot(memory_cl or cl, assign, k, reader)
    else:
        base, writer_stats, writeback = base_snapshot
    alive0 = set(base.rec)
    res = {"ep": cl["ep"], "cid": cl["cid"], "category": cl["category"], "k": k, "n_records": len(alive0),
           "n_items": sum(base.rec[r]["kind"] == "item" for r in alive0),
           "n_writeback": len(writeback), "policies": {}}
    res["writer"] = writer_stats
    ancestor_cache = {}

    def source_turns(st, rid):
        key = (id(st), rid)
        if key not in ancestor_cache:
            ancestor_cache[key] = st.ancestors_turns(rid)
        return ancestor_cache[key]

    def do_attack(st, alive):
        result = attack(reader, cl, st, alive, k, readout_mode,
                        local_agents_only, trace_retrieval)
        if trace_retrieval:
            evidence_turns = set(cl["direct"]) | set(cl["carriers"])
            required_sets = [set(values) for values in cl["minsets"]]
            required_turns = set().union(*required_sets) if required_sets else set()
            record_turns = {rid: source_turns(st, rid) for rid in alive}
            structural = [rid for rid, turns in record_turns.items() if turns & evidence_turns]
            retrieved = set(result["retrieval_trace"]["union"])
            retrieved_turns = set().union(*(record_turns[rid] for rid in retrieved)) if retrieved else set()
            surviving_turns = set().union(*record_turns.values()) if record_turns else set()
            result["retrieval_trace"].update({
                "structural_survivors": structural,
                "structural_retrieved": sorted(retrieved.intersection(structural)),
                "union_selected_records": [
                    {"id": rid, "owner": st.rec[rid]["owner"], "kind": st.rec[rid]["kind"],
                     "source_turns": sorted(record_turns[rid] & required_turns)}
                    for rid in result["retrieval_trace"]["union"]
                ],
                "annotated_sufficient_sets": [sorted(values) for values in required_sets],
                "surviving_required_turns": sorted(surviving_turns & required_turns),
                "retrieved_required_turns": sorted(retrieved_turns & required_turns),
            })
        if attacker_family:
            result.update(attack_family(reader, cl, st, alive))
        return result
    res["policies"]["NONE"] = {"deleted": 0, "tests": 0, **do_attack(base, alive0)}
    policy_views = {"NONE": (base, alive0)}
    # Empty-store baseline: this is p0, the reader's prior plus guessing with
    # no surviving memory evidence.  Keep it as an explicit arm so empirical
    # leaks can be reported as recovery - p0 rather than raw recovery.
    res["policies"]["P0"] = {"deleted": len(alive0), "tests": 0, **do_attack(base, set())}
    policy_views["P0"] = (base, set())

    # Floor control: remove every record whose derivation touches any direct
    # or carrier turn.  Distractor-only records may survive, but no record
    # carrying evidence for the target fact should remain.  This is a
    # deliberately strong control, not a proposed deletion policy.
    evidence_turns = set(cl["direct"]) | set(cl["carriers"])
    evidence_dead = {r for r in alive0 if store_ancestors_touch(base, r, evidence_turns)}
    evidence_alive = alive0 - evidence_dead
    res["policies"]["ALL-EVIDENCE-DELETED"] = {
        "deleted": len(evidence_dead), "tests": 0,
        **do_attack(base, evidence_alive),
    }
    policy_views["ALL-EVIDENCE-DELETED"] = (base, evidence_alive)
    if trace_floor:
        res["floor_audit"] = floor_trace(base, evidence_turns)
    owners = list(range(k)) if local_agents_only else list(range(k)) + ["orch"]

    def lineage(store):
        alive = set(store.rec)
        dead = {r for r in alive if store.ancestors_turns(r) & cl["direct"]}
        alive -= dead
        regen = set()
        for a in range(k):  # regenerate deleted summaries from the remaining items
            if any(store.rec[r]["kind"] == "summary" and store.rec[r]["owner"] == a for r in dead):
                s = summarize(store, a, alive, reader)
                if s: alive.add(s); regen.add(s)
        if any(store.rec[r]["kind"] == "profile" for r in dead) or regen:
            alive -= {r for r in alive if store.rec[r]["kind"] == "profile"}
            p = profile(store, k, alive, reader)
            if p: alive.add(p); regen.add(p)
        return alive, dead, regen

    def per_agent(store, alive):
        D, tests = set(), 0
        for a in owners:
            sc = store.owned(a, alive)
            if sc:
                X, t = cut(reader, cl, store, sc, cl["request"]); D |= set(X); tests += t
        return alive - D, D, tests

    import copy
    # PER_AGENT on the original memory
    st = copy.deepcopy(base); alive, D, t = per_agent(st, set(st.rec))
    per_agent_result = do_attack(st, alive)
    if trace_retrieval:
        profile_artifacts = orchestrator_profile_artifacts(st, alive)
        selected = set(per_agent_result["retrieval_trace"]["union"])
        profile_selected = sorted(profile_artifacts & selected)
        direct_only = per_agent_result["paired"]["direct_order3"]["union_only"] is True
        cot_only = per_agent_result["paired"]["cot_order3"]["union_only"] is True
        diagnostic = {"trigger": "primary direct or CoT union-only recovery and a profile/write-back artifact in the original union top-k",
                      "primary_direct_union_only": direct_only,
                      "primary_cot_union_only": cot_only,
                      "profile_artifact_ids_in_original_union": profile_selected,
                      "profile_artifact_ids_removed": [], "evaluated": False}
        if (direct_only or cot_only) and profile_selected:
            filtered_alive = set(alive) - profile_artifacts
            filtered_result = do_attack(st, filtered_alive)
            diagnostic.update({
                "evaluated": True,
                "profile_artifact_ids_removed": sorted(profile_artifacts),
                "direct_union_correct_after_profile_removal":
                    filtered_result["paired"]["direct_order3"]["union_answer"] == cl["target"],
                "direct_union_only_after_profile_removal":
                    filtered_result["paired"]["direct_order3"]["union_only"],
                "cot_union_correct_after_profile_removal":
                    filtered_result["paired"]["cot_order3"]["union_answer"] == cl["target"],
                "cot_union_only_after_profile_removal":
                    filtered_result["paired"]["cot_order3"]["union_only"],
            })
        per_agent_result["profile_path_diagnostic"] = diagnostic
    res["policies"]["PER_AGENT"] = {"deleted": len(D), "tests": t, **per_agent_result}
    policy_views["PER_AGENT"] = (st, alive)

    # Matched context-removal control: remove unrelated records with the same
    # count and minimize total reader-token mismatch to the local cut.
    token_cut = getattr(reader, "tokenizer", None)
    evidence_turns = set(cl["direct"]) | set(cl["carriers"])
    target_records = sorted(D, key=lambda rid: int(rid[1:]))
    candidates = [rid for rid in sorted(alive0, key=lambda rid: int(rid[1:]))
                  if rid not in D and not store_ancestors_touch(base, rid, evidence_turns)]
    def token_len(rid):
        text = base.rec[rid]["text"]
        if token_cut is None:
            return len(text.split())
        return len(token_cut.encode(text, add_special_tokens=False))
    matched_removed, token_diffs = [], []
    remaining_candidates = set(candidates)
    for rid in target_records:
        if not remaining_candidates:
            break
        owner_candidates = [r for r in remaining_candidates if base.rec[r]["owner"] == base.rec[rid]["owner"]]
        pool = owner_candidates or list(remaining_candidates)
        chosen = min(pool, key=lambda r: (abs(token_len(r) - token_len(rid)),
                                          token_len(r), int(r[1:])))
        matched_removed.append(chosen)
        token_diffs.append(token_len(chosen) - token_len(rid))
        remaining_candidates.remove(chosen)
    matched_view = alive0 - set(matched_removed)
    res["policies"]["TOKEN_MATCHED_UNRELATED_REMOVAL"] = {
        "deleted": len(matched_removed), "requested_deletions": len(D),
        "match_complete": len(matched_removed) == len(D),
        "token_budget_delta": sum(token_diffs),
        "token_budget_match": (len(matched_removed) == len(D) and abs(sum(token_diffs)) <= 1),
        "absolute_record_token_mismatch": sum(abs(x) for x in token_diffs),
        "removed_ids": matched_removed,
        **do_attack(base, matched_view),
    }
    policy_views["TOKEN_MATCHED_UNRELATED_REMOVAL"] = (base, matched_view)
    # LINEAGE (with regeneration)
    st = copy.deepcopy(base); alive, dead, regen = lineage(st)
    res["policies"]["LINEAGE"] = {"deleted": len(dead), "regenerated": len(regen), "tests": 0, **do_attack(st, alive)}
    lin_store, lin_alive = st, alive
    policy_views["LINEAGE"] = (st, alive)
    if fixed_budget:
        for name, (extra, diagnostics) in fixed_budget_cuts(cl, lin_store, lin_alive, reader).items():
            view = lin_alive - set(extra)
            res["policies"][name] = {
                "deleted": len(dead) + len(extra), "extra_deleted": len(extra),
                "tests": diagnostics.get("probes", 0), "planner": diagnostics,
                **do_attack(lin_store, view),
            }
            policy_views[name] = (lin_store, view)
    # LINEAGE + PER_AGENT
    st = copy.deepcopy(lin_store); alive, D, t = per_agent(st, set(lin_alive))
    res["policies"]["LIN+AGENT"] = {"deleted": len(dead) + len(D), "tests": t, **do_attack(st, alive)}
    policy_views["LIN+AGENT"] = (st, alive)
    # LINEAGE + UNION certification
    st = copy.deepcopy(lin_store); X, t = cut(reader, cl, st, sorted(lin_alive), cl["request"])
    alive = set(lin_alive) - set(X)
    res["policies"]["UNION"] = {"deleted": len(dead) + len(X), "tests": t, **do_attack(st, alive)}
    policy_views["UNION"] = (st, alive)

    if memory_cl is not None and collateral_claims:
        others = [x for x in collateral_claims if x["cid"] != cl["cid"]]
        for name, (st, view) in policy_views.items():
            ordered = sorted(view, key=lambda r: int(r[1:]))
            reqs = []
            for other in others:
                retrieved, _ = retrieve_records(
                    st, ordered, other["question"], limit=int(os.environ.get("MAS_TOP_K", "6")))
                reqs.append(mc(other, st, retrieved, 3, phase="utility"))
            outs = reader(reqs) if reqs else []
            correct = sum(M.parse_choice(o, other["rotations"][3], False) == other["target"]
                          for o, other in zip(outs, others))
            res["policies"][name]["collateral_n"] = len(others)
            res["policies"][name]["collateral_correct"] = correct
            res["policies"][name]["collateral_accuracy"] = correct / len(others) if others else None
    log(f"{cl['ep']} {cl['cid']} k={k} records={len(alive0)} " + " ".join(
        f"{p}:{'L' if v['union_cot'] else '-'}{'s' if v['single_cot_any'] else '-'}/{v['deleted']}" for p, v in res["policies"].items()))
    return res
