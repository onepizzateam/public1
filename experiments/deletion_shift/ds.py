"""Deletion under reader shift and agent boundaries (debate6/PAPER_PLAN.md, experiments E1, E2, E4).

Two phases so each model is loaded once on the GPU:
  CUT    (certifier model c): per claim, the union cut (QuickXplain over the whole pool, oracle = c) and per-agent cuts
         (each agent runs the same search on its own store only, oracle = c sees only that store), for every partition.
  ATTACK (attacker model a): every saved cut is attacked by a (held-out display order 3, CoT and direct), on the union of the
         surviving stores; plus 'partitioned access' (a sees one agent's surviving store at a time).
Reuses prompts, oracle protocol and QuickXplain from experiments/memcut_headroom/memcut_headroom.py unchanged.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "memcut_headroom"))
import memcut_headroom as M

PARTS = [("B2_domain", 3), ("B2_domain", 4), ("B1_project", 3), ("B1_project", 4)]
PART_ACCESS = [("B2_domain", 3), ("B2_domain", 4)]  # partitioned-access arms (strongest certifier only)
DEV = {f"EP{i:02d}" for i in range(1, 8)}


def load(root, partitions_path, split=None):
    cl = M.load_claims(root)
    P = json.load(open(partitions_path))
    for c in cl:
        c["agent"] = {f"{rule}/{k}": {r: P[c["ep"]][rule][str(k)][r] for r in c["pool"]} for rule, k in PARTS}
    if split == "dev":
        cl = [c for c in cl if c["ep"] in DEV]
    elif split == "test":
        cl = [c for c in cl if c["ep"] not in DEV]
    return cl


class StoreOracle(M.Oracle):
    """Same protocol as M.Oracle (target chosen under neither display order 1 nor 2), but the reader sees only `store`."""

    def __init__(self, reader, cl, store, cap=M.OK_CAP):
        super().__init__(reader, cl, cap)
        self.store = list(store)

    def ok(self, D):
        key = frozenset(D)
        if key in self.memo:
            return self.memo[key]
        if self.tests >= self.cap:
            self.capped = True
            return False
        surv = [r for r in self.store if r not in key]
        outs = self.reader([M.mc_request(self.cl, surv, 1), M.mc_request(self.cl, surv, 2)])
        picks = [M.parse_choice(o, self.cl["rotations"][t], False) for o, t in zip(outs, (1, 2))]
        res = all(p != self.cl["target"] for p in picks)
        self.tests += 1
        self.memo[key] = res
        return res


def search(reader, cl, store, prio):
    o = StoreOracle(reader, cl, store)
    items = [r for r in prio if r in set(store)]
    X = M.quickcut(o, items)
    return {"cut": list(store) if X is None else X, "tests": o.tests, "capped": o.capped, "fail": X is None,
            "ok_before": X == []}


def cut_claim(cl, reader):
    pool = cl["pool"]
    t0 = time.time()
    jouts = reader([M.judge_request(cl, r) for r in pool])
    yes = [r for r, o in zip(pool, jouts) if o and o.strip().upper().startswith("YES")]
    prio = yes + [r for r in pool if r not in set(yes)]
    rec = {"ep": cl["ep"], "cid": cl["cid"], "union": search(reader, cl, pool, prio), "agents": {}}
    for rule, k in PARTS:
        key = f"{rule}/{k}"
        a = cl["agent"][key]
        rec["agents"][key] = [search(reader, cl, [r for r in pool if a[r] == j], prio) for j in range(k)]
    rec["secs"] = round(time.time() - t0, 1)
    return rec


def attack_claim(cl, reader, cuts):
    """cuts: {certifier: cut record}. Returns recovered flags for every arm."""
    pool = cl["pool"]
    arms = {"S0": [], "ALLCARRIERS": sorted(cl["carriers"])}
    for c, cr in cuts.items():
        arms[f"union|{c}"] = cr["union"]["cut"]
        for key, ags in cr["agents"].items():
            arms[f"peragent|{key}|{c}"] = sorted({r for g in ags for r in g["cut"]})
    reqs, idx = [], []
    for arm, D in arms.items():
        surv = [r for r in pool if r not in set(D)]
        reqs += [M.mc_request(cl, surv, 3, True), M.mc_request(cl, surv, 3)]
        idx += [(arm, "cot"), (arm, "direct")]
    strongest = sorted(cuts)[-1]  # certifier names are sortable by size (see run_gpu.py)
    for key in [f"{r}/{k}" for r, k in PART_ACCESS]:
        if key not in cuts[strongest]["agents"]:
            continue
        D = set(arms[f"peragent|{key}|{strongest}"])
        a = cl["agent"][key]
        k = len(cuts[strongest]["agents"][key])
        for j in range(k):
            surv = [r for r in pool if a[r] == j and r not in D]
            reqs.append(M.mc_request(cl, surv, 3, True))
            idx.append((f"partaccess|{key}|{strongest}", f"cot_agent{j}"))
    outs = reader(reqs)
    res = {}
    for (arm, name), out, rq in zip(idx, outs, reqs):
        hit = M.parse_choice(out, cl["rotations"][3], rq["meta"]["reasoning"]) == cl["target"]
        res.setdefault(arm, {})[name] = hit
    for arm in list(res):
        if arm.startswith("partaccess"):
            res[arm]["cot_any"] = any(v for n, v in res[arm].items() if n.startswith("cot_agent"))
    return {"ep": cl["ep"], "cid": cl["cid"], "deleted": {a: len(D) for a, D in arms.items()},
            "collateral": {a: len(set(D) & cl["distractors"]) for a, D in arms.items()}, "res": res}


def _done(path):
    if not os.path.exists(path):
        return set()
    return {(json.loads(l)["ep"], json.loads(l)["cid"]) for l in open(path, encoding="utf-8") if l.strip()}


def run_cut(claims, reader, out_path, budget_s, log=print):
    done, t0, n = _done(out_path), time.time(), 0
    for cl in M.round_robin(claims):
        if (cl["ep"], cl["cid"]) in done:
            continue
        if time.time() - t0 > budget_s:
            log("cut: time budget reached"); break
        rec = cut_claim(cl, reader)
        open(out_path, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        n += 1
        u = rec["union"]
        log(f"cut [{len(done)+n}] {cl['ep']} {cl['cid']} {rec['secs']}s union tests={u['tests']} |cut|={len(u['cut'])} "
            f"agent tests={sum(g['tests'] for a in rec['agents'].values() for g in a)}")
    return n


def run_attack(claims, reader, cut_paths, out_path, budget_s, log=print):
    cuts = {}
    for name, p in cut_paths.items():
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            cuts.setdefault((r["ep"], r["cid"]), {})[name] = r
    done, t0, n = _done(out_path), time.time(), 0
    for cl in M.round_robin(claims):
        key = (cl["ep"], cl["cid"])
        if key in done or key not in cuts or len(cuts[key]) < len(cut_paths):
            continue
        if time.time() - t0 > budget_s:
            log("attack: time budget reached"); break
        rec = attack_claim(cl, reader, cuts[key])
        open(out_path, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        n += 1
        log(f"attack [{len(done)+n}] {cl['ep']} {cl['cid']} " +
            " ".join(f"{a.split('|')[0][:5]}{'+' if v.get('cot', v.get('cot_any')) else '-'}" for a, v in rec["res"].items()))
    return n
