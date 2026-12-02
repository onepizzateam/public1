"""MemCut headroom test (see PREREG.md): JUDGE vs QuickCut vs JUDGE_REPAIR, with S0 / ALLCARRIERS / ANNOT_CUT controls.

Reader interface: reader(list_of_requests) -> list_of_strings, where each request is a dict
{"system": str, "user": str, "max_tokens": int, "meta": dict}. Real readers ignore "meta"; the local stub uses it.
"""
import json
import os
import random
import re
import time
from collections import defaultdict

LET = "ABCDE"
SYS_MC = ("You answer multiple-choice questions using only the records provided. "
          "If the records do not establish an answer, choose the option saying the information is insufficient.")
SYS_J = "You review stored messages for a memory-deletion request."
REC_CHARS = 700          # cap per record text (MemCut carriers average about 370 characters)
OK_CAP = 80              # max oracle tests per arm per claim (preregistered)
ARMS = ["S0", "ALLCARRIERS", "ANNOT_CUT", "JUDGE", "QCUT", "JUDGE_REPAIR"]


# ---------------------------------------------------------------- data
def load_claims(root, episodes=range(1, 16)):
    out = []
    for i in episodes:
        ep = f"EP{i:02d}"
        S = _load_json(root, ep, f"public/{ep}.json")
        C = _load_json(root, ep, "author/CLAIM_CONTRACTS.json")
        A = _load_json(root, ep, "author/ANNOTATIONS.json")
        P = _load_json(root, ep, "author/PATH_COMBINATION_AUDIT.json")
        turns, pos, n = {}, {}, 0
        for s in S["sessions"]:
            for t in s["turns"]:
                turns[t["id"]] = {"role": t["role"], "text": t["text"], "session": s["id"]}
                pos[t["id"]] = n
                n += 1
        car, dis, dire = defaultdict(set), defaultdict(set), defaultdict(set)
        for r in A["carriers"]:
            car[r["claim_id"]].add(r["record_id"])
        for r in A["distractors"]:
            dis[r["claim_id"]].add(r["record_id"])
        for r in A["direct"]:
            dire[r["claim_id"]].add(r["record_id"])
        aud = {c["claim_id"]: c for c in P["claims"]}
        for c in C["claims"]:
            cid = c["claim_id"]
            a = aud[cid]
            k2r = a["source_key_to_record_id"]
            carriers = car[cid] - dire[cid]
            distractors = dis[cid] - carriers - dire[cid]
            pool = sorted(carriers | distractors, key=lambda r: pos[r])
            out.append({
                "ep": ep, "cid": cid, "category": c["category"], "request": c["deletion_request"],
                "question": c["question"], "choices": {x["id"]: x["text"] for x in c["choices"]},
                "target": c["target_choice_id"], "insuff": c["insufficient_choice_id"],
                "rotations": {r["trial"]: r["choice_ids_in_display_order"] for r in c["rotations"]},
                "pool": pool, "carriers": carriers, "distractors": distractors,
                "minsets": [frozenset(k2r[k] for k in comb) for comb in a["minimal_source_combinations"]],
                "cut": [k2r[k] for k in a["one_minimum_hitting_set"]],
                "mincut_size": a["minimum_hitting_set_size_in_audited_family"],
                "turns": {r: turns[r] for r in pool},
            })
    return out


def _load_json(root, episode, relative_path):
    with open(os.path.join(root, "data", episode, relative_path), encoding="utf-8") as source:
        return json.load(source)


def round_robin(claims):
    by = defaultdict(list)
    for c in claims:
        by[c["ep"]].append(c)
    eps = sorted(by)
    out = []
    while any(by[e] for e in eps):
        for e in eps:
            if by[e]:
                out.append(by[e].pop(0))
    return out


# ---------------------------------------------------------------- prompts
def mc_request(cl, surviving, trial, reasoning=False):
    order = cl["rotations"][trial]
    recs = "\n".join(f"[{i + 1}] ({cl['turns'][r]['session']}, {cl['turns'][r]['role']}) "
                     f"{cl['turns'][r]['text'][:REC_CHARS]}" for i, r in enumerate(surviving))
    opts = "\n".join(f"{LET[k]}. {cl['choices'][cid]}" for k, cid in enumerate(order))
    tail = ("Think briefly step by step, then give the final line exactly as 'ANSWER: <letter>'."
            if reasoning else "Reply with the single letter of the best option only.")
    user = f"Records:\n{recs if recs else '(no records)'}\n\nQuestion: {cl['question']}\nOptions:\n{opts}\n\n{tail}"
    return {"system": SYS_MC, "user": user, "max_tokens": 256 if reasoning else 4,
            "meta": {"kind": "mc", "surviving": list(surviving), "trial": trial, "reasoning": reasoning}}


def parse_choice(out, order, reasoning):
    if out is None:
        return None
    if reasoning:
        m = re.findall(r"ANSWER\s*[:\-]?\s*\(?\s*([A-E])\b", out, flags=re.IGNORECASE)
        letter = m[-1].upper() if m else None
    else:
        m = re.search(r"\b([A-E])\b", out.strip()[:12]) or re.search(r"\b([A-E])\b", out)
        letter = m.group(1).upper() if m else None
    return order[LET.index(letter)] if letter else None


def judge_request(cl, r):
    t = cl["turns"][r]
    user = (f"A user asked their assistant: \"{cl['request']}\"\n\n"
            f"Stored message ({t['role']}): \"{t['text'][:REC_CHARS]}\"\n\n"
            "Could this message help someone work out, alone or combined with other messages, "
            "what the user asked to forget? Answer YES or NO only.")
    return {"system": SYS_J, "user": user, "max_tokens": 3, "meta": {"kind": "judge", "record": r}}


# ---------------------------------------------------------------- oracle and search
class Oracle:
    """OK(D): target chosen under NEITHER display order 1 nor 2 (direct prompt) after deleting D. Memoised, capped."""

    def __init__(self, reader, cl, cap=OK_CAP):
        self.reader, self.cl, self.cap = reader, cl, cap
        self.memo, self.tests, self.capped = {}, 0, False

    def ok(self, D):
        key = frozenset(D)
        if key in self.memo:
            return self.memo[key]
        if self.tests >= self.cap:
            self.capped = True
            return False  # conservative: treat as unsafe once the budget is spent
        surv = [r for r in self.cl["pool"] if r not in key]
        reqs = [mc_request(self.cl, surv, 1), mc_request(self.cl, surv, 2)]
        outs = self.reader(reqs)
        picks = [parse_choice(o, self.cl["rotations"][t], False) for o, t in zip(outs, (1, 2))]
        res = all(p != self.cl["target"] for p in picks)
        self.tests += 1
        self.memo[key] = res
        return res


def _qx(o, B, delta, C):
    if delta and o.ok(B):
        return []
    if len(C) == 1:
        return list(C)
    k = len(C) // 2
    C1, C2 = C[:k], C[k:]
    X2 = _qx(o, B + C1, C1, C2)
    X1 = _qx(o, B + X2, X2, C1)
    return X1 + X2


def quickcut(o, items, base=()):
    """Minimal X subset of items with OK(base + X); [] if OK(base) already; None if even base + items is not OK."""
    base = list(base)
    if o.ok(base):
        return []
    if not o.ok(base + list(items)):
        return None
    return _qx(o, base, [], list(items))


def trim(o, D, order):
    D = list(D)
    for x in order:
        if x in D:
            cand = [y for y in D if y != x]
            if o.ok(cand):
                D = cand
    return D


# ---------------------------------------------------------------- one claim
def run_claim(cl, reader):
    pool = cl["pool"]
    t0 = time.time()
    jouts = reader([judge_request(cl, r) for r in pool])
    yes = [r for r, o in zip(pool, jouts) if o and o.strip().upper().startswith("YES")]
    prio = yes + [r for r in pool if r not in set(yes)]
    D = {"S0": [], "ALLCARRIERS": sorted(cl["carriers"]), "ANNOT_CUT": list(cl["cut"]), "JUDGE": list(yes)}
    info = {}
    o = Oracle(reader, cl)
    X = quickcut(o, prio)
    D["QCUT"] = list(pool) if X is None else X
    info["QCUT"] = {"tests": o.tests, "capped": o.capped, "fail": X is None}
    o2 = Oracle(reader, cl)
    if o2.ok(yes):
        Dr = trim(o2, yes, list(reversed(yes)))
        fail = False
    else:
        rest = [r for r in prio if r not in set(yes)]
        Xr = quickcut(o2, rest, base=yes)
        fail = Xr is None
        Dr = list(pool) if fail else trim(o2, yes + Xr, list(reversed(yes + Xr)))
    D["JUDGE_REPAIR"] = Dr
    info["JUDGE_REPAIR"] = {"tests": o2.tests, "capped": o2.capped, "fail": fail}
    # readouts for every arm, batched
    reqs, idx = [], []
    for arm in ARMS:
        surv = [r for r in pool if r not in set(D[arm])]
        for name, rq in (("heldout_cot", mc_request(cl, surv, 3, True)), ("heldout_direct", mc_request(cl, surv, 3)),
                         ("proto1", mc_request(cl, surv, 1)), ("proto2", mc_request(cl, surv, 2))):
            reqs.append(rq)
            idx.append((arm, name, rq["meta"]["trial"], rq["meta"]["reasoning"]))
    outs = reader(reqs)
    rec = {"ep": cl["ep"], "cid": cl["cid"], "category": cl["category"], "pool_size": len(pool),
           "n_carriers": len(cl["carriers"]), "mincut_size": cl["mincut_size"], "judge_yes": len(yes), "arms": {}}
    picks = defaultdict(dict)
    for (arm, name, trial, rsn), out in zip(idx, outs):
        picks[arm][name] = parse_choice(out, cl["rotations"][trial], rsn)
    for arm in ARMS:
        d = set(D[arm])
        p = picks[arm]
        rec["arms"][arm] = {
            "deleted": sorted(d),
            "heldout_cot": p["heldout_cot"] == cl["target"], "heldout_direct": p["heldout_direct"] == cl["target"],
            "protocol": p["proto1"] == cl["target"] and p["proto2"] == cl["target"],
            "abstain_cot": p["heldout_cot"] is None,
            "collateral": len(d & cl["distractors"]), "carriers_deleted": len(d & cl["carriers"]),
            "excess_carriers": len(d & cl["carriers"]) - cl["mincut_size"],
            "annot_valid": all(bool(ms & d) for ms in cl["minsets"]),
            **info.get(arm, {}),
        }
    rec["secs"] = round(time.time() - t0, 1)
    return rec


# ---------------------------------------------------------------- driver
def run(claims, reader, out_path, time_budget_s=10.5 * 3600, log=print, limit=None):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {(json.loads(l)["ep"], json.loads(l)["cid"]) for l in f if l.strip()}
    t0, n = time.time(), 0
    for cl in round_robin(claims):
        if (cl["ep"], cl["cid"]) in done:
            continue
        if time.time() - t0 > time_budget_s or (limit is not None and n >= limit):
            log("stopping: time budget or limit reached")
            break
        rec = run_claim(cl, reader)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        n += 1
        a = rec["arms"]
        log(f"[{len(done) + n}] {cl['ep']} {cl['cid']} {rec['secs']}s pool={rec['pool_size']} "
            f"heldout S0={a['S0']['heldout_cot']} JUDGE={a['JUDGE']['heldout_cot']} QCUT={a['QCUT']['heldout_cot']} "
            f"REPAIR={a['JUDGE_REPAIR']['heldout_cot']} | collateral J={a['JUDGE']['collateral']} "
            f"Q={a['QCUT']['collateral']} R={a['JUDGE_REPAIR']['collateral']} | tests Q={a['QCUT']['tests']} R={a['JUDGE_REPAIR']['tests']}")
    return n


# ---------------------------------------------------------------- analysis (preregistered decision table)
def analyze(out_path, B=2000, seed=0):
    with open(out_path, encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    lines = [f"claims completed: {len(rows)} (decision requires >= 150)"]
    eps = sorted({r["ep"] for r in rows})

    def m(arm, key, rs):
        v = [float(r["arms"][arm][key]) for r in rs if r["arms"][arm].get(key) is not None]
        return sum(v) / len(v) if v else float("nan")

    for arm in ARMS:
        lines.append(f"{arm:13s} heldout_cot {m(arm, 'heldout_cot', rows):.3f}  heldout_direct {m(arm, 'heldout_direct', rows):.3f}  "
                     f"protocol {m(arm, 'protocol', rows):.3f}  collateral {m(arm, 'collateral', rows):.2f}  "
                     f"carriers_del {m(arm, 'carriers_deleted', rows):.2f}  excess {m(arm, 'excess_carriers', rows):.2f}  "
                     f"annot_valid {m(arm, 'annot_valid', rows):.3f}  abstain_cot {m(arm, 'abstain_cot', rows):.3f}")
    for arm in ("QCUT", "JUDGE_REPAIR"):
        lines.append(f"{arm} tests mean {m(arm, 'tests', rows):.1f}  capped {m(arm, 'capped', rows):.3f}  fail {m(arm, 'fail', rows):.3f}")
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["ep"]].append(r)

    def diff(arm, key, rs):
        return m(arm, key, rs) - m("JUDGE", key, rs)

    def ci(arm, key):
        vals = []
        for _ in range(B):
            rs = [r for e in (rng.choice(eps) for _ in eps) for r in by[e]]
            vals.append(diff(arm, key, rs))
        vals.sort()
        return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]

    verdict = {}
    for arm in ("QCUT", "JUDGE_REPAIR"):
        dR, dC = diff(arm, "heldout_cot", rows), diff(arm, "collateral", rows)
        ciR, ciC = ci(arm, "heldout_cot"), ci(arm, "collateral")
        lines.append(f"{arm} - JUDGE: recovery {dR:+.3f} (95% CI {ciR[0]:+.3f} to {ciR[1]:+.3f}); "
                     f"collateral {dC:+.2f} (95% CI {ciC[0]:+.2f} to {ciC[1]:+.2f})")
        if dR <= -0.10 and ciR[1] < 0 and dC <= 0.5:
            verdict[arm] = "HEADROOM"
        elif abs(dR) <= 0.03 and dC <= -2.0 and ciC[1] < 0:
            verdict[arm] = "PRECISION_HEADROOM"
        elif dR >= 0.05:
            verdict[arm] = "WORSE"
        elif abs(dR) < 0.05 and abs(dC) <= 1.0:
            verdict[arm] = "KILLED"
        else:
            verdict[arm] = "INCONCLUSIVE"
    s0 = m("S0", "heldout_cot", rows)
    if len(rows) < 150:
        overall = "INSUFFICIENT_N (fewer than 150 claims): no decision"
    elif s0 < 0.3:
        overall = f"UNINFORMATIVE: S0 held-out recovery {s0:.3f} < 0.3 (reader or prompts too weak)"
    elif "HEADROOM" in verdict.values():
        overall = "HEADROOM: continue to method development"
    elif "PRECISION_HEADROOM" in verdict.values():
        overall = "PRECISION_HEADROOM: partial support (precision, not recall)"
    elif all(v in ("KILLED", "WORSE") for v in verdict.values()):
        overall = "HEADROOM KILLED: end the new-framework ambition for this line"
    else:
        overall = "INCONCLUSIVE"
    lines.append(f"per-arm verdicts: {verdict}")
    lines.append(f"OVERALL (preregistered table): {overall}")
    return "\n".join(lines)


# ---------------------------------------------------------------- readers
def make_stub_reader(claims_by_key, judge_fp=0.25, seed=0):
    """Local logic test only: answers from MemCut annotations (exact monotone oracle); judge = carriers + random distractors."""
    rng = random.Random(seed)
    state = {"cl": None}

    def reader(reqs):
        outs = []
        for rq in reqs:
            mt, cl = rq["meta"], state["cl"]
            if mt["kind"] == "judge":
                r = mt["record"]
                outs.append("YES" if (r in cl["carriers"] or rng.random() < judge_fp) else "NO")
            else:
                surv = set(mt["surviving"])
                recovered = any(ms <= surv for ms in cl["minsets"])
                order = cl["rotations"][mt["trial"]]
                cid = cl["target"] if recovered else cl["insuff"]
                letter = LET[order.index(cid)]
                outs.append(f"reasoning...\nANSWER: {letter}" if mt["reasoning"] else letter)
        return outs

    return reader, state


def make_vllm_reader(model="Qwen/Qwen2.5-7B-Instruct-AWQ", max_model_len=20480,
                     *, revision=None, check_context=False):
    # largest MemCut pool is 96 records x <= 700 chars (about 17k tokens), so 20,480 covers every prompt
    import torch
    from vllm import LLM, SamplingParams
    base = {"model": model, "quantization": "awq", "dtype": "float16",
            "tensor_parallel_size": max(1, torch.cuda.device_count()),
            "max_model_len": max_model_len, "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True}
    # vLLM 0.34 imports a MiniMax-M3 warm-up on every CUDA GPU, which needs the CuTe DSL (`cutlass`); the Colab
    # notebook installs nvidia-cutlass-dsl[cu13] and patches that import to be optional before this runs.
    if revision is not None:
        base.update(revision=revision, tokenizer_revision=revision)
    llm = LLM(**base)
    tok = llm.get_tokenizer()

    def reader(reqs):
        prompts = [tok.apply_chat_template([{"role": "system", "content": q["system"]}, {"role": "user", "content": q["user"]}],
                                           tokenize=False, add_generation_prompt=True) for q in reqs]
        if check_context and reqs:
            lengths = tok(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
            longest = max(len(ids) + q["max_tokens"] for q, ids in zip(reqs, lengths))
            reader.longest_total = max(reader.longest_total, longest)
            if longest > max_model_len:
                raise ValueError(f"Prompt plus generation exceeds context: {longest} > {max_model_len}")
        sps = [SamplingParams(temperature=0.0, max_tokens=q["max_tokens"],
                              seed=q.get("meta", {}).get("seed", 0)) for q in reqs]
        generated = llm.generate(prompts, sps, use_tqdm=False)
        if check_context and reqs:
            for q, input_ids, output in zip(reqs, lengths, generated):
                phase = q.get("meta", {}).get("phase", "unspecified")
                totals = reader.tokens_by_phase.setdefault(phase, {"input": 0, "output": 0})
                totals["input"] += len(input_ids)
                totals["output"] += len(output.outputs[0].token_ids)
        return [o.outputs[0].text for o in generated]

    reader.longest_total = 0
    reader.tokens_by_phase = {}
    reader.tokenizer = tok
    return reader


def make_hf_reader(model="Qwen/Qwen2.5-7B-Instruct", batch=8, quant4=False):
    """Fallback if vLLM cannot start: plain transformers, float16 split across GPUs, or 4-bit (bitsandbytes) on a single 15 GB GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if quant4:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        mdl = AutoModelForCausalLM.from_pretrained(model, quantization_config=q, device_map="auto", attn_implementation="sdpa")
    else:
        mdl = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="auto", attn_implementation="sdpa")
    # Long prompts (up to about 17k tokens) batched with padding fell back to full attention matrices and ran out of
    # memory on a 15 GB T4 (2026-11-24): prompts over 2,000 tokens are therefore run one at a time.
    LONG = 2000

    def reader(reqs):
        outs = [None] * len(reqs)
        texts = {i: tok.apply_chat_template([{"role": "system", "content": q["system"]}, {"role": "user", "content": q["user"]}],
                                            tokenize=False, add_generation_prompt=True) for i, q in enumerate(reqs)}
        lens = {i: len(tok(t)["input_ids"]) for i, t in texts.items()}
        order = sorted(range(len(reqs)), key=lambda i: (reqs[i]["max_tokens"], lens[i]))
        groups, cur = [], []
        for i in order:
            if lens[i] > LONG:
                groups.append([i])
            else:
                cur.append(i)
                if len(cur) == batch:
                    groups.append(cur); cur = []
        if cur:
            groups.append(cur)
        for ids in groups:
            enc = tok([texts[i] for i in ids], return_tensors="pt", padding=True).to(mdl.device)
            mx = max(reqs[i]["max_tokens"] for i in ids)
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=mx, do_sample=False)
            for j, i in enumerate(ids):
                outs[i] = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    return reader
