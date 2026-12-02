"""Deletion-safe routing (CPU, no LLM; exploratory: all 456 claims are already seen).
Write-time routing policies over MemCut exchanges at k agents:
  DOMAIN : per-domain specialists (B2, frozen in data/memcut_partitions.json)
  STICKY : domain routing, but an exchange that mentions an entity already routed follows that entity's agent
           (entities = capitalised tokens not at sentence start; uses no knowledge of facts, evidence or deletions)
Metrics: leak after per-agent deletion with the annotation-exact stub reader; utility proxies: domain purity (share of
exchanges on the agent of their own domain) and load balance (largest agent share)."""
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ds

M = ds.M
ROOT = os.path.join(HERE, "..", "..", "data", "memcut", "unzipped")
with open(os.path.join(HERE, "..", "..", "data", "memcut_partitions.json"), encoding="utf-8") as source:
    PARTS = json.load(source)
STOP = {
    "I", "I'm", "I've", "I'll", "I'd", "The", "A", "An", "And", "But", "So", "Yes", "No", "Ok", "OK", "Okay",
    "Thanks", "Thank", "Hi", "Hey", "Hello", "Sure", "Also", "Then", "This", "That", "It", "It's", "My", "We",
    "You", "Your", "What", "When", "Where", "Why", "How", "Can", "Could", "Would", "Should", "Do", "Does",
    "Did", "Is", "Are", "Was", "Were", "If", "Or", "For", "Just", "Maybe", "Please", "Let", "Here", "There",
    "Now", "Well", "Oh", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
}


def entities(text):
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        toks = re.findall(r"[A-Za-z][A-Za-z'\-]+", sent)
        out += [t for t in toks[1:] if t[0].isupper() and t not in STOP and len(t) > 2]
    return out


def exchanges(ep):
    path = os.path.join(ROOT, "data", ep, "public", f"{ep}.json")
    with open(path, encoding="utf-8") as source:
        S = json.load(source)
    ex = []
    for s in S["sessions"]:
        cur = None
        for t in s["turns"]:
            if t["role"] == "user" or cur is None:
                ex.append({"ids": [], "text": ""}); cur = ex[-1]
            cur["ids"].append(t["id"]); cur["text"] += " " + t["text"]
    return ex


def route(ep, k, sticky):
    dom = PARTS[ep]["B2_domain"][str(k)]
    ent_agent, assign, purity = {}, {}, []
    for e in exchanges(ep):
        d = dom[e["ids"][0]]
        ents = entities(e["text"])
        a = d
        if sticky:
            known = Counter(ent_agent[x] for x in ents if x in ent_agent)
            if known:
                a = known.most_common(1)[0][0]
            for x in set(ents):
                ent_agent.setdefault(x, a)
        for r in e["ids"]:
            assign[r] = a
        purity.append(a == d)
    return assign, float(np.mean(purity))


def main():
    # Keep module imports side-effect-free so dev-only callers can use route()
    # without loading sealed test episodes.
    claims = ds.M.load_claims(ROOT)
    by_ep = {}
    for claim in claims:
        by_ep.setdefault(claim["ep"], []).append(claim)
    reader, state = M.make_stub_reader({(claim["ep"], claim["cid"]): claim for claim in claims})
    for k in (3, 4):
        for name, sticky in (("DOMAIN", False), ("STICKY", True)):
            leak, split, purity, load = [], [], [], []
            for ep, episode_claims in sorted(by_ep.items()):
                assign, score = route(ep, k, sticky)
                purity.append(score)
                counts = Counter(assign.values())
                load.append(max(counts.values()) / sum(counts.values()))
                for claim in episode_claims:
                    state["cl"] = claim
                    agent = {record: assign[record] for record in claim["pool"]}
                    cuts = [ds.search(reader, claim, [record for record in claim["pool"] if agent[record] == index],
                                      claim["pool"])["cut"] for index in range(k)]
                    deleted = {record for cut in cuts for record in cut}
                    survivors = set(claim["pool"]) - deleted
                    leak.append(any(minset <= survivors for minset in claim["minsets"]))
                    split.append(any(len({agent[record] for record in minset}) > 1
                                     for minset in claim["minsets"]))
            print(f"k={k} {name:7s} leak after per-agent deletion {np.mean(leak):.3f} "
                  f"| any sufficient set split {np.mean(split):.3f} | domain purity {np.mean(purity):.3f} "
                  f"| largest agent share {np.mean(load):.3f}", flush=True)


if __name__ == "__main__":
    main()
