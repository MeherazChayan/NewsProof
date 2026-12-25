"""Project measured V6 results onto the whole dataset. A simulation, not a test: no new claim is run here.

python experiments/projection/project.py --master newsproof_master.csv --gold backend/benchmark25/gold 
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
S, C, N, K = "Supported", "Contradicted", "Insufficient Evidence", "Conflicting Evidence"
LABEL = {"Supported": S, "Refuted": C, "Not Enough Evidence": N, "Conflicting Evidence/Cherrypicking": K}
SYSTEMS = {"V6": ("v6-final/results.csv", "v6"), "No evidence": ("v6-final/results.csv", "no_evidence"),
           "V6, development claims": ("v6-dev100/results-rerun.csv", "v6_rerun")}
DRAWS = 4000


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k/n, 1 + z*z/n
    mid, half = p + z*z/(2*n), z*sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (mid-half)/d, (mid+half)/d


def rates(verdicts):
    """For each label: share right, share given Supported or Contradicted."""
    out = {y: (sum(v == y for v in vs)/len(vs), sum(v in (S, C) for v in vs)/len(vs)) for y, vs in verdicts.items()}
    # Conflict-labelled claims were never run. They count as wrong, and are decided as often as the average measured label.
    out[K] = (0.0, sum(d for _, d in out.values())/len(out))
    return out


def scores(right, decided, mix):
    total = sum(mix.values())
    said = sum(decided.values())
    good = right[S] + right[C]
    known = total - mix[K]
    said3 = said - decided[K]
    return dict(accuracy=sum(right.values())/total, accuracy_without_conflict=sum(right.values())/known,
                decided=said/total, right_when_decides=good/said if said else 0,
                right_when_decides_without_conflict=good/said3 if said3 else 0,
                coverage=(decided[S]+decided[C])/(mix[S]+mix[C]))


def project(verdicts, mix, pages=(1,), seed=2026):
    """Point estimate, and a 95% range from simulating every claim DRAWS times with resampled test results.
    pages holds 1 for each sampled page whose text contained its claim, and 0 for the others."""
    usable = sum(pages)/len(pages)
    mix = Counter({y: mix.get(y, 0) for y in (S, C, N, K)})
    r = rates(verdicts)
    point = scores({y: mix[y]*usable*r[y][0] for y in mix}, {y: mix[y]*usable*r[y][1] for y in mix}, mix)
    rng, draws = random.Random(seed), defaultdict(list)
    for _ in range(DRAWS):
        r = rates({y: rng.choices(vs, k=len(vs)) for y, vs in verdicts.items()})
        right, decided = {}, {}
        share = sum(rng.choices(pages, k=len(pages)))/len(pages)
        for y, n in mix.items():
            opened = rng.binomialvariate(n, share)
            decided[y] = rng.binomialvariate(opened, min(1, r[y][1]))
            hit = r[y][0]
            if y in (S, C):   # a right answer is itself a decided one
                right[y] = rng.binomialvariate(decided[y], min(1, hit/r[y][1])) if r[y][1] else 0
            else:
                right[y] = rng.binomialvariate(opened, hit)
        for k, v in scores(right, decided, mix).items():
            draws[k].append(v)
    ends = {k: (sorted(v)[int(.025*DRAWS)], sorted(v)[int(.975*DRAWS)-1]) for k, v in draws.items()}
    return {k: (point[k], *ends[k]) for k in point}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--master", required=True)
    p.add_argument("--gold", help="folder with averitec_train.json and averitec_dev.json, for claim types")
    args = p.parse_args()
    master = rows(args.master)
    results = {}
    for name, (path, column) in SYSTEMS.items():
        results[name] = [(r["record_id"], r["expected"], r[column]) for r in rows(HERE.parent / path)]
    by_label = {name: {y: [v for _, e, v in rs if e == y] for y in (S, C, N)} for name, rs in results.items()}
    mixes = defaultdict(Counter)
    for r in master:
        mixes[r["content_type"]][LABEL[r["source_label"]]] += 1
    mixes["All source claims"] = mixes["Text"] + mixes["Image and text"]
    pages = [int(r["claim_in_text"]) for r in rows(HERE/"url-sample.csv")]
    table = []

    def add(group, system, mix, pages=(1,)):
        for metric, (x, lo, hi) in project(by_label[system], mix, pages).items():
            table.append(dict(group=group, system=system, inputs=sum(mix.values()), metric=metric,
                              projected=round(x, 3), low=round(lo, 3), high=round(hi, 3)))
        table.append(dict(group=group, system="Always Contradicted", inputs=sum(mix.values()), metric="accuracy",
                          projected=round(mix[C]/sum(mix.values()), 3), low="", high=""))
    for system in SYSTEMS:
        for group in ("Text", "Image and text", "All source claims"):
            add(group, system, mixes[group])
        add("URL, if every page worked", system, mixes["URL"])
        add("URL, at the measured page rate", system, mixes["URL"], pages)
    if args.gold:
        gold = {s: json.loads((Path(args.gold)/f"averitec_{f}.json").read_text(encoding="utf8"))
                for s, f in (("train", "train"), ("development", "dev"))}
        types, kinds = {}, defaultdict(Counter)
        for r in master:
            if r["content_type"] != "Text":
                continue
            _, part, number = r["source_record_id"].split(":")
            record = gold[part][int(number)-1]
            assert record["claim"].strip() == r["input_text"].strip() and record["label"] == r["source_label"]
            types[r["record_id"]] = record["claim_types"]
            for t in record["claim_types"]:
                kinds[t][LABEL[r["source_label"]]] += 1
        for t, mix in sorted(kinds.items(), key=lambda x: -sum(x[1].values())):
            add("Type: " + t, "V6", mix)
        measured = []
        for system, rs in results.items():
            for t in kinds:
                own = [(e, v) for key, e, v in rs if t in types[key]]
                said = [(e, v) for e, v in own if v in (S, C)]
                hits, good = sum(e == v for e, v in own), sum(e == v for e, v in said)
                a, b = wilson(hits, len(own)) or ("", ""), wilson(good, len(said)) or ("", "")
                measured.append(dict(type=t, system=system, claims=len(own), right=hits, low=round(a[0], 3), high=round(a[1], 3),
                                     decided=len(said), decided_right=good, decided_low=b[0] and round(b[0], 3),
                                     decided_high=b[1] and round(b[1], 3)))
        save("measured-by-type.csv", measured)
    save("projection.csv", table)
    for r in table:
        if r["metric"] in ("accuracy", "right_when_decides", "right_when_decides_without_conflict", "coverage"):
            print(r)


def save(name, table):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, list(table[0]))
        out.writeheader()
        out.writerows(table)


if __name__ == "__main__":
    main()
