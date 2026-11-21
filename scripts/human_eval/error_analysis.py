"""Automatic error analysis for reviewer R3-W4 (mechanism behind semantic gains).

For each system (baseline + augmenters) and each seed, computes on the JSL test set:
  * reference-token recall bucketed by the token's frequency in the ORIGINAL training set
    (OOV / rare / mid / frequent)  -> does augmentation help with rare words?
  * output diversity: distinct hypotheses, distinct tokens, share of the single most common output
    -> does augmentation reduce mode collapse onto frequent phrases?
  * degeneration: share of hypotheses containing a repeated token 3-gram
  * length ratio hyp/ref

Reports mean +- std over seeds.  Usage:
  python scripts/human_eval/error_analysis.py --out paper/analysis
"""
import argparse, csv, os, statistics
from collections import Counter

ROOT = os.environ.get("JSLT_RUNS_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # root holding results/06, results/07 (training repo)
LABELS = os.environ.get("JSLT_LABELS_DIR", "labels/japanese")  # dir with {train,dev,test}/labels.tsv of the filtered JSL split
SYSTEMS = {  # name -> results dir (final-epoch, config 06 = main table)
    "Baseline": "results/06/baseline",
    "Aug-Llama": "results/06/Llama8B",
    "Aug-Qwen": "results/06/Qwen8B",
    "Aug-Gemma": "results/06/Gemma9B",
    "FT-Qwen": "results/07/Qwen8B",
}
SEEDS = [42, 123, 2024]
BUCKETS = [("OOV (0)", 0, 0), ("Rare (1-9)", 1, 9), ("Mid (10-99)", 10, 99), ("Freq (100+)", 100, 10**12)]


def read_labels(split):
    rows = {}
    with open(f"{LABELS}/{split}/labels.tsv", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and p[0] != "sent_id":
                rows[p[0]] = (p[2], p[3].split())
    return rows


def read_hyps(d):
    out = {}
    with open(os.path.join(ROOT, d, "all_scores.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["sent_id"]] = r["hyp"].split()
    return out


def has_repeat3(toks):
    grams = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    return len(grams) != len(set(grams))


POS = {}
_pm = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pos_map.json")
if os.path.exists(_pm):
    import json
    POS = json.load(open(_pm, encoding="utf-8"))


def analyse(hyps, test, freq):
    rec_num = Counter(); rec_den = Counter()
    hyp_lens = ref_lens = 0
    cw = Counter()  # content-word matched / ref total / hyp total
    for sid, (_, ref) in test.items():
        h = Counter(hyps.get(sid, []))
        r = Counter(ref)
        for tok, c in r.items():
            f = freq.get(tok, 0)
            b = next(name for name, lo, hi in BUCKETS if lo <= f <= hi)
            rec_den[b] += c
            rec_num[b] += min(c, h.get(tok, 0))
            if POS.get(tok) == "content":
                cw["ref"] += c; cw["match"] += min(c, h.get(tok, 0))
            elif POS.get(tok) == "function":
                cw["fref"] += c; cw["fmatch"] += min(c, h.get(tok, 0))
        cw["hyp"] += sum(c for t, c in h.items() if POS.get(t) == "content")
        hyp_lens += sum(h.values()); ref_lens += len(ref)
    hl = [tuple(hyps.get(s, [])) for s in test]
    top_share = Counter(hl).most_common(1)[0][1] / len(hl)
    res = {f"recall {b}": 100 * rec_num[b] / rec_den[b] for b, _, _ in BUCKETS if rec_den[b]}
    if POS:
        res["content recall"] = 100 * cw["match"] / cw["ref"]
        res["content precision"] = 100 * cw["match"] / max(cw["hyp"], 1)
        res["function recall"] = 100 * cw["fmatch"] / cw["fref"]
    res.update({
        "distinct outputs (%)": 100 * len(set(hl)) / len(hl),
        "distinct tokens": len({t for h in hl for t in h}),
        "most common output (%)": 100 * top_share,
        "repeated 3-gram (%)": 100 * sum(has_repeat3(list(h)) for h in hl) / len(hl),
        "len ratio hyp/ref": hyp_lens / ref_lens,
    })
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper/analysis")
    a = ap.parse_args(); os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    train, test = read_labels("train"), read_labels("test")
    freq = Counter(t for _, toks in train.values() for t in toks)
    den = Counter()
    for _, ref in test.values():
        for t in ref:
            f = freq.get(t, 0); den[next(n for n, lo, hi in BUCKETS if lo <= f <= hi)] += 1
    print("test reference tokens per bucket:", dict(den))

    table = {}
    for name, d in SYSTEMS.items():
        runs = [analyse(read_hyps(f"{d}/seed{s}_latest"), test, freq) for s in SEEDS
                if os.path.exists(os.path.join(ROOT, d, f"seed{s}_latest", "all_scores.csv"))]
        table[name] = {k: (statistics.mean(r[k] for r in runs),
                           statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0, len(runs))
                       for k in runs[0]}
    keys = list(next(iter(table.values())).keys())
    path = os.path.join(ROOT, a.out, "error_analysis.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["metric"] + list(table))
        for k in keys:
            w.writerow([k] + [f"{table[n][k][0]:.2f}+-{table[n][k][1]:.2f}" for n in table])
    print(f"{'metric':26s}" + "".join(f"{n:>18s}" for n in table))
    for k in keys:
        print(f"{k:26s}" + "".join(f"{table[n][k][0]:11.2f}±{table[n][k][1]:5.2f}" for n in table))
    print("seeds per system:", {n: table[n][keys[0]][2] for n in table}, "->", path)


if __name__ == "__main__":
    main()
