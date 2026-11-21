"""Score the filled human-evaluation workbooks (reviewer R3-W3).

  python scripts/human_eval/score_human_eval.py human_eval/rater1.xlsx human_eval/rater2.xlsx

Reports (per system, averaged over raters): adequacy, fluency, preference; Wilcoxon signed-rank
test on per-item rater-mean scores; inter-rater agreement (quadratic-weighted Cohen's kappa,
exact/within-1 agreement); Kendall tau between automatic metrics and human adequacy/fluency.
Writes human_eval/summary.txt and human_eval/table.tex.
"""
import csv, os, statistics, sys
from collections import Counter
from openpyxl import load_workbook
from scipy.stats import wilcoxon, kendalltau, binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "human_eval")
NAMES = {"baseline": "Baseline", "aug_qwen": "Aug--Qwen3-8B"}


def read_rater(path):
    ws = load_workbook(path, data_only=True)["評価 Rating"]
    rows = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not isinstance(r[0], int):
            continue
        vals = r[4:9]
        if any(v in (None, "") for v in vals):
            raise SystemExit(f"{os.path.basename(path)}: item {r[0]} is incomplete")
        rows[r[0]] = {"A_ad": int(vals[0]), "A_fl": int(vals[1]), "B_ad": int(vals[2]), "B_fl": int(vals[3]),
                      "pref": {"A": "A", "B": "B"}.get(str(vals[4]).strip().upper(), "tie")}
    return rows


def qwk(a, b, k=5):
    """Quadratic-weighted Cohen's kappa for ratings 1..k."""
    n = len(a); O = [[0] * k for _ in range(k)]
    for x, y in zip(a, b): O[x - 1][y - 1] += 1
    ha, hb = Counter(a), Counter(b)
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * O[i][j]; den += w * ha[i + 1] * hb[j + 1] / n
    return 1 - num / den if den else float("nan")


def main():
    paths = sys.argv[1:] or [os.path.join(OUT, "rater1.xlsx"), os.path.join(OUT, "rater2.xlsx")]
    key = {int(r["item"]): r for r in csv.DictReader(open(os.path.join(OUT, "key.csv"), encoding="utf-8"))}
    raters = [read_rater(p) for p in paths]
    items = sorted(key)
    # per rater, per item, per system scores
    S = []  # S[r][item][sys] = (ad, fl)
    P = []  # P[r][item] = 'baseline'|'aug_qwen'|'tie'
    for R in raters:
        s, p = {}, {}
        for i in items:
            k, x = key[i], R[i]
            s[i] = {k["A"]: (x["A_ad"], x["A_fl"]), k["B"]: (x["B_ad"], x["B_fl"])}
            p[i] = k[x["pref"]] if x["pref"] in ("A", "B") else "tie"
        S.append(s); P.append(p)
    L = []
    say = lambda t="": (print(t), L.append(t))
    say(f"items={len(items)} raters={len(raters)}")
    res = {}
    for crit, idx in (("Adequacy", 0), ("Fluency", 1)):
        say(f"\n== {crit}")
        m = {sy: [statistics.mean(S[r][i][sy][idx] for r in range(len(raters))) for i in items] for sy in NAMES}
        for sy in NAMES:
            per_r = [statistics.mean(S[r][i][sy][idx] for i in items) for r in range(len(raters))]
            res[(crit, sy)] = (statistics.mean(m[sy]), statistics.stdev(m[sy]))
            say(f"  {NAMES[sy]:15s} mean={res[(crit, sy)][0]:.2f} sd={res[(crit, sy)][1]:.2f}  per-rater={['%.2f' % v for v in per_r]}")
        d = [a - b for a, b in zip(m["aug_qwen"], m["baseline"])]
        try:
            w = wilcoxon(m["aug_qwen"], m["baseline"]); pv = w.pvalue
        except ValueError:
            pv = float("nan")
        res[(crit, "p")] = pv
        say(f"  diff (Qwen-Base) = {statistics.mean(d):+.2f}; Wilcoxon p = {pv:.4f}; "
            f"Qwen better/equal/worse items = {sum(x > 0 for x in d)}/{sum(x == 0 for x in d)}/{sum(x < 0 for x in d)}")
        if len(raters) == 2:
            a = [S[0][i][sy][idx] for i in items for sy in NAMES]; b = [S[1][i][sy][idx] for i in items for sy in NAMES]
            res[(crit, "kappa")] = qwk(a, b)
            say(f"  agreement: QWK={res[(crit, 'kappa')]:.3f} exact={100*sum(x==y for x,y in zip(a,b))/len(a):.0f}% "
                f"within1={100*sum(abs(x-y)<=1 for x,y in zip(a,b))/len(a):.0f}%")
    say("\n== Preference (which conveys the reference meaning better)")
    tot = Counter()
    for r, p in enumerate(P):
        c = Counter(p.values()); tot += c
        say(f"  rater{r+1}: Qwen={c['aug_qwen']} Base={c['baseline']} tie={c['tie']}")
    n_dec = tot["aug_qwen"] + tot["baseline"]
    bt = binomtest(tot["aug_qwen"], n_dec) if n_dec else None
    res["pref"] = tot
    say(f"  total: Qwen={tot['aug_qwen']} Base={tot['baseline']} tie={tot['tie']}  sign-test p={bt.pvalue if bt else float('nan'):.4f}")
    if len(raters) == 2:
        agree = sum(P[0][i] == P[1][i] for i in items)
        say(f"  raters agree on preference: {agree}/{len(items)}")
    say("\n== Segment-level Kendall tau: automatic metric vs human (both systems pooled)")
    for crit, idx in (("Adequacy", 0), ("Fluency", 1)):
        h = [statistics.mean(S[r][i][sy][idx] for r in range(len(raters))) for i in items for sy in NAMES]
        for met in ("BLEU", "chrF++", "BERT_Score", "BLEURT", "COMET"):
            x = [float(key[i][f"{sy}_{met}"]) for i in items for sy in NAMES]
            t = kendalltau(x, h)
            res[(crit, met)] = t.statistic
            say(f"  {crit:9s} vs {met:10s} tau={t.statistic:+.3f} (p={t.pvalue:.3f})")
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(L))
    # LaTeX table
    pr = res["pref"]; n = len(items) * len(raters)
    tex = [r"\begin{tabular}{lccc}", r"\toprule",
           r"System & Adequacy$\uparrow$ & Fluency$\uparrow$ & Preferred (\%) \\", r"\midrule",
           f"Baseline & {res[('Adequacy','baseline')][0]:.2f} & {res[('Fluency','baseline')][0]:.2f} & {100*pr['baseline']/n:.1f} \\\\",
           f"Aug--Qwen3-8B & {res[('Adequacy','aug_qwen')][0]:.2f} & {res[('Fluency','aug_qwen')][0]:.2f} & {100*pr['aug_qwen']/n:.1f} \\\\",
           r"\midrule",
           f"Wilcoxon $p$ / tie (\\%) & {res[('Adequacy','p')]:.3f} & {res[('Fluency','p')]:.3f} & {100*pr['tie']/n:.1f} \\\\"]
    if len(raters) == 2:
        tex.append(f"Inter-rater QWK & {res[('Adequacy','kappa')]:.2f} & {res[('Fluency','kappa')]:.2f} & -- \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "table.tex"), "w", encoding="utf-8").write("\n".join(tex))
    print("\nwrote human_eval/summary.txt and human_eval/table.tex")


if __name__ == "__main__":
    main()
