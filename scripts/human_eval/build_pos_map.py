"""Build token -> coarse POS map with Sudachi (run in the `texttok` conda env).

Collects every token from the test references and from all hypotheses under results/06, 07,
tags each token in isolation (Mode C, first morpheme) and writes {token: "content"|"function"}.
  conda run -n texttok python scripts/human_eval/build_pos_map.py
"""
import csv, glob, json, os
from sudachipy import dictionary, tokenizer

ROOT = os.environ.get("JSLT_RUNS_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # root holding results/06, results/07 (training repo)
LABELS = os.environ.get("JSLT_LABELS_DIR", "labels/japanese")  # dir with {train,dev,test}/labels.tsv of the filtered JSL split
CONTENT = {"名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接頭辞"}  # 代名詞 excluded below

toks = set()
with open(f"{LABELS}/test/labels.tsv", encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4:
            toks.update(p[3].split())
for path in glob.glob(os.path.join(ROOT, "results", "0[67]", "*", "seed*_latest", "all_scores.csv")):
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            toks.update(r["hyp"].split())

tok = dictionary.Dictionary().create()
mode = tokenizer.Tokenizer.SplitMode.C
pos = {}
for t in toks:
    ms = tok.tokenize(t, mode)
    p = ms[0].part_of_speech()[0] if len(ms) else "補助記号"
    # light verbs / auxiliary-like verbs carry little content
    if p == "動詞" and ms[0].dictionary_form() in {"する", "いる", "ある", "なる", "くる", "いく", "おる"}:
        p = "light"
    pos[t] = "content" if p in CONTENT else "function"
out = os.path.join(ROOT, "scripts", "human_eval", "pos_map.json")
json.dump(pos, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(len(pos), "tokens;", sum(v == "content" for v in pos.values()), "content ->", out)
