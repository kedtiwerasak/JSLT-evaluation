"""Build blind human-evaluation workbooks (reviewer R3-W3).

Samples N test sentences (seeded, stratified by reference length), pairs the Baseline and
Aug-Qwen3-8B (seed 42, final epoch -- the systems compared in the main table) outputs, randomises
which one is shown as A/B per item, and writes:
  human_eval/rater1.xlsx, human_eval/rater2.xlsx   (identical items/order, for agreement)
  human_eval/key.csv                                (SECRET: item -> which system is A/B + metrics)

Usage: python scripts/human_eval/make_human_eval.py --n 100 --seed 2026
"""
import argparse, csv, os, random
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule

ROOT = os.environ.get("JSLT_RUNS_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # root holding results/06, results/07 (training repo)
LABELS = os.path.join(os.environ.get("JSLT_LABELS_DIR", "labels/japanese"), "test", "labels.tsv")
SYS = {"baseline": "results/06/baseline/seed42_latest", "aug_qwen": "results/06/Qwen8B/seed42_latest"}


def detok(s):
    """Remove Sudachi spaces, but keep a space between two ASCII word characters."""
    t = s.split(); out = ""
    for w in t:
        if out and out[-1].isascii() and out[-1].isalnum() and w[0].isascii() and w[0].isalnum():
            out += " "
        out += w
    return out


def load():
    raw = {}
    for line in open(LABELS, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4: raw[p[0]] = p[2].strip()
    hyp = {k: {r["sent_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, d, "all_scores.csv"), encoding="utf-8"))}
           for k, d in SYS.items()}
    return raw, hyp


INSTR_JA = [
    ("目的", "手話翻訳システムの出力（日本語文）を評価していただきます。動画は見る必要はありません。"
             "各行の「正解文」と、2つのシステム出力（A・B）を比べて採点してください。"),
    ("① 意味の正確さ (Adequacy)", "出力が正解文の意味をどれだけ伝えているか。日本語の自然さは考えないでください。\n"
             "5 = 意味がすべて伝わる / 4 = ほとんど伝わる / 3 = 半分くらい伝わる / 2 = 少しだけ伝わる / 1 = まったく伝わらない（無関係な文を含む）"),
    ("② 日本語の自然さ (Fluency)", "正解文を見ずに、出力だけで日本語として自然か。意味が正解と違っていても、文として自然なら高い点をつけてください。\n"
             "5 = 完全に自然 / 4 = ほぼ自然 / 3 = 少し不自然 / 2 = かなり不自然 / 1 = 日本語として成り立たない"),
    ("③ どちらが良いか (Preference)", "正解文の意味をよりよく伝えているのはどちらか：A / B / 同じ"),
    ("注意", "・AとBの順番は行ごとにランダムです。どちらがどのシステムかは分かりません。\n"
             "・空の出力は Adequacy=1, Fluency=1 としてください。\n"
             "・各行の黄色いセルをプルダウンから選んでください（全100行 × 5セル）。\n"
             "・他の評価者と相談しないでください。所要時間の目安：40〜60分。"),
]
INSTR_EN = [
    ("Goal", "Rate Japanese outputs of a sign-language translation system. No video is needed. "
             "For each row compare the Reference with two outputs A and B."),
    ("1 Adequacy", "How much of the REFERENCE meaning does the output convey? Ignore fluency. "
                   "5 all / 4 most / 3 about half / 2 a little / 1 none (incl. unrelated sentence)."),
    ("2 Fluency", "Ignoring the reference, is the output natural Japanese? A natural sentence gets a high score "
                  "even if its meaning is wrong. 5 perfect / 4 good / 3 slightly unnatural / 2 very unnatural / 1 not Japanese."),
    ("3 Preference", "Which output conveys the reference meaning better: A / B / Same."),
    ("Notes", "A/B order is random per row. Empty output = Adequacy 1, Fluency 1. Fill the yellow cells "
              "via the drop-downs. Do not discuss with the other rater. ~40-60 min."),
]
EXAMPLES = [  # anchor examples shown on the instruction sheet (invented, not from the test set)
    ("今日は雨なので、家で映画を見ます。", "今日は雨だから家で映画を見る。", "5", "5"),
    ("今日は雨なので、家で映画を見ます。", "今日は家で見ます。", "3", "4"),
    ("今日は雨なので、家で映画を見ます。", "私は手話を使って会話しています。", "1", "5"),
    ("今日は雨なので、家で映画を見ます。", "雨の雨の映画で、", "2", "1"),
]


def build(path, items, rater):
    wb = Workbook()
    ins = wb.active; ins.title = "説明 Instructions"
    ins.column_dimensions["A"].width = 28; ins.column_dimensions["B"].width = 110
    ins["A1"] = f"手話翻訳 人手評価 / SLT human evaluation  —  評価者 Rater {rater}"; ins["A1"].font = Font(bold=True, size=14)
    r = 3
    for block in (INSTR_JA, INSTR_EN):
        for k, v in block:
            ins.cell(r, 1, k).font = Font(bold=True)
            c = ins.cell(r, 2, v); c.alignment = Alignment(wrap_text=True, vertical="top")
            ins.row_dimensions[r].height = 18 * (1 + v.count("\n") + len(v) // 95)
            r += 1
        r += 1
    ins.cell(r, 1, "採点例 Examples").font = Font(bold=True); r += 1
    for i, h in enumerate(["正解文 Reference", "出力 Output", "Adequacy", "Fluency"]):
        ins.cell(r, 1 + i if i < 2 else 1 + i, h).font = Font(bold=True)
    ins.column_dimensions["C"].width = 10; ins.column_dimensions["D"].width = 10
    r += 1
    for ref, out, a, f in EXAMPLES:
        ins.cell(r, 1, ref); ins.cell(r, 2, out); ins.cell(r, 3, int(a)); ins.cell(r, 4, int(f)); r += 1

    ws = wb.create_sheet("評価 Rating")
    hdr = ["No.", "正解文 Reference", "出力 A", "出力 B",
           "A 意味 Adequacy", "A 自然さ Fluency", "B 意味 Adequacy", "B 自然さ Fluency",
           "良い方 Better (A/B/同じ)", "コメント (任意)"]
    widths = [6, 42, 42, 42, 11, 11, 11, 11, 13, 24]
    thin = Side(style="thin", color="BBBBBB")
    for i, (h, w) in enumerate(zip(hdr, widths), 1):
        c = ws.cell(1, i, h); c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="44546A"); c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[1].height = 34
    ws.freeze_panes = "C2"
    score = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True, showErrorMessage=True,
                           errorTitle="1-5", error="1〜5を選んでください / choose 1-5")
    pref = DataValidation(type="list", formula1='"A,B,同じ"', allow_blank=True, showErrorMessage=True,
                          errorTitle="A/B/同じ", error="A, B, 同じ から選んでください")
    ws.add_data_validation(score); ws.add_data_validation(pref)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    n = len(items)
    for k, it in enumerate(items):
        row = k + 2
        vals = [it["item"], it["ref"], it["A"] or "（空の出力 / empty）", it["B"] or "（空の出力 / empty）"]
        for i, v in enumerate(vals, 1):
            c = ws.cell(row, i, v); c.alignment = Alignment(wrap_text=True, vertical="center")
            c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
        for col in range(5, 10):
            c = ws.cell(row, col); c.fill = yellow; c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
        ws.cell(row, 10).alignment = Alignment(wrap_text=True)
        score.add(f"E{row}:H{row}"); pref.add(f"I{row}")
        ws.row_dimensions[row].height = max(30, 15 * (1 + max(len(x) for x in vals[1:]) // 20))
    # completed rows turn green
    ws.conditional_formatting.add(f"E2:I{n + 1}", FormulaRule(formula=[f'COUNTA($E2:$I2)=5'],
                                  fill=PatternFill("solid", fgColor="D9EAD3")))
    ws.cell(n + 3, 2, "完了した行 / rows completed:").font = Font(bold=True)
    ws.cell(n + 3, 3).value =f'=SUMPRODUCT((E2:E{n+1}<>"")*(F2:F{n+1}<>"")*(G2:G{n+1}<>"")*(H2:H{n+1}<>"")*(I2:I{n+1}<>""))'
    ws.cell(n + 3, 4, f"/ {n}")
    wb.active = 1
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="human_eval")
    a = ap.parse_args()
    raw, hyp = load()
    rng = random.Random(a.seed)
    pool = [s for s in hyp["baseline"]
            if s in raw and raw[s] and hyp["baseline"][s]["hyp"] != hyp["aug_qwen"][s]["hyp"]]
    # stratify by reference length (characters) into quartiles, equal draws per stratum
    pool.sort(key=lambda s: len(raw[s]))
    q = len(pool) // 4
    strata = [pool[i * q:(i + 1) * q] if i < 3 else pool[3 * q:] for i in range(4)]
    chosen = [s for st in strata for s in rng.sample(st, a.n // 4)]
    rng.shuffle(chosen)
    items, key = [], []
    for i, s in enumerate(chosen, 1):
        flip = rng.random() < 0.5
        sa, sb = ("aug_qwen", "baseline") if flip else ("baseline", "aug_qwen")
        items.append({"item": i, "ref": raw[s], "A": detok(hyp[sa][s]["hyp"]), "B": detok(hyp[sb][s]["hyp"])})
        row = {"item": i, "sent_id": s, "A": sa, "B": sb, "ref_len_chars": len(raw[s])}
        for sysname in ("baseline", "aug_qwen"):
            for m in ("BLEU", "chrF++", "BERT_Score", "BLEURT", "COMET"):
                row[f"{sysname}_{m}"] = hyp[sysname][s][m]
        key.append(row)
    out = os.path.join(ROOT, a.out); os.makedirs(out, exist_ok=True)
    for r in (1, 2):
        build(os.path.join(out, f"rater{r}.xlsx"), items, r)
    with open(os.path.join(out, "key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    print(f"pool={len(pool)} sampled={len(items)}  A=aug_qwen in {sum(k['A']=='aug_qwen' for k in key)} items -> {out}")


if __name__ == "__main__":
    main()
