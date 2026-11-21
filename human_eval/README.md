# Human evaluation (paper Section 7.7, Table 9)

A blind pairwise human evaluation of the JSL **Baseline** and **Aug–Qwen3-8B**
systems (seed 42, final-epoch checkpoint), used to check what the
semantic-metric gains of sentence augmentation correspond to.

## Design

- **Items:** 100 JSL test sentences, sampled with seed 2026 and stratified into
  four equal groups by reference length, drawn from the 2,509 test sentences on
  which the two systems produce different outputs.
- **Raters:** two native speakers of Japanese who were not involved in the work.
  They compared the outputs with the reference text only and did not view the
  videos. Both raters saw the same items in the same order.
- **Blinding:** for each item the two outputs are shown as **A** and **B** in a
  random order, with system identities hidden.
- **Scores per output:**
  - **Adequacy (1–5):** how much of the reference meaning the output conveys,
    regardless of fluency.
  - **Fluency (1–5):** how natural the output is as Japanese, judged without the
    reference.
- **Preference per item:** which output conveys the reference meaning better
  (A / B / same).

The full instructions, including four anchor examples, are on the
`説明 Instructions` sheet of each workbook (Japanese and English).

## Files

| File | Contents |
|---|---|
| `ratings/rater1.xlsx`, `ratings/rater2.xlsx` | The completed rating workbooks. Sheet `評価 Rating` has one row per item: reference, outputs A and B, the four scores, and the preference. Personal metadata has been removed. |
| `key.csv` | Unblinding key: for each `item`, the test `sent_id`, which system was shown as `A` and `B` (`baseline` / `aug_qwen`), the reference length, and each system's sentence-level BLEU, chrF++, BERTScore, BLEURT, and COMET. |
| `summary.txt` | Full scoring output: per-system means, Wilcoxon signed-rank tests, preference counts with a sign test, inter-rater agreement (quadratic-weighted Cohen's κ), and segment-level Kendall τ between each automatic metric and the human scores. |

## Reproducing the results

```bash
pip install openpyxl scipy
python scripts/human_eval/score_human_eval.py human_eval/ratings/rater1.xlsx human_eval/ratings/rater2.xlsx
```

This rewrites `human_eval/summary.txt`, which should match the released copy,
and also writes `human_eval/table.tex`.

## Error analysis (paper Section 7.6, Table 7)

The error-analysis scripts are in `scripts/human_eval/`:

| Script | Purpose |
|---|---|
| `error_analysis.py` | Reference-token recall by training-frequency group (Eq. 15), content- and function-word recall, and content-word precision (Eq. 16), averaged over seeds 42, 123, and 2024. |
| `build_pos_map.py` | Tags every token with Sudachi and writes `pos_map.json` (`content` or `function`), which `error_analysis.py` uses. Requires `sudachipy` and `sudachidict_core`. |
| `pos_map.json` | The released token → content/function map used in the paper. |
| `make_human_eval.py` | Samples the 100 items and builds the blind rating workbooks and `key.csv`. Running it overwrites them. |
| `score_human_eval.py` | Scores the completed workbooks (see above). |

`error_analysis.py`, `build_pos_map.py`, and `make_human_eval.py` read the
filtered JSL label files and the per-system decoding outputs produced by the
training code, so they need two environment variables:

- `JSLT_LABELS_DIR`: directory containing `train/labels.tsv`, `dev/labels.tsv`,
  and `test/labels.tsv` of the filtered JSL split.
- `JSLT_RUNS_ROOT`: directory containing the training code's `results/06/...`
  (Augmentation regime) and `results/07/...` (Fine-tuning regime) folders, each
  with `seed<S>_latest/all_scores.csv`.
