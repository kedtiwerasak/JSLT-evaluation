# JSLT-evaluation — 7-metric evaluation suite for Sign Language Translation

The evaluation suite used to score Japanese (and Polish) Sign Language
Translation outputs in our LLM sentence-augmentation study. It provides a
**dual protocol** of four statistical (surface-form) metrics and three semantic
(meaning-level) metrics — seven metrics in total — computed per sentence and
summarised to CSV.

This is the standalone `evaluation_metrics` package that the training/eval
pipeline imports (its `evaluate.py --eval_metrics_dir` points here).

## The seven metrics

| # | Metric | Family | Backed by |
|---|---|---|---|
| 1 | **BLEU-4**    | statistical | `sacrebleu` |
| 2 | **chrF++**    | statistical | `sacrebleu` (char n-grams + word unigrams/bigrams) |
| 3 | **ROUGE-L**   | statistical | `rouge-score` (also reports ROUGE-2) |
| 4 | **METEOR**    | statistical | `nltk` |
| 5 | **BERTScore** | semantic    | `bert-score` (`microsoft/deberta-xlarge-mnli`) |
| 6 | **BLEURT**    | semantic    | `bleurt` (BLEURT-20 checkpoint) |
| 7 | **COMET**     | semantic    | `unbabel-comet` (`Unbabel/wmt22-comet-da`) |

Statistical metrics are computed at sentence level and averaged. The suite also
exposes TER and a manual edit-distance TER (`statistic_base.py`) as extras.

> Word Error Rate (WER), the eighth number reported during training, is computed
> inside the translation model's training loop, not here.

## Repository layout

```
statistic_base.py   BLEU / chrF / chrF++ / ROUGE-2 / ROUGE-L / METEOR (+ TER)
lm_base.py          BERTScore / BLEURT / COMET
main.py             CLI: score a refs/hyps file pair -> CSV(s)
examples/           tiny refs.txt / hyps.txt sample (space-tokenised Japanese)
data/               the paper's reference/hypothesis pairs (see below)
human_eval/         human-evaluation ratings, unblinding key, and scores (paper Sec. 7.7)
scripts/human_eval/ error-analysis and human-evaluation scripts (paper Secs. 7.6-7.7)
requirements.txt    dependencies
```

## Setup

The statistical metrics are lightweight:

```bash
pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4     # required by METEOR
```

The semantic metrics are heavier (PyTorch + large checkpoints; a GPU is
recommended). Install them as needed:

```bash
pip install torch                     # match your CUDA build
pip install bert-score                # BERTScore
pip install unbabel-comet             # COMET (downloads wmt22-comet-da on first use)

# BLEURT is not on PyPI:
pip install git+https://github.com/google-research/bleurt.git
# then download the BLEURT-20 checkpoint into ./bleurt/BLEURT-20 :
#   wget https://storage.googleapis.com/bleurt-oss-21/BLEURT-20.zip
#   unzip BLEURT-20.zip -d bleurt/
```

`cal_bleurt(..., checkpoint="bleurt/BLEURT-20")` expects the checkpoint at that
relative path — pass a different `checkpoint=` if you place it elsewhere.

## Usage

### Command line

`refs` and `hyps` are plain-text files, **one sentence per line**, with the
i-th hypothesis aligned to the i-th reference. For the statistical metrics the
text should be pre-tokenised with spaces (the JSL pipeline uses Sudachi Mode C);
the semantic metrics consume the raw joined text.

```bash
mkdir -p results
python main.py \
    --refs examples/refs.txt \
    --hyps examples/hyps.txt \
    --output results/example_
```

`--output` is a **path prefix**: the metric filename is appended to it, e.g.
`results/example_statistic_scores.csv`, `results/example_ml_scores.csv`.
Create the output directory first (it is not auto-created).

Skip the heavy metrics when you only need surface-form scores:

```bash
python main.py --refs examples/refs.txt --hyps examples/hyps.txt \
    --output results/example_ --skip-bleurt --skip-comet --skip-bert
```

Outputs:

| File | Contents |
|---|---|
| `*statistic_scores.csv` | per-sentence BLEU, chrF, chrF++, ROUGE-2, ROUGE-L (P/R/F1), METEOR |
| `*ml_bleurt_scores.csv` | per-sentence BLEURT |
| `*ml_comet_scores.csv`  | per-sentence COMET |
| `*ml_bert_scores.csv`   | per-sentence BERTScore F1 |
| `*ml_scores.csv`        | the semantic metrics combined |

### Python API

```python
from statistic_base import cal_bleu, cal_chrf, cal_rouge, cal_meteor
from lm_base import cal_bert_score, cal_bleurt, cal_comet

refs = ["今日 は 良い 天気 です"]
hyps = ["今日 は とても 良い 天気 です"]

bleu    = cal_bleu(refs, hyps)                 # list of sentence BLEU-4
chrfpp  = cal_chrf(refs, hyps, word_n_gram=2)  # chrF++ (word_n_gram=0 -> chrF)
rouge   = cal_rouge(refs, hyps)                # ROUGE-2 + ROUGE-L (P/R/F1)
meteor  = cal_meteor(hyps, refs)               # note: (hypotheses, references)
bert    = cal_bert_score(refs, hyps)           # BERTScore F1
```

## Paper evaluation data (`data/`)

`data/` contains the exact reference/hypothesis pairs behind the paper's
leakage-free, video-independent results, so every reported number can be
recomputed with this suite. Each leaf directory is one evaluated system and
holds an aligned pair:

```
data/<language>/<system>__<checkpoint>__seed<S>/
    refs.txt    ground-truth target sentences (Sudachi Mode C, space-tokenised)
    hyps.txt    the model's decoded translations (beam size 4), line-aligned to refs.txt
```

`<language>` is `japanese` (2,551 test sentences) or `polish` (1,331).
The directory name encodes the configuration:

- **system** — regime + augmenter:
  - `baseline` — no augmentation
  - `aug_{llama8b,qwen8b,gemma9b,combined}` — **Augmentation** regime (train on original + LLM paraphrases). `combined` = all three LLMs pooled (ALLMs).
  - `ft_{llama8b,qwen8b,gemma9b,combined}` — **Fine-tuning** regime (pre-train augmented, then fine-tune on original only)
  - `depth_l{1,3,6}` — encoder/decoder **depth ablation** on the JSL baseline (Japanese only, seed 42 only)
- **checkpoint** — `latest` (final-epoch; the paper's primary results) or `best` (WER-optimal epoch). The Best-vs-Latest checkpoint ablation compares the two. At the final epoch the original-validation (V1) and augmented-validation (V2) strategies coincide, so a single `latest` pair represents both.
- **seed** — `42`, `123`, or `2024`. The paper reports the mean ± std over the three seeds.

> Keep each `hyps.txt` with the `refs.txt` in the same folder: the sentence
> ordering differs between systems, so refs and hyps are only aligned within a
> directory — do not mix a refs file from one system with hyps from another.

### System → paper mapping

| Language | `system` folders | Paper table | Regime |
|---|---|---|---|
| japanese | `baseline`, `aug_*`, `ft_*` | Table "final-epoch, all configs" / statistical & semantic main tables | Baseline / Augmentation / Fine-tuning |
| japanese | `aug_qwen8b`, `ft_qwen8b` (`best` + `latest`) | Checkpoint-selection ablation (Best vs Latest) | Augmentation / Fine-tuning |
| japanese | `depth_l1`, `depth_l3`, `depth_l6` | Depth ablation | Baseline, varying depth |
| polish | `baseline`, `aug_{qwen8b,gemma9b}`, `ft_{qwen8b,gemma9b}` | Generality: Polish Sign Language | Baseline / Augmentation / Fine-tuning |

### Scoring a released system

```bash
mkdir -p results
python main.py \
    --refs data/japanese/aug_qwen8b__latest__seed42/refs.txt \
    --hyps data/japanese/aug_qwen8b__latest__seed42/hyps.txt \
    --output results/ja_aug_qwen8b_latest_seed42_
```

To reproduce a paper cell, score the `__seed42`, `__seed123`, and `__seed2024`
directories for a system and average the per-sentence CSVs across the three runs.

## Human evaluation and error analysis

`human_eval/` holds the completed ratings of the paper's human evaluation
(two native Japanese raters, 100 test sentences, Baseline vs Aug–Qwen3-8B),
the unblinding key, and the scoring summary. `scripts/human_eval/` holds the
scripts that build and score the evaluation and compute the automatic error
analysis. See [human_eval/README.md](human_eval/README.md) for details.

## License

MIT — see [LICENSE](LICENSE).
