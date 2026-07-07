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

## License

MIT — see [LICENSE](LICENSE).
