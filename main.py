import argparse
import os

# Preload torch BEFORE numpy/pandas/MKL are imported, and allow duplicate OpenMP
# runtimes, to avoid torch's c10.dll "DLL initialization routine failed" crash on
# Windows (WinError 1114) that occurs when an MKL/OpenMP runtime is loaded first.
# Harmless (silently skipped) if torch is not installed — statistical metrics
# then still run.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import torch  # noqa: F401
except Exception:
    pass

from datetime import datetime

import pandas as pd

from statistic_base import cal_bleu, cal_chrf, cal_meteor, cal_rouge, rouge2list
from lm_base import cal_bleurt, cal_comet, cal_bert_score


def read_lines(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read().split('\n')


def run_statistic_metrics(refs, hyps):
    print("Running statistic-based metrics (BLEU, chrF, chrF++, ROUGE, METEOR)...")
    df = pd.DataFrame()
    df['BLEU'] = cal_bleu(refs, hyps)
    df['chrf'] = cal_chrf(refs, hyps)
    df['chrf++'] = cal_chrf(refs, hyps, word_n_gram=2)

    rouge_scores = cal_rouge(refs, hyps)
    rouge_types = list(rouge_scores[0].keys())
    df = pd.concat([
        df,
        pd.DataFrame(rouge2list(rouge_scores, rouge_types[0]),
                     columns=[f'{rouge_types[0]}_P', f'{rouge_types[0]}_R', f'{rouge_types[0]}_F1']),
        pd.DataFrame(rouge2list(rouge_scores, rouge_types[-1]),
                     columns=[f'{rouge_types[-1]}_P', f'{rouge_types[-1]}_R', f'{rouge_types[-1]}_F1']),
    ], axis=1)

    df['meteor'] = cal_meteor(refs, hyps)
    return df


def run_bleurt(refs, hyps):
    print("Running BLEURT...")
    start = datetime.now()
    df = pd.DataFrame()
    df['BLEURT'] = cal_bleurt(refs, hyps)
    print(f"BLEURT done in {datetime.now() - start}")
    return df


def run_comet(refs, hyps):
    print("Running COMET...")
    start = datetime.now()
    df = pd.DataFrame()
    df['COMET'] = cal_comet(refs, hyps)
    print(f"COMET done in {datetime.now() - start}")
    return df


def run_bert_score(refs, hyps):
    print("Running BERTScore...")
    start = datetime.now()
    df = pd.DataFrame()
    df['BERT_Score'] = cal_bert_score(refs, hyps)
    print(f"BERTScore done in {datetime.now() - start}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Run all evaluation metrics on refs and hyps files.")
    parser.add_argument('--refs', required=True, help='Path to the references file (one sentence per line)')
    parser.add_argument('--hyps', required=True, help='Path to the hypotheses file (one sentence per line)')
    parser.add_argument('--output', required=True, help='Output directory for result CSV files')
    parser.add_argument('--skip-bleurt', action='store_true', help='Skip BLEURT evaluation')
    parser.add_argument('--skip-comet', action='store_true', help='Skip COMET evaluation')
    parser.add_argument('--skip-bert', action='store_true', help='Skip BERTScore evaluation')
    args = parser.parse_args()

    # os.makedirs(args.output, exist_ok=True)

    refs = read_lines(args.refs)
    hyps = read_lines(args.hyps)
    print(f"Loaded {len(hyps)} hypotheses / {len(refs)} references")

    # Statistic-based metrics
    df_st = run_statistic_metrics(refs, hyps)
    st_path = args.output + 'statistic_scores.csv'
    df_st.to_csv(st_path, index=False)
    print(f"Saved statistic scores -> {st_path}")
    print(df_st.describe())

    # ML-based metrics
    ml_dfs = []

    if not args.skip_bleurt:
        df_bleurt = run_bleurt(refs, hyps)
        bleurt_path = args.output + 'ml_bleurt_scores.csv'
        df_bleurt.to_csv(bleurt_path, index=False)
        print(f"Saved BLEURT scores -> {bleurt_path}")
        print(df_bleurt.describe())
        ml_dfs.append(df_bleurt)

    if not args.skip_comet:
        df_comet = run_comet(refs, hyps)
        comet_path = args.output + 'ml_comet_scores.csv'
        df_comet.to_csv(comet_path, index=False)
        print(f"Saved COMET scores -> {comet_path}")
        print(df_comet.describe())
        ml_dfs.append(df_comet)

    if not args.skip_bert:
        df_bert = run_bert_score(refs, hyps)
        bert_path = args.output + 'ml_bert_scores.csv'
        df_bert.to_csv(bert_path, index=False)
        print(f"Saved BERTScore scores -> {bert_path}")
        print(df_bert.describe())
        ml_dfs.append(df_bert)

    if ml_dfs:
        df_ml = pd.concat(ml_dfs, axis=1)
        ml_path = args.output + 'ml_scores.csv'
        df_ml.to_csv(ml_path, index=False)
        print(f"Saved combined ML scores -> {ml_path}")
        print(df_ml.describe())


if __name__ == '__main__':
    main()

    # Example usage:
    # python main.py --refs data/remove-spacial-char/jp-Qwen8B-10-data-refs.txt --hyps data/remove-spacial-char/jp-Qwen8B-10-data-hyps.txt --output output/remove-spacial-char/jp-Qwen8B-10-scores