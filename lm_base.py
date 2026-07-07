import os

# NOTE: the heavy semantic-metric dependencies (bleurt, comet, bert_score, torch)
# are imported lazily inside each function so that the statistical metrics remain
# usable without installing them (see requirements.txt / README).


def _detect_gpus():
    import torch
    return 1 if torch.cuda.device_count() > 0 else 0


def cal_bleurt(references, hypotheses, checkpoint="bleurt/BLEURT-20"):
    """
    references: List[str]
    hypotheses: List[str]
    checkpoint: str, BLEURT model checkpoint
    Returns BLEURT scores
    """
    from bleurt import score
    scorer = score.BleurtScorer(checkpoint)
    scores = scorer.score(references=references, candidates=hypotheses)
    return scores

def cal_comet(srcs, hyps, model_name="Unbabel/wmt22-comet-da"):
    """
    srcs: List[str]
    hyps: List[str]
    model_name: str, COMET model name
    Returns COMET list of sentence-level scores
    """
    from comet import download_model, load_from_checkpoint
    gpus = _detect_gpus()
    model_path = download_model(model_name)
    model = load_from_checkpoint(model_path)

    data = [
        {"src": s, "mt": h, "ref": r}
        for s, h, r in zip(srcs, hyps, srcs)
    ]

    scores = model.predict(data, batch_size=16, gpus=gpus)
    return scores.scores

def cal_bert_score(references, hypotheses, model_type="microsoft/deberta-xlarge-mnli", max_length=512):
    """
    references: List[str]
    hypotheses: List[str]
    model_type: str, BERT model type
    Returns BERTScore F1
    """
    from bert_score import BERTScorer
    gpus = _detect_gpus()
    scorer = BERTScorer(model_type=model_type, num_layers=9 if "roberta" in model_type else 8, device="cuda" if gpus > 0 else "cpu")
    count = 0
    enconter = 1000
    all_f1 = []
    while count < len(references) and count < len(hypotheses):
        # scorer = BERTScorer(model_type=model_type, num_layers=9 if "roberta" in model_type else 8, device="cuda" if gpus > 0 else "cpu")
        refs, hyps = references[count:count+enconter], hypotheses[count:count+enconter]
        refs = [r[:max_length] for r in refs]
        hyps = [h[:max_length] for h in hyps]

        P, R, F1 = scorer.score(hyps, refs)
        all_f1.extend(F1.tolist())
        count += enconter
        # print(f"Processed {count} sentences")
        # del scorer
        # return all_f1
    
    return all_f1
    # refs = [r[:max_length] for r in references]
    # hyps = [h[:max_length] for h in hypotheses]
    # P, R, F1 = scorer.score(hyps, refs)
    # return F1.tolist()

if __name__ == "__main__":
    # Minimal smoke test for the semantic metrics.
    # BLEURT/COMET are commented out because they require downloading model
    # checkpoints first (see README); BERTScore downloads its model on first use.
    references = [
        "The doctor examined the patient.",
        "She went to the hospital.",
    ]
    hypotheses = [
        "The patient was examined by the doctor.",
        "She went to the clinic.",
    ]

    # bleurt_scores = cal_bleurt(references, hypotheses)
    # print("BLEURT:", sum(bleurt_scores) / len(bleurt_scores))

    # comet_scores = cal_comet(references, hypotheses)
    # print("COMET :", sum(comet_scores) / len(comet_scores))

    bert_scores = cal_bert_score(references, hypotheses)
    print("BERTScore F1:", sum(bert_scores) / len(bert_scores))