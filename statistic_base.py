import sacrebleu
from rouge_score import rouge_scorer, tokenizers
from nltk.translate.meteor_score import meteor_score
import numpy as np

def cal_bleu(references, hypotheses, max_ngram=4, smooth_method='exp'):
    """
    Calculate BLEU score using sacrebleu.

    Args:
        references (list of str): List of reference sentences.
        hypotheses (list of str): List of hypothesis sentences.
        max_ngram (int): Maximum n-gram order to use.
        smooth_method (str): Smoothing method to use.

    Returns:
        float: BLEU scores.
    """
    bleu = sacrebleu.BLEU(max_ngram_order=max_ngram, smooth_method=smooth_method, effective_order=True)
    scores = [bleu.sentence_score(hyp, [ref]).score for ref, hyp in zip(references, hypotheses)]
    return scores

def cal_chrf(references, hypotheses, char_ngram=6, word_n_gram=0, beta=2.0):
    """
    Calculate CHR-F score using sacrebleu.

    Args:
        references (list of str): List of reference sentences.
        hypotheses (list of str): List of hypothesis sentences.
        char_ngram (int): Character n-gram order.
        word_n_gram (int): Word n-gram order. (0 = chrF, >0 = chrF++)
        beta (float): Beta parameter for F-score.

    Returns:
        float: CHR-F score.
    """
    # chrf = sacrebleu.corpus_chrf(hypotheses, [references], char_order=char_ngram, word_order=word_n_gram, beta=beta)
    scores = [sacrebleu.sentence_chrf(hyp, [ref], char_order=char_ngram, word_order=word_n_gram, beta=beta).score for ref, hyp in zip(references, hypotheses)]
    return scores

def cal_ter(references, hypotheses, asian_support=False):
    ter = sacrebleu.TER(asian_support=asian_support)
    scores = []
    for ref, hyp in zip(references, hypotheses):
        score = ter.sentence_score(hyp, [ref]).score
        if score > 100:
            print(f"Score: {score}\nRef: {ref}\nHyp: {hyp}\n{'='*25}")
        scores.append(score)
    print(f"Ter Corpus Score: {ter.corpus_score(hypotheses, [references])}")
    return scores

def cal_manter(references, hypotheses):
    scores = []
    for ref, hyp in zip(references, hypotheses):
        hyp = hyp.split()
        ref = ref.split()

        m, n = len(hyp), len(ref)
        dp = np.zeros((m+1, n+1))

        for i in range(m+1):
            dp[i][0] = i
        for j in range(n+1):
            dp[0][j] = j

        for i in range(1, m+1):
            for j in range(1, n+1):
                if hyp[i-1] == ref[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = min(
                        dp[i-1][j] + 1,     # deletion
                        dp[i][j-1] + 1,     # insertion
                        dp[i-1][j-1] + 1    # substitution
                    )

        # Backtrack
        i, j = m, n
        ins = dele = sub = 0

        while i > 0 or j > 0:
            if i > 0 and j > 0 and hyp[i-1] == ref[j-1]:
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
                sub += 1
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
                dele += 1
                i -= 1
            else:
                ins += 1
                j -= 1

        scores.append({
            "ter_score": ((ins+dele+sub)/len(ref))*100 if len(ref) > 0 else 100.0 if len(ref) == 0 else 0.0 ,
            "insert": ins ,
            "delete": dele ,
            "substitute": sub
        })
        # if (ins+dele+sub)>len(ref): print(ins,dele,sub,len(ref))
    
    return scores

def ter2list(ter_scores):
    TER = I = D = S = []
    for score in ter_scores:
        TER.append(score['ter_score'])
        I.append(score['insert'])
        D.append(score['delete'])
        S.append(score['substitute'])
    return zip(TER, I, D, S)

def summary_ter(ter_scores):
    scores = {}
    for ter in ter_scores:
        for k, v in ter.items():
            scores[k] = scores.get(k, 0)
            scores[k] += v

    for k in scores.keys():
        scores[k] /= len(ter_scores)
    return scores

class WhitespaceTokenizer(tokenizers.Tokenizer):
    def tokenize(self, text):
        return text.split(" ")

def cal_rouge(references, hypotheses, rouge_n=2, use_lcs=True):
    """
    Calculate ROUGE score using rouge_score.

    Args:
        references (list of str): List of reference sentences.
        hypotheses (list of str): List of hypothesis sentences.
        rouge_n (int): N-gram order for ROUGE-N.
        use_lcs (bool): Whether to use ROUGE-L (longest common subsequence).

    Returns:
        dict: Dictionary with ROUGE scores.
    """
    ws_tokenizer = WhitespaceTokenizer()

    scorer = rouge_scorer.RougeScorer(
        [f'rouge{rouge_n}'] + (['rougeL'] if use_lcs else []),
        # use_stemmer=True, 
        tokenizer=ws_tokenizer
    )
    scores = []
    for ref, hyp in zip(references, hypotheses):
        s = scorer.score(ref, hyp)
        scores.append({
            key: {
                "P": s[key].precision * 100,
                "R": s[key].recall * 100,
                "F1": s[key].fmeasure * 100
            }
            for key in s
        })

    return scores

def rouge2list(rouge_scores, rouge_type):
    P, R, F1 = [], [], []
    for score in rouge_scores:
        P.append(score[rouge_type]['P'])
        R.append(score[rouge_type]['R'])
        F1.append(score[rouge_type]['F1'])
    return zip(P, R, F1)

def summary_rouge(rouge_scores):
    scores = {}
    for rouge in rouge_scores:
        for k, v in rouge.items():
            scores[k] = scores.get(k, {'P':0, 'R':0, 'F1':0})
            scores[k]['P'] += v['P']
            scores[k]['R'] += v['R']
            scores[k]['F1'] += v['F1']
        
    for k, v in scores.items():
        scores[k]['P'] /= len(rouge_scores)
        scores[k]['R'] /= len(rouge_scores)
        scores[k]['F1'] /= len(rouge_scores)
    
    return scores

def cal_meteor(hypotheses, references, alpha=0.9, beta=3.0, gamma=0.5):
    """
    hypotheses: List[str]
    references: List[str]
    alpha: precision vs recall weight
    beta: fragmentation penalty weight
    gamma: fragmentation penalty exponent
    Returns average METEOR score
    """

    scores = [meteor_score([ref.split()], hyp.split(), alpha=alpha, beta=beta, gamma=gamma) *100
        for hyp, ref in zip(hypotheses, references)
    ]

    return scores

if __name__ == "__main__":
    # Example usage
    references = ["The cat is on the mat.", "There is a cat on the mat."]
    hypotheses = ["The cat is on mat.", "A cat is on the mat."]

    bleu_scores = cal_bleu(references, hypotheses)
    print(f"BLEU Score: {sum(bleu_scores)/len(bleu_scores)}")

    chrf_scores = cal_chrf(references, hypotheses)
    print(f"CHR-F Score: {sum(chrf_scores)/len(chrf_scores)}")

    chrfpp_scores = cal_chrf(references, hypotheses, word_n_gram=2)
    print(f"CHR-F++ Score: {sum(chrfpp_scores)/len(chrfpp_scores)}")

    ter_scores = cal_ter(references, hypotheses)
    print(f"TER Score: {sum(ter_scores)/len(ter_scores)}")
    manter_scores = cal_manter(references, hypotheses)
    print(f"MANTER Score: {summary_ter(manter_scores)}")

    rouge_scores = cal_rouge(references, hypotheses, rouge_n=2)
    print(f"ROUGE Scores: {summary_rouge(rouge_scores)}")

    meteor_scores = cal_meteor(hypotheses, references)
    print(f"METEOR Score: {sum(meteor_scores)/len(meteor_scores)}")