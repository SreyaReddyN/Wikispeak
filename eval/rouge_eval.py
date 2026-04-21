# eval/rouge_eval.py
import logging
from rouge_score import rouge_scorer

logger = logging.getLogger(__name__)

def score_summary(summary: str, source_text: str) -> dict:
    """
    Score a summary against the source article text.
    Returns ROUGE-1, ROUGE-2, and ROUGE-L f1 scores.

    ROUGE-1: unigram overlap (individual words)
    ROUGE-2: bigram overlap (pairs of words)
    ROUGE-L: longest common subsequence (sentence structure)
    """
    if not summary or not source_text:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )
    scores = scorer.score(source_text, summary)

    result = {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }
    logger.info(f"ROUGE scores: {result}")
    return result