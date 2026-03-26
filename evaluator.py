"""
evaluator.py
------------
Perplexity calculation engine for LexiSense.

Covers Steps 8 and 12 from the lab manual:
    - Step 8:  Perplexity as model evaluation metric
    - Step 12: Testing Laplace and Backoff probabilities with perplexity

Perplexity tells us how surprised the model is by a sentence.
    - Low perplexity  = the sentence follows patterns the model has seen
    - High perplexity = the sentence is unusual or contains unseen word pairs

The formula is:
    PP(W) = exp( - (1/N) * sum of log P(wi | wi-1) )

Where N is the number of words in the sentence.
"""

import math


# ---------------------------------------------------------------------------
# Perplexity calculator
# ---------------------------------------------------------------------------

def compute_perplexity(sentence, prob_func):
    """
    Compute the perplexity of a sentence given a probability function.

    Parameters
    ----------
    sentence   : str
        The raw sentence text to evaluate (without markers).
    prob_func  : callable
        A function f(w1, w2) -> float that returns the probability of
        seeing w2 given w1. Can be raw bigram, Laplace, Add-k, or Backoff.

    Returns
    -------
    float
        The perplexity score. Returns float('inf') if any bigram has
        zero probability under the given model.
    """
    words = ["<s>"] + sentence.lower().split() + ["</s>"]
    n = len(words)
    log_prob_sum = 0.0

    for i in range(n - 1):
        p = prob_func(words[i], words[i + 1])
        if p > 0:
            log_prob_sum += math.log(p)
        else:
            return float("inf")

    avg_log_prob = log_prob_sum / n
    return math.exp(-avg_log_prob)


def perplexity_label(score):
    """
    Convert a numeric perplexity score into a human-readable label
    and a color category for the UI meter.

    Returns a tuple of (label, color_category) where color_category
    is one of: 'good', 'moderate', 'bad'.
    """
    if score == float("inf"):
        return "Unknown sequence", "bad"
    elif score < 50:
        return "Very natural", "good"
    elif score < 150:
        return "Fairly natural", "good"
    elif score < 400:
        return "Somewhat unusual", "moderate"
    elif score < 1000:
        return "Unusual phrasing", "bad"
    else:
        return "Very unusual", "bad"


def compare_all_models(sentence, raw_model, laplace_smoother, addk_smoother, backoff_model):
    """
    Run perplexity comparison across all four model variants for a
    given sentence. Returns a dictionary ready for display in the UI.

    This directly implements Step 12 from the lab manual: testing
    and comparing smoothing methods on the same sentence.
    """
    results = {}

    pp_raw = compute_perplexity(sentence, raw_model.bigram_prob)
    pp_lap = compute_perplexity(sentence, laplace_smoother.bigram_prob)
    pp_kth = compute_perplexity(sentence, addk_smoother.bigram_prob)
    pp_bkf = compute_perplexity(sentence, backoff_model.bigram_prob)

    for name, pp in [
        ("No Smoothing", pp_raw),
        ("Laplace (Add-1)", pp_lap),
        ("Add-k", pp_kth),
        ("Backoff", pp_bkf),
    ]:
        label, category = perplexity_label(pp)
        results[name] = {
            "perplexity" : round(pp, 2) if pp != float("inf") else "inf",
            "label"      : label,
            "category"   : category,
        }

    return results


def sentence_log_prob(sentence, prob_func):
    """
    Compute the log probability of a sentence using a given probability
    function. Useful for the sentence scorer panel in the UI.
    """
    words = ["<s>"] + sentence.lower().split() + ["</s>"]
    log_p = 0.0
    for i in range(len(words) - 1):
        p = prob_func(words[i], words[i + 1])
        if p > 0:
            log_p += math.log(p)
        else:
            return float("-inf")
    return round(log_p, 4)