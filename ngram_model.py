"""
ngram_model.py
--------------
Core N-gram language model engine for LexiSense.

This module handles everything related to building and querying
n-gram models from a text corpus. It covers Steps 3, 4, and 5
from the lab manual: building n-grams, counting frequencies,
and computing bigram probabilities.

No external NLP libraries required. Uses only Python standard library.
"""

import re
import math
from collections import Counter
from itertools import tee


# ---------------------------------------------------------------------------
# Pure Python ngrams (no NLTK dependency)
# ---------------------------------------------------------------------------

def ngrams(sequence, n):
    """
    Generate all n-length sub-sequences from a list of tokens.
    This is equivalent to nltk.util.ngrams but needs no external library.
    """
    iterables = tee(iter(sequence), n)
    for i, it in enumerate(iterables):
        for _ in range(i):
            next(it, None)
    return zip(*iterables)


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def tokenize(text):
    """
    Clean and tokenize raw text into a list of sentences, where each
    sentence is a list of tokens wrapped with start and end markers.

    Steps taken:
    - Convert to lowercase
    - Remove non-alphabetic characters except apostrophes
    - Split on sentence-ending punctuation
    - Wrap each sentence with <s> and </s> markers
    """
    text = text.lower()
    sentences_raw = re.split(r'[.!?]+', text)
    result = []
    for sentence in sentences_raw:
        cleaned = re.sub(r"[^a-z' ]", " ", sentence)
        tokens = cleaned.split()
        if len(tokens) > 1:
            result.append(["<s>"] + tokens + ["</s>"])
    return result


# ---------------------------------------------------------------------------
# N-gram model class
# ---------------------------------------------------------------------------

class NgramModel:
    """
    A statistical N-gram language model that supports unigrams,
    bigrams, and trigrams. Covers all counting and probability
    steps from the lab manual.
    """

    def __init__(self):
        self.tokens         = []
        self.unigram_counts = Counter()
        self.bigram_counts  = Counter()
        self.trigram_counts = Counter()
        self.vocabulary     = set()
        self.vocab_size     = 0
        self.total_tokens   = 0
        self.is_trained     = False

    def train(self, text):
        """
        Train the model on a raw text string. Builds all n-gram
        frequency tables used in later probability computations.
        """
        self.tokens = tokenize(text)
        all_words   = [word for sentence in self.tokens for word in sentence]

        # Step 3 from lab: build n-gram lists
        unigram_list = list(ngrams(all_words, 1))
        bigram_list  = list(ngrams(all_words, 2))
        trigram_list = list(ngrams(all_words, 3))

        # Step 4 from lab: count frequencies
        self.unigram_counts = Counter(unigram_list)
        self.bigram_counts  = Counter(bigram_list)
        self.trigram_counts = Counter(trigram_list)

        # Build vocabulary excluding sentence markers
        self.vocabulary = set(
            word for word in all_words
            if word not in ("<s>", "</s>")
        )
        self.vocab_size   = len(self.vocabulary)
        self.total_tokens = sum(self.unigram_counts.values())
        self.is_trained   = True

    # -----------------------------------------------------------------------
    # Step 5: Raw bigram probability
    # -----------------------------------------------------------------------

    def bigram_prob(self, w1, w2):
        """
        P(w2 | w1) = count(w1, w2) / count(w1)
        Returns 0.0 if unseen.
        """
        numerator   = self.bigram_counts[(w1, w2)]
        denominator = self.unigram_counts[(w1,)]
        if denominator == 0:
            return 0.0
        return numerator / denominator

    # -----------------------------------------------------------------------
    # Step 6: Sentence probability
    # -----------------------------------------------------------------------

    def sentence_probability(self, sentence):
        """
        Joint probability of a sentence using bigram chain rule.
        """
        words = ["<s>"] + sentence.lower().split() + ["</s>"]
        prob  = 1.0
        for i in range(len(words) - 1):
            p = self.bigram_prob(words[i], words[i + 1])
            prob *= p
            if prob == 0:
                return 0.0
        return prob

    # -----------------------------------------------------------------------
    # Step 7: Log probability
    # -----------------------------------------------------------------------

    def log_sentence_probability(self, sentence, prob_func=None):
        """
        Log probability to avoid floating-point underflow.
        """
        if prob_func is None:
            prob_func = self.bigram_prob
        words    = ["<s>"] + sentence.lower().split() + ["</s>"]
        log_prob = 0.0
        for i in range(len(words) - 1):
            p = prob_func(words[i], words[i + 1])
            if p > 0:
                log_prob += math.log(p)
            else:
                return float("-inf")
        return log_prob

    # -----------------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------------

    def predict_next_words(self, context_word, top_n=5, prob_func=None):
        """
        Return top-N most likely next words given the last word typed.
        """
        if prob_func is None:
            prob_func = self.bigram_prob
        context    = context_word.lower()
        candidates = {}
        for (w1, w2) in self.bigram_counts:
            if w1 == context and w2 not in ("<s>", "</s>"):
                p = prob_func(w1, w2)
                if p > 0:
                    candidates[w2] = p
        return sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # -----------------------------------------------------------------------
    # Corpus statistics
    # -----------------------------------------------------------------------

    def get_top_words(self, n=20):
        filtered = {
            word: count
            for (word,), count in self.unigram_counts.items()
            if word not in ("<s>", "</s>")
        }
        return Counter(filtered).most_common(n)

    def get_stats(self):
        return {
            "vocabulary_size" : self.vocab_size,
            "total_tokens"    : self.total_tokens,
            "total_sentences" : len(self.tokens),
            "unique_bigrams"  : len(self.bigram_counts),
            "unique_trigrams" : len(self.trigram_counts),
        }