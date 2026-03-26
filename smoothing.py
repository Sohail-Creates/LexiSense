"""
smoothing.py
------------
Smoothing techniques for the LexiSense N-gram language model.

Covers Steps 9, 10, and 11 from the lab manual:
    - Step 9:  Laplace (Add-1) smoothing
    - Step 10: Add-k smoothing
    - Step 11: Backoff model

Each smoothing method is implemented as a class that wraps an
NgramModel instance. They all expose the same interface:
    .bigram_prob(w1, w2) -> float

This means the UI and evaluator can treat all models identically,
just swapping out the probability function when needed.
"""

from ngram_model import NgramModel


# ---------------------------------------------------------------------------
# Step 9: Laplace (Add-1) Smoothing
# ---------------------------------------------------------------------------

class LaplaceSmoother:
    """
    Laplace smoothing adds 1 to every bigram count to ensure no
    probability is ever exactly zero, even for unseen word pairs.

    Formula:
        P_laplace(w2 | w1) = (count(w1, w2) + 1) / (count(w1) + V)

    Where V is the total vocabulary size.
    """

    def __init__(self, model: NgramModel):
        self.model = model

    def bigram_prob(self, w1, w2):
        """
        Laplace smoothed bigram probability.
        Every unseen bigram gets a small but non-zero probability.
        """
        numerator   = self.model.bigram_counts[(w1, w2)] + 1
        denominator = self.model.unigram_counts[(w1,)] + self.model.vocab_size
        if denominator == 0:
            return 0.0
        return numerator / denominator

    def sentence_prob(self, sentence):
        """
        Full sentence probability using Laplace smoothed bigram probabilities.
        Mirrors the sentence_prob_laplace function from the lab manual.
        """
        words = ["<s>"] + sentence.lower().split() + ["</s>"]
        prob = 1.0
        for i in range(len(words) - 1):
            prob *= self.bigram_prob(words[i], words[i + 1])
        return prob

    def predict_next_words(self, context_word, top_n=5):
        """
        Predict next words using Laplace smoothed probabilities.
        Unlike raw bigram prediction, this method can return non-zero
        probabilities for words never seen after context_word.
        """
        return self.model.predict_next_words(
            context_word, top_n=top_n, prob_func=self.bigram_prob
        )


# ---------------------------------------------------------------------------
# Step 10: Add-k Smoothing
# ---------------------------------------------------------------------------

class AddKSmoother:
    """
    Add-k smoothing is a generalisation of Laplace smoothing where
    instead of adding exactly 1 to each count, we add a fractional
    value k. This gives finer control over how much probability mass
    is redistributed to unseen events.

    Formula:
        P_addk(w2 | w1) = (count(w1, w2) + k) / (count(w1) + k * V)

    When k=1, this is identical to Laplace smoothing.
    When k is very small (e.g. 0.01), unseen bigrams get very little mass.
    """

    def __init__(self, model: NgramModel, k: float = 0.5):
        self.model = model
        self.k = k

    def set_k(self, k: float):
        """Update the k value at runtime. Used by the UI slider."""
        self.k = max(0.001, k)

    def bigram_prob(self, w1, w2):
        """
        Add-k smoothed bigram probability.
        """
        numerator   = self.model.bigram_counts[(w1, w2)] + self.k
        denominator = self.model.unigram_counts[(w1,)] + self.k * self.model.vocab_size
        if denominator == 0:
            return 0.0
        return numerator / denominator

    def sentence_prob(self, sentence):
        """
        Full sentence probability using Add-k smoothed bigram probabilities.
        """
        words = ["<s>"] + sentence.lower().split() + ["</s>"]
        prob = 1.0
        for i in range(len(words) - 1):
            prob *= self.bigram_prob(words[i], words[i + 1])
        return prob

    def predict_next_words(self, context_word, top_n=5):
        return self.model.predict_next_words(
            context_word, top_n=top_n, prob_func=self.bigram_prob
        )


# ---------------------------------------------------------------------------
# Step 11: Backoff Model
# ---------------------------------------------------------------------------

class BackoffModel:
    """
    The backoff model attempts to use the highest-order n-gram that
    has sufficient data. If the bigram (w1, w2) has been seen, use
    the bigram probability. If not, fall back to the unigram probability
    of w2 based on its frequency in the entire corpus.

    This is the simplest form of the Katz Backoff principle.

    Formula:
        P_backoff(w2 | w1) =
            bigram_prob(w1, w2)           if count(w1, w2) > 0
            unigram_count(w2) / N         otherwise

    Where N is the total number of tokens.
    """

    def __init__(self, model: NgramModel):
        self.model = model

    def bigram_prob(self, w1, w2):
        """
        Backoff bigram probability. Uses bigram estimate when available,
        falls back to unigram estimate for unseen pairs.
        """
        if self.model.bigram_counts[(w1, w2)] > 0:
            return self.model.bigram_prob(w1, w2)
        else:
            unigram_count = self.model.unigram_counts[(w2,)]
            if self.model.total_tokens == 0:
                return 0.0
            return unigram_count / self.model.total_tokens

    def sentence_prob(self, sentence):
        """
        Full sentence probability using backoff probabilities.
        Mirrors the sentence_prob_backoff function from the lab manual.
        """
        words = ["<s>"] + sentence.lower().split() + ["</s>"]
        prob = 1.0
        for i in range(len(words) - 1):
            prob *= self.bigram_prob(words[i], words[i + 1])
        return prob

    def predict_next_words(self, context_word, top_n=5):
        return self.model.predict_next_words(
            context_word, top_n=top_n, prob_func=self.bigram_prob
        )