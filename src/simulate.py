import numpy as np

from feedback import Feedback
from space import GENRES, INTENSITIES, CANDIDATES

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Simulated listener with hidden random preferences, for testing
class SimulatedListener:

    def __init__(self, seed = None):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.enjoy_genre = dict(zip(GENRES, rng.normal(0, 2.0, len(GENRES))))
        self.enjoy_intensity = dict(zip(INTENSITIES, rng.normal(0, 0.5, len(INTENSITIES))))
        self.fit_genre = dict(zip(GENRES, rng.normal(0, 0.5, len(GENRES))))
        self.fit_intensity = dict(zip(INTENSITIES, rng.normal(0, 2.0, len(INTENSITIES))))

    # Probability of being enjoyed
    def p_enjoy(self, genre, intensity):
        return _sigmoid(self.enjoy_genre[genre] + self.enjoy_intensity[intensity])

    # Probability of being appropriate  
    def p_appropriate(self, genre, intensity):
        return _sigmoid(self.fit_genre[genre] + self.fit_intensity[intensity])

    # Probability of being both enjoyed and appropriate
    def p_both(self, genre, intensity):
        return self.p_enjoy(genre, intensity) * self.p_appropriate(genre, intensity)

    # The best any controller could do for this listener
    def best_p_both(self):
        return max(self.p_both(g, i) for g, i in CANDIDATES)

    # Answer the two yes/no questions, randomly
    def answer(self, genre, intensity):
        enjoyed = bool(self.rng.random() < self.p_enjoy(genre, intensity))
        appropriate = bool(self.rng.random() < self.p_appropriate(genre, intensity))
        return Feedback(genre, intensity, enjoyed, appropriate)