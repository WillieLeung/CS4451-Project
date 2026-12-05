import random

from feedback import Feedback
from models import PreferenceModel
from space import CANDIDATES

# Remembers the feedback, refits both models, and picks the next clip
class Controller:

    def __init__(self, epsilon = 0.3, seed = None):
        self.enjoyment = PreferenceModel("enjoyed")
        self.appropriateness = PreferenceModel("appropriate")
        self.history = []
        self.epsilon = epsilon # chance of trying a random option
        self.rng = random.Random(seed)

    # Store one answer and refit both models
    def update(self, feedback: Feedback):
        self.history.append(feedback)
        self.enjoyment.fit(self.history)
        self.appropriateness.fit(self.history)

    # Return a score for one (genre, intensity) combination: P(enjoy) x P(appropriate)
    def score(self, genre, intensity):
        return (self.enjoyment.predict(genre, intensity)
                * self.appropriateness.predict(genre, intensity))

    # Return the highest scoring candidate
    def best_guess(self):
        scores = {c: self.score(*c) for c in CANDIDATES}
        top = max(scores.values())
        ties = [c for c, s in scores.items() if s >= top - 1e-9]
        return self.rng.choice(ties)    # break ties randomly

    # Return the next (genre, intensity) combination to try: sometimes explore, otherwise best guess
    def next_choice(self):
        if self.rng.random() < self.epsilon:
            return self.rng.choice(CANDIDATES)
        return self.best_guess()