import numpy as np
from sklearn.linear_model import LogisticRegression

from space import encode

# Logistic regression model that predicts the probability of a listener answering 'yes' to a question about music recommendations
# It takes in a label ('enjoyed' or 'appropriate') and a regularization parameter C
class PreferenceModel:

    def __init__(self, label, C = 0.5):
        self.label = label
        self.model = LogisticRegression(C = C)
        self.fitted = False
        self.fallback = 0.5  # used until the model can be fitted

    # Refit from scratch on all feedback so far
    def fit(self, history):
        if not history:
            return
        X = np.array([encode(f.genre, f.intensity) for f in history])
        y = np.array([getattr(f, self.label) for f in history], dtype=int)

        # Logistic regression needs both yes and no answers to fit, if only one class use smoothed average 
        if len(set(y)) < 2:
            self.fitted = False
            self.fallback = (y.sum() + 1) / (len(y) + 2)
            return

        self.model.fit(X, y)
        self.fitted = True

    # Predict the probability of a 'yes' for a given (genre, intensity) combination
    def predict(self, genre, intensity):
        if not self.fitted:
            return self.fallback
        x = encode(genre, intensity).reshape(1, -1)
        return self.model.predict_proba(x)[0, 1]

enjoyment_model = PreferenceModel("enjoyed")
appropriateness_model = PreferenceModel("appropriate")