# The Search space for the music recommendation problem is defined by two categorical variables: genre and intensity
import numpy as np

GENRES = ["pop", "rock", "electronic", "hip-hop", "classical"]
INTENSITIES = ["low", "medium", "high"]

# All (genre, intensity) combinations: 15 candidates
CANDIDATES = [(g, i) for g in GENRES for i in INTENSITIES]

# Encode the categorical variables into a one-hot vector representation
def encode(genre, intensity):
    vec = np.zeros(len(GENRES) + len(INTENSITIES))
    vec[GENRES.index(genre)] = 1
    vec[len(GENRES) + INTENSITIES.index(intensity)] = 1
    return vec