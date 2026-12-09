# Context interpreter: reads the listener's mood and situation and suggests a few
# musical starting directions (genre + intensity), then turns them into WEAK starting
# assumptions for the appropriateness model using a fixed rule.
#
# Two interpreters with the same interpret() method:
#   KeywordInterpreter  free, offline placeholder (simple keyword rules), for testing
#   GeminiInterpreter   asks a Gemini text model, with the answer forced into a fixed format
#
# The suggestions are NOT treated as a prediction of what this person likes. They only
# decide where to start, and their influence fades as real yes/no answers come in.

import os
from dataclasses import dataclass, asdict
from typing import List, Literal

from space import GENRES, INTENSITIES, CANDIDATES

GEMINI_TEXT_MODEL = "gemini-3.5-flash-lite"  # cheap and fast; override with GEMINI_TEXT_MODEL in .env
MAX_DIRECTIONS = 3


@dataclass
class Direction:
    genre: str
    intensity: str
    reason: str = ""


@dataclass
class Interpretation:
    directions: List[Direction]  # best first
    source: str                  # which interpreter made it
    used_fallback: bool = False  # True if nothing usable came back

    def to_dict(self):
        return asdict(self)


DEFAULT_DIRECTION = Direction("pop", "medium", "default starting point, no usable suggestion")


# Keep only valid, non-duplicate directions. Never trust model output blindly.
def clean(directions):
    seen, out = set(), []
    for d in directions:
        key = (d.genre, d.intensity)
        if d.genre in GENRES and d.intensity in INTENSITIES and key not in seen:
            seen.add(key)
            out.append(d)
    return out[:MAX_DIRECTIONS]


class KeywordInterpreter:
    """Placeholder with hand-written rules. Same input/output as the Gemini version,
    so the rest of the code can be built and tested before any API is involved."""

    name = "keywords"

    INTENSITY_WORDS = {
        "high": ["gym", "workout", "run", "party", "hype", "pumped", "energetic", "excited", "angry", "dance"],
        "low": ["study", "studying", "sleep", "relax", "calm", "tired", "sad", "reading", "focus", "chill", "stressed"],
    }
    GENRE_WORDS = {
        "classical": ["study", "studying", "reading", "focus", "sleep"],
        "electronic": ["gym", "workout", "run", "dance", "party", "coding"],
        "hip-hop": ["gym", "hype", "pumped", "confident"],
        "rock": ["angry", "frustrated", "driving"],
        "pop": ["happy", "cleaning", "cooking", "excited"],
    }

    def interpret(self, mood, situation):
        text = f"{mood} {situation}".lower()
        intensity = "medium"
        for level, words in self.INTENSITY_WORDS.items():
            if any(w in text for w in words):
                intensity = level
                break
        genres = [g for g, words in self.GENRE_WORDS.items() if any(w in text for w in words)]
        directions = clean([Direction(g, intensity, "keyword match") for g in genres])
        if not directions:
            return Interpretation([DEFAULT_DIRECTION], self.name, used_fallback=True)
        return Interpretation(directions, self.name)


class GeminiInterpreter:

    name = "gemini"

    INSTRUCTIONS = (
        "You help choose the starting style for a short instrumental music clip. "
        "A listener describes their mood and their situation. Suggest 1 to 3 plausible "
        "starting directions, best first. Each direction is one genre and one intensity "
        "from the allowed lists. Intensity means perceived energy, not just tempo or volume. "
        "Different directions should reflect genuinely different reasonable readings of the "
        "situation (for example reflective versus comforting), not small variations. "
        "Do not guess the listener's age, gender, culture or other personal traits. "
        "Give a short reason (under 15 words) for each."
    )

    def __init__(self, model=None):
        from dotenv import load_dotenv
        from google import genai
        from pydantic import BaseModel

        load_dotenv()
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = genai.Client()
        self.model = model or os.environ.get("GEMINI_TEXT_MODEL", GEMINI_TEXT_MODEL)

        # The schema forces Gemini to answer with allowed genres/intensities only
        class _Direction(BaseModel):
            genre: Literal[tuple(GENRES)]
            intensity: Literal[tuple(INTENSITIES)]
            reason: str

        class _Result(BaseModel):
            directions: List[_Direction]

        self._schema = _Result

    def interpret(self, mood, situation):
        prompt = (f"{self.INSTRUCTIONS}\n\nAllowed genres: {', '.join(GENRES)}\n"
                  f"Allowed intensities: {', '.join(INTENSITIES)}\n\n"
                  f"Mood: {mood}\nSituation: {situation}")
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": self._schema},
            )
            parsed = response.parsed
            if parsed is None:
                parsed = self._schema.model_validate_json(response.text)
            directions = clean([Direction(d.genre, d.intensity, d.reason) for d in parsed.directions])
        except Exception as e:  # any API or parsing problem: fall back instead of crashing the session
            print(f"  (context interpreter failed, using default start: {e})")
            directions = []
        if not directions:
            return Interpretation([DEFAULT_DIRECTION], f"{self.name}:{self.model}", used_fallback=True)
        return Interpretation(directions, f"{self.name}:{self.model}")


# ---------------------------------------------------------------- the fixed rule

# How strongly the appropriateness model starts out believing in each candidate.
# Exact match with a suggestion (by rank), partial match (same genre OR same intensity), no match.
EXACT_BY_RANK = [0.80, 0.72, 0.65]
PARTIAL = 0.55
NO_MATCH = 0.40


def prior_scores(directions):
    scores = {}
    for g, i in CANDIDATES:
        p = NO_MATCH
        for rank, d in enumerate(directions):
            if (d.genre, d.intensity) == (g, i):
                p = max(p, EXACT_BY_RANK[min(rank, len(EXACT_BY_RANK) - 1)])
            elif d.genre == g or d.intensity == i:
                p = max(p, PARTIAL)
        scores[(g, i)] = p
    return scores

# Wraps an existing PreferenceModel. Prediction is a blend of the fixed prior and
# the learned model, and the prior's weight shrinks as answers come in: model_weight = n / (n + strength) (n = answers so far)
# With strength 4: 0 answers = all prior, 4 answers = half and half, 20 answers = mostly learned. Strength 0 turns the prior off completely.
class PriorBlendedModel:

    def __init__(self, model, prior, strength=4.0):
        self.model = model
        self.prior = prior
        self.strength = strength
        self.n = 0

    def fit(self, history):
        self.n = len(history)
        self.model.fit(history)

    def predict(self, genre, intensity):
        learned = self.model.predict(genre, intensity)
        if self.strength <= 0:
            return learned
        w = self.n / (self.n + self.strength)
        return w * learned + (1 - w) * self.prior[(genre, intensity)]


# Plug the context into an existing Controller without changing controller.py.
# Only appropriateness gets the prior: the situation says something about what FITS,
# not about this person's taste, so enjoyment still starts neutral.
def attach_context(controller, interpretation, strength=4.0):
    if interpretation.used_fallback: # no usable suggestions
        return controller
    controller.appropriateness = PriorBlendedModel(
        controller.appropriateness, prior_scores(interpretation.directions), strength)
    return controller
