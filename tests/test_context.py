import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import context
from context import (Direction, Interpretation, KeywordInterpreter, PriorBlendedModel,
                     attach_context, clean, prior_scores)
from controller import Controller
from feedback import Feedback
from space import CANDIDATES

def test_clean_drops_invalid_and_duplicates():
    out = clean([Direction("jazz", "low"), Direction("rock", "loud"),
                 Direction("rock", "high"), Direction("rock", "high"),
                 Direction("pop", "low"), Direction("classical", "low"), Direction("hip-hop", "low")])
    assert [(d.genre, d.intensity) for d in out] == [("rock", "high"), ("pop", "low"), ("classical", "low")]

def test_keyword_interpreter():
    gym = KeywordInterpreter().interpret("pumped", "going to the gym")
    assert gym.directions[0].intensity == "high"
    study = KeywordInterpreter().interpret("stressed", "studying for an exam")
    assert ("classical", "low") in [(d.genre, d.intensity) for d in study.directions]
    blank = KeywordInterpreter().interpret("", "")
    assert blank.used_fallback and len(blank.directions) == 1

def test_prior_scores_rank_order():
    p = prior_scores([Direction("classical", "low"), Direction("electronic", "high")])
    assert p[("classical", "low")] > p[("electronic", "high")] > p[("classical", "high")] > p[("rock", "medium")]
    assert set(p) == set(CANDIDATES)

class ConstantModel:
    def __init__(self, value):
        self.value = value

    def fit(self, history):
        pass

    def predict(self, genre, intensity):
        return self.value

def test_prior_fades_as_answers_come_in():
    prior = {c: 0.8 for c in CANDIDATES}
    m = PriorBlendedModel(ConstantModel(0.2), prior, strength=4)
    assert m.predict("rock", "low") == 0.8                      # no answers: all prior
    m.fit([None] * 4)
    assert abs(m.predict("rock", "low") - 0.5) < 1e-9          # 4 answers: half and half
    m.fit([None] * 20)
    assert m.predict("rock", "low") < 0.35                     # 20 answers: mostly learned
    off = PriorBlendedModel(ConstantModel(0.2), prior, strength=0)
    assert off.predict("rock", "low") == 0.2                   # strength 0: no prior at all

def test_controller_starts_from_context_then_learns():
    c = Controller(epsilon=0, seed=0)
    attach_context(c, Interpretation([Direction("classical", "low")], "test"), strength=4)
    assert c.best_guess() == ("classical", "low")               # context decides the start
    for _ in range(12):                                         # listener keeps rejecting it
        c.update(Feedback("classical", "low", False, False))
        c.update(Feedback("rock", "high", True, True))
    assert c.best_guess() != ("classical", "low")               # real answers win in the end

def make_gemini(parsed=None, text="", error=None):
    os.environ["GEMINI_API_KEY"] = "test"
    g = context.GeminiInterpreter()

    def generate_content(model, contents, config):
        assert "studying" in contents and config["response_mime_type"] == "application/json"
        if error:
            raise error
        return types.SimpleNamespace(parsed=parsed, text=text)

    g.client = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))
    return g

def test_gemini_parsed_response():
    g = make_gemini()
    parsed = g._schema(directions=[{"genre": "classical", "intensity": "low", "reason": "calm focus"},
                                   {"genre": "electronic", "intensity": "medium", "reason": "steady"}])
    g = make_gemini(parsed=parsed)
    out = g.interpret("stressed", "studying")
    assert not out.used_fallback
    assert [(d.genre, d.intensity) for d in out.directions] == [("classical", "low"), ("electronic", "medium")]

def test_gemini_text_fallback_and_errors():
    text = '{"directions": [{"genre": "rock", "intensity": "high", "reason": "x"}]}'
    assert make_gemini(text=text).interpret("m", "studying").directions[0].genre == "rock"
    assert make_gemini(error=RuntimeError("quota")).interpret("m", "studying").used_fallback
    assert make_gemini(text="not json").interpret("m", "studying").used_fallback

def test_fallback_interpretation_adds_no_prior():
    c = Controller(epsilon = 0, seed = 0)
    attach_context(c, Interpretation([Direction("pop", "medium")], "test", used_fallback=True))
    assert not isinstance(c.appropriateness, PriorBlendedModel)