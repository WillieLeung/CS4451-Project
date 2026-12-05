# Feedback-Driven Personalized Music Generation Controller 

A compact, context-informed preference model that learns a listener's taste from binary feedback and uses it to guide AI music generation.

## Idea

A listener describes their mood and situation. The system generates a short music clip, and the listener answers two yes/no questions:

1. Did you enjoy it?
2. Was it appropriate for your situation?

Two separate logistic regression models learn from these answers, one for **enjoyment** and one for **situational appropriateness**. Both use musical characteristics (genre and intensity) as features. After every answer, both models are updated and the next clip's characteristics are chosen from their predictions.

## Research question

Can a relatively simple preference-learning approach improve generated music after a limited number of user interactions?

We compare the system's output at three points:

- **0 interactions** (no personalization)
- **8 interactions**
- **20 interactions**

At each point we measure whether the listener finds the clip both enjoyable and appropriate.

## Setup

Requires Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run all scripts from the repo root, for example:

```
python src/run_simulation.py
```

### API keys

Keys are only needed once the real Lyria and language model calls are added. Copy `.env.example` to `.env` and fill in your own keys. Never commit `.env`.