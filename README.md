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

## How it works

1. **Context interpreter** (optional): a language model (Gemini) reads the listener's mood and situation and suggests 1 to 3 starting directions (genre + intensity). These become a *weak starting assumption* for the appropriateness model that fades as real answers come in.
2. **Generator**: turns a (genre, intensity) choice into a 30-second instrumental clip with Google's Lyria 3 Clip model. Only musical instructions are sent to Lyria, never the listener's description.
3. **Feedback loop**: the listener answers the two questions, both models are refit, and the controller picks the next clip (usually the best predicted option, sometimes a random one to explore).
4. **Final comparison**: after the rounds, a fresh clip is generated from the system's pick at each checkpoint (0, 8, 20) and played in random order without saying which is which. The listener rates each one the same way.

## Project structure

```
src/
  space.py           search space: 5 genres x 3 intensities = 15 candidates, one-hot encoding
  feedback.py        one answer (genre, intensity, enjoyed, appropriate)
  models.py          PreferenceModel: regularized logistic regression
  controller.py      keeps the history, refits both models, picks the next clip
  simulate.py        simulated listener with hidden random preferences (testing only)
  run_simulation.py  runs 50 simulated listeners and reports the 0/8/20 checkpoints
  generator.py       LyriaGenerator (real clips) and FakeGenerator (free synthetic beeps)
  context.py         KeywordInterpreter, GeminiInterpreter, and the starting-assumption rule
  session.py         real interactive listening session in the terminal
  analyze.py         analyzes and compares the results of 0, 8, 20 checkpoints over all valid sessions
tests/
  test_context.py    tests for the context interpreter (no API calls)
sessions/            saved session logs and clips (not committed)
```

## Setup

Requires Python 3.10 or newer (we use 3.12).

**macOS**

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows**

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell refuses to activate the venv ("running scripts is disabled"), run this once and try again:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Activate the venv every time you open a new terminal. Run all scripts from the repo root.

### API key

Only needed for real Lyria clips and the Gemini interpreter. Everything else (simulation, tests, `--fake` sessions, the keyword interpreter) works without a key.

1. Create a key at https://aistudio.google.com/apikey
2. Turn on billing for that key's project. **Lyria is not on the free tier** (about $0.04 USD per 30-second clip).
3. Create a file named `.env` in the repo root (same folder as this README) containing:

   ```
   GEMINI_API_KEY=your_key_here
   ```

   No quotes or spaces. `.env.example` shows the format. On Windows, create the file in VS Code (right-click, New File) rather than with `echo`, which can save it in an encoding Python can't read.

4. Check it will not be committed: `git check-ignore .env` should print `.env`.

**Never commit `.env` or share the key in the group chat.**

Optional: set `GEMINI_TEXT_MODEL=...` in `.env` to change which Gemini model the context interpreter uses (default `gemini-3.5-flash-lite`).

## Running

**Simulation** (free, no key):

```
python src/run_simulation.py
```

**Tests** (free, no key):

```
pytest
```

**Interactive session**:

```
python src/session.py --fake --rounds 8                         # free: synthetic beeps, fixed start
python src/session.py --fake --interpreter keywords --rounds 8  # free: + placeholder interpreter
python src/session.py --fake --interpreter gemini --rounds 8    # real Gemini, fake music (no Lyria cost)
python src/session.py --interpreter gemini --rounds 1 --no-final  # one real Lyria clip (~$0.04)
python src/session.py --interpreter gemini                      # full real session (20 rounds + 3 finals)
python src/session.py --resume last                             # continue last session if you want to break or if there
                                                                # is an API error 
```

| Option | What it does |
|---|---|
| `--fake` | Use free synthetic clips instead of Lyria |
| `--rounds N` | Number of feedback rounds (default 20). Checkpoints above N are skipped |
| `--interpreter none/keywords/gemini` | How to choose the starting direction. `none` always starts at pop/medium |
| `--prior-strength K` | How long the context's starting assumption lasts (default 4). 0 = it only picks the first clip |
| `--no-final` | Skip the blind final comparison |
| `--seed N` | Make the random choices repeatable |

During a session, answer `y` or `n`. Type `r` to replay the clip or `q` to quit (progress is saved). On macOS clips play in the terminal; on Windows they open in the default music player and you press Enter when done.

Each session is saved to `sessions/<date-time>/`: the clips plus `session.json` with the mood and situation, the interpreter's suggestions, every round's answers, the checkpoint picks, and the final ratings. The final results are only printed after the listener is done, so the comparison stays blind.

**Cost of a full real session:** 20 rounds + 3 final clips = 23 Lyria clips, about $0.92 USD. Use `--rounds 8` while developing.

## Analysis

```
python src/analyze.py         # analyze the results
python src/analyze.py --plot  # plot to compare results of the different checkpoints
```

## The starting-assumption rule

`context.py` turns the interpreter's suggestions into starting probabilities for the **appropriateness** model only (the situation says what fits the moment, not what this person enjoys, so enjoyment starts neutral):

| Candidate | Starting probability |
|---|---|
| Exact match with suggestion 1 / 2 / 3 | 0.80 / 0.72 / 0.65 |
| Same genre or same intensity as a suggestion | 0.55 |
| No match | 0.40 |

The prediction is a blend of this prior and the learned model, where the learned model's weight is `n / (n + K)` after `n` answers. With the default `K = 4`: 0 answers is all prior, 4 answers is half and half, 20 answers is mostly learned. The 0-interaction checkpoint uses the interpreter's top suggestion, so the baseline gets the same context but no personal feedback.

## Privacy and participants

- The listener's mood and situation are **sent to Google's Gemini** when `--interpreter gemini` is used (the session says so on screen). They are never sent to Lyria.
- Use a **billing-enabled** key for anything real participants type. Under the Gemini API terms, content sent on the unpaid tier may be used by Google to improve its products and may be read by human reviewers.
- Participants must be 18 or older (Gemini API terms).
- Confirm the course's participant process with the instructor before running sessions with anyone outside the group.
- `sessions/` contains participants' descriptions and answers and is in `.gitignore`. Do not commit it.

## Status

Done:

- Search space, two logistic regression models, controller, simulated listener, simulation
- Lyria generator (`generator.py`) and free fake generator
- Interactive session with checkpoints and blind final comparison (`session.py`)
- Ability to resume a session if you quit or if there is an API error 
- Context interpreter with keyword placeholder and Gemini version, plus tests (`context.py`)
- First real end-to-end run: Gemini interpreter + real Lyria clip working. Lyria uses the `v1beta` API; if it ever returns no audio, `generator.py` prints Google's reason.
- Code version (git commit) recorded in each session log
- Analysis script that combines `sessions/*/session.json` into the 0 vs 8 vs 20 results (paired per listener)
