# Runs one real listening session in the terminal: generate a clip, play it,
# ask the two yes/no questions, update the models, repeat. Then a blind final comparison.
#
#   python src/session.py --fake                          # free test run with synthetic beeps
#   python src/session.py --fake --interpreter keywords   # + free placeholder context interpreter
#   python src/session.py --interpreter gemini --rounds 8 # real Lyria clips + Gemini interpreter
#
# --interpreter none (default) keeps the old behaviour: always start from INITIAL_GUESS.
#
# Everything is saved to sessions/<timestamp>/ (clips + session.json).

import argparse
import json
import platform
import random
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from context import Direction, GeminiInterpreter, Interpretation, KeywordInterpreter, attach_context
from controller import Controller
from feedback import Feedback
from generator import FakeGenerator, GenerationError, LyriaGenerator
from run_simulation import CHECKPOINTS, INITIAL_GUESS

SESSIONS_DIR = Path("sessions")

# Play a clip. Open the file in the default player and wait for the listener to press Enter.
def play(path):
    system = platform.system()
    if system == "Darwin" and shutil.which("afplay"):
        subprocess.run(["afplay", str(path)])
        return
    if system == "Windows":
        import os
        os.startfile(str(path))
    elif shutil.which("ffplay"):
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)])
        return
    elif shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(path)])
    else:
        print(f"  (couldn't find an audio player, open this file yourself: {path})")
    input("  Press Enter when the clip has finished playing...")

# Ask a yes/no question. 'r' replays the clip, 'q' quits (progress is saved).
def ask(question, clip_path):
    while True:
        a = input(f"  {question} [y/n, r = replay, q = quit]: ").strip().lower()
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False
        if a == "r":
            play(clip_path)
        elif a == "q":
            raise KeyboardInterrupt
        else:
            print("  Please type y or n.")

def listen_and_rate(generator, genre, intensity, out_path):
    clip = generator.generate(genre, intensity, out_path)
    print(f"  (generated in {clip.seconds_to_generate}s)")
    play(clip.path)
    enjoyed = ask("Did you enjoy this clip?", clip.path)
    appropriate = ask("Was this clip appropriate for your situation?", clip.path)
    return clip, enjoyed, appropriate

def save(log, folder):
    (folder / "session.json").write_text(json.dumps(log, indent=2, default=str))

def git_commit():
    """Short commit hash of the code that ran this session ('-dirty' if uncommitted changes)."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (h + "-dirty") if h and dirty else (h or "unknown")
    except Exception:
        return "unknown"

def find_session(arg):
    """A folder path, or 'last' for the most recent unfinished session."""
    if arg != "last":
        return Path(arg)
    for path in sorted(SESSIONS_DIR.glob("*/session.json"), reverse=True):
        if not json.loads(path.read_text()).get("completed"):
            return path.parent
    sys.exit("No unfinished sessions found.")


def restore(folder, seed=None):
    """Load a saved session and rebuild the controller by replaying its answers."""
    log = json.loads((folder / "session.json").read_text())
    log["checkpoint_choices"] = {int(k): v for k, v in log["checkpoint_choices"].items()}
    controller = Controller(seed=seed)
    saved = log.get("interpretation")
    if saved:  # reuse the saved suggestions, no new Gemini call
        interpretation = Interpretation([Direction(**d) for d in saved["directions"]],
                                        saved["source"], saved.get("used_fallback", False))
        attach_context(controller, interpretation, log["prior_strength"])
    for r in log["rounds"]:
        controller.update(Feedback(r["genre"], r["intensity"], r["enjoyed"], r["appropriate"]))
    return log, controller

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="use free synthetic clips instead of Lyria")
    ap.add_argument("--rounds", type=int, default=max(CHECKPOINTS), help="feedback rounds (default 20)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-final", action="store_true", help="skip the blind final comparison")
    ap.add_argument("--interpreter", choices=["none", "keywords", "gemini"], default="none",
                    help="how to pick the starting direction from mood/situation")
    ap.add_argument("--prior-strength", type=float, default=4.0,
                    help="how long the context's starting assumption lasts (0 = only picks the first clip)")
    ap.add_argument("--resume", metavar="FOLDER",
                    help="continue an unfinished session: a folder path, or 'last' for the most recent one")
    args = ap.parse_args()

    resuming = args.resume is not None
    if resuming:
        folder = find_session(args.resume)
        log, controller = restore(folder, args.seed)
        if log.get("completed"):
            sys.exit("That session is already complete.")
        log.pop("error", None)
        log["resumed"] = log.get("resumed", 0) + 1
        rounds_total = log["rounds_planned"]
        use_fake = log["generator"] == "fake"
        print(f"Resuming {folder}: {len(log['rounds'])}/{rounds_total} rounds done, "
              f"{len(log['final'])} final clips done.")
    else:
        rounds_total = args.rounds
        use_fake = args.fake

    checkpoints = [c for c in CHECKPOINTS if c <= rounds_total]
    try:
        generator = FakeGenerator() if use_fake else LyriaGenerator()
        interpreter = None
        if not resuming and args.interpreter != "none":
            interpreter = {"keywords": KeywordInterpreter, "gemini": GeminiInterpreter}[args.interpreter]()
    except (GenerationError, RuntimeError) as e:
        sys.exit(str(e))

    rng = random.Random(args.seed)

    if not resuming:
        folder = SESSIONS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        controller = Controller(seed=args.seed)

        print("\nDescribe how you feel and what you're doing right now.")
        if args.interpreter == "gemini":
            print("(This is sent to Google's Gemini to pick a starting style. It is NOT sent to the music generator.)")
        else:
            print("(This stays on this computer. It is NOT sent to the music generator.)")
        mood = input("  Mood: ").strip()
        situation = input("  Situation: ").strip()

        log = {
            "started": datetime.now().isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "generator": generator.model,
            "mood": mood,
            "situation": situation,
            "interpreter": args.interpreter,
            "prior_strength": args.prior_strength,
            "rounds_planned": rounds_total,
            "rounds": [],
            "final": [],
        }

        # Starting point: either the fixed INITIAL_GUESS, or the interpreter's top suggestion
        if interpreter:
            interpretation = interpreter.interpret(mood, situation)
            log["interpretation"] = interpretation.to_dict()
            attach_context(controller, interpretation, args.prior_strength)
            first = (interpretation.directions[0].genre, interpretation.directions[0].intensity)
        else:
            first = INITIAL_GUESS
        # 0 rounds = same context, no personal feedback (this is the baseline in the final comparison)
        log["checkpoint_choices"] = {0: list(first)}
        save(log, folder)

    first = tuple(log["checkpoint_choices"][0])

    try:
        # ---- feedback rounds (continue after the last saved round)
        for round_num in range(len(log["rounds"]) + 1, rounds_total + 1):
            if round_num == 1:
                genre, intensity = first
            else:
                genre, intensity = controller.next_choice()
            print(f"\nRound {round_num}/{rounds_total}")
            clip, enjoyed, appropriate = listen_and_rate(
                generator, genre, intensity, folder / f"round{round_num:02d}_{genre}_{intensity}")
            controller.update(Feedback(genre, intensity, enjoyed, appropriate))

            entry = {"round": round_num, "enjoyed": enjoyed, "appropriate": appropriate, **asdict(clip)}
            if round_num in checkpoints:
                log["checkpoint_choices"][round_num] = list(controller.best_guess())
                entry["checkpoint_choice"] = log["checkpoint_choices"][round_num]
            log["rounds"].append(entry)
            save(log, folder)

        # ---- blind final comparison: a FRESH clip from each checkpoint's choice, in random order
        if not args.no_final:
            if "final_order" not in log:  # save the order so a resumed session keeps it
                order = list(log["checkpoint_choices"].keys())
                rng.shuffle(order)
                log["final_order"] = order
                save(log, folder)
            order = log["final_order"]
            done = len(log["final"])
            if done == 0:
                print(f"\nFinal part: {len(order)} new clips in random order. Rate each one the same way.")
            else:
                print("\nContinuing the final part.")
            for i in range(done + 1, len(order) + 1):
                cp = order[i - 1]
                genre, intensity = log["checkpoint_choices"][cp]
                print(f"\nFinal clip {i}/{len(order)}")
                clip, enjoyed, appropriate = listen_and_rate(
                    generator, genre, intensity, folder / f"final{i}")
                log["final"].append({"checkpoint": cp, "enjoyed": enjoyed, "appropriate": appropriate,
                                     "both": enjoyed and appropriate, **asdict(clip)})
                save(log, folder)

        log["completed"] = True
        print("\nThanks, that's the end of the session!")
    except KeyboardInterrupt:
        log["completed"] = False
        print("\nStopped early. Progress so far is saved.")
        print(f"Continue later with: python src/session.py --resume {folder}")
    except GenerationError as e:
        log["completed"] = False
        log["error"] = str(e)
        print(f"\nGeneration failed: {e}. Progress so far is saved.")
        print(f"Continue later with: python src/session.py --resume {folder}")
    finally:
        save(log, folder)
        print(f"Session saved to {folder}/session.json")

    # Results only make sense to show after the listener is done (keeps the final part blind)
    if log["final"] and log.get("completed"):
        print("\nResults by checkpoint (both = enjoyed AND appropriate):")
        for f in sorted(log["final"], key=lambda x: x["checkpoint"]):
            print(f"  after {f['checkpoint']:>2} rounds: {f['genre']} / {f['intensity']}  "
                  f"enjoyed={f['enjoyed']}  appropriate={f['appropriate']}  both={f['both']}")
            
if __name__ == "__main__":
    main()
