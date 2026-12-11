# Combines sessions/*/session.json into the 0 vs 8 vs 20 results
#
#   python src/analyze.py                    # analyze real sessions in sessions/
#   python src/analyze.py --plots            # also save a figure to figures/results.png
#   python src/analyze.py --demo --plots     # test on made-up data (written to sessions-demo/)
#   python src/analyze.py --include-fake     # also count sessions made with --fake
#   python src/analyze.py --exclude-fallback # drop sessions where Gemini failed

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from scipy.stats import binomtest

from space import CANDIDATES

CHECKPOINTS = [0, 8, 20]
OUTCOMES = ["both", "enjoyed", "appropriate"]


# Keep only complete sessions that rated all three checkpoint clips
def load_sessions(folder, include_fake, exclude_fallback):
    sessions, skipped = [], Counter()
    for path in sorted(Path(folder).glob("*/session.json")):
        log = json.loads(path.read_text())
        log["_folder"] = path.parent.name
        if log.get("generator") == "fake" and not include_fake:
            skipped["made with --fake"] += 1
            continue
        if not log.get("completed"):
            skipped["incomplete"] += 1
            continue
        by_cp = {f["checkpoint"]: f for f in log.get("final", [])}
        if sorted(by_cp) != CHECKPOINTS:
            skipped["missing checkpoint ratings"] += 1
            continue
        if exclude_fallback and log.get("interpretation", {}).get("used_fallback"):
            skipped["interpreter fell back"] += 1
            continue
        log["_by_cp"] = by_cp
        sessions.append(log)
    return sessions, skipped


# Number of listeners who said yes to one outcome at one checkpoint
def rate(sessions, cp, outcome):
    return sum(bool(s["_by_cp"][cp][outcome]) for s in sessions)

# Exact McNemar test for one listener rating two clips.
# Only listeners who answered differently on the two clips carry information.
def mcnemar(sessions, a, b, outcome):
    only_a = sum(1 for s in sessions if s["_by_cp"][a][outcome] and not s["_by_cp"][b][outcome])
    only_b = sum(1 for s in sessions if s["_by_cp"][b][outcome] and not s["_by_cp"][a][outcome])
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5).pvalue
    return only_a, only_b, p


# Checkpoint pairs where the system picked the same (genre, intensity)
def same_choice_pairs(session):
    choices = {int(k): tuple(v) for k, v in session["checkpoint_choices"].items()}
    return [(a, b) for a, b in combinations(CHECKPOINTS, 2) if choices.get(a) == choices.get(b)]


def report(sessions, skipped):
    n = len(sessions)
    print(f"Sessions analysed: {n}")
    for reason, count in skipped.items():
        print(f"  skipped {count}: {reason}")
    if n == 0:
        print("\nNothing to analyse yet.")
        return

    print("\nRate of 'yes' at each checkpoint (the same listeners at every checkpoint)")
    print(f"  {'':<12}" + "".join(f"{'after ' + str(cp):>12}" for cp in CHECKPOINTS))
    for outcome in OUTCOMES:
        cells = "".join(f"{rate(sessions, cp, outcome):>5}/{n} {rate(sessions, cp, outcome) / n:>4.0%} "
                        for cp in CHECKPOINTS)
        print(f"  {outcome:<12}{cells}")

    print("\nPaired comparisons, 'both' (exact McNemar test)")
    print("  'only X' = listeners who said yes to X but no to the other clip")
    for a, b in combinations(CHECKPOINTS, 2):
        only_a, only_b, p = mcnemar(sessions, a, b, "both")
        print(f"  after {a:>2} vs after {b:>2}:  only {a}: {only_a}   only {b}: {only_b}   "
              f"p = {p:.3f}   (x3 adjusted: {min(1.0, p * 3):.3f})")

    print("\nChecks")
    same = [(s["_folder"], same_choice_pairs(s)) for s in sessions]
    same = [(f, pairs) for f, pairs in same if pairs]
    print(f"  sessions where two checkpoints used the same genre and intensity: {len(same)}/{n}")
    for folder, pairs in same:
        print(f"    {folder}: checkpoints {pairs}")
    fallbacks = sum(bool(s.get("interpretation", {}).get("used_fallback")) for s in sessions)
    print(f"  sessions where the interpreter fell back to the default: {fallbacks}/{n}")
    commits = Counter(s.get("git_commit", "unknown") for s in sessions)
    print(f"  code versions: {dict(commits)}")
    if any(c.endswith("-dirty") or c == "unknown" for c in commits):
        print("  WARNING: some sessions ran with uncommitted or unknown code")


# 95% confidence interval for a proportion (works well for small n)
def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)

# Bar chart of the yes-rate at each checkpoint, one group of bars per outcome
def plot_results(sessions, outdir="figures"):
    import matplotlib
    matplotlib.use("Agg")  # save to file, no window needed
    import matplotlib.pyplot as plt

    n = len(sessions)
    Path(outdir).mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.26
    for j, outcome in enumerate(OUTCOMES):
        rates, lows, highs = [], [], []
        for cp in CHECKPOINTS:
            k = rate(sessions, cp, outcome)
            lo, hi = wilson(k, n)
            rates.append(k / n)
            lows.append(k / n - lo)
            highs.append(hi - k / n)
        xs = [i + (j - 1) * width for i in range(len(CHECKPOINTS))]
        ax.bar(xs, rates, width, yerr=[lows, highs], capsize = 3, label = outcome)

    ax.set_xticks(range(len(CHECKPOINTS)))
    ax.set_xticklabels([f"{cp} interactions" for cp in CHECKPOINTS])
    ax.set_ylabel("Proportion answering yes")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Listener ratings at each checkpoint (n = {n}, 95% CI)")
    ax.legend()
    fig.tight_layout()
    path = Path(outdir) / "results.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"\nFigure saved to {path}")

# Write made-up sessions so the script can be tested for free. NOT real data.
def make_demo(folder, n=12, seed=0):
    rng = random.Random(seed)
    p_yes = {0: 0.55, 8: 0.70, 20: 0.80}
    for i in range(n):
        choices = {cp: list(rng.choice(CANDIDATES)) for cp in CHECKPOINTS}
        final = []
        for cp in rng.sample(CHECKPOINTS, 3):
            enjoyed = rng.random() < p_yes[cp]
            appropriate = rng.random() < p_yes[cp]
            final.append({"checkpoint": cp, "enjoyed": enjoyed, "appropriate": appropriate,
                          "both": enjoyed and appropriate})
        log = {"generator": "demo", "completed": True, "git_commit": "demo",
               "interpretation": {"used_fallback": False},
               "checkpoint_choices": {str(cp): c for cp, c in choices.items()}, "final": final}
        out = Path(folder) / f"demo{i:02d}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "session.json").write_text(json.dumps(log))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="sessions")
    ap.add_argument("--demo", action="store_true", help="analyse made-up data to test the script")
    ap.add_argument("--include-fake", action="store_true")
    ap.add_argument("--exclude-fallback", action="store_true")
    ap.add_argument("--plots", action="store_true", help="save a results figure to figures/")
    args = ap.parse_args()

    folder = args.folder
    if args.demo:
        folder = "sessions-demo"
        make_demo(folder)
        print("DEMO MODE: made-up data, not real results\n")
    sessions, skipped = load_sessions(folder, args.include_fake, args.exclude_fallback)
    report(sessions, skipped)

    if args.plots and sessions:
        plot_results(sessions)