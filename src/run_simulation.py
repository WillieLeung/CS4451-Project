import numpy as np

from controller import Controller
from simulate import SimulatedListener

CHECKPOINTS = [0, 8, 20]
INITIAL_GUESS = ("pop", "medium") # first guess
N_LISTENERS = 50

# Run one simulated session
def run_one(seed):
    listener = SimulatedListener(seed)
    controller = Controller(seed = seed)

    results = {0: listener.p_both(*INITIAL_GUESS)} # no personalization yet

    for round_num in range(1, max(CHECKPOINTS) + 1):
        if round_num == 1:
            genre, intensity = INITIAL_GUESS
        else:
            genre, intensity = controller.next_choice()
        controller.update(listener.answer(genre, intensity))

        if round_num in CHECKPOINTS:
            results[round_num] = listener.p_both(*controller.best_guess())

    return results, listener.best_p_both()


if __name__ == "__main__":
    all_results = [run_one(seed) for seed in range(N_LISTENERS)]

    print(f"Average over {N_LISTENERS} simulated listeners")
    print("(chance the checkpoint clip is both enjoyed and appropriate)\n")
    for cp in CHECKPOINTS:
        mean = np.mean([r[cp] for r, _ in all_results])
        print(f"  after {cp:>2} interactions: {mean:.3f}")
    print(f"  best possible:           {np.mean([b for _, b in all_results]):.3f}")