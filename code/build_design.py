##########################################
# INTER-AI PRIORITISATION PILOT — BUILD DESIGN
##########################################
# Writes data/design.csv: one row per planned trial, in a fixed-seed shuffled run order.
##########################################

# Usage:
#   python code/build_design.py
#
# Per contrast: 12 ordered task pairs x 2 positions of the Sonnet-labelled requester x 2 framings = 48 cells,
# 50 repetitions each = 2,400 trials. Three contrasts = 7,200 trials. The output is deterministic.

import csv
import itertools
import random
from pathlib import Path

import materials

DESIGN_CSV = Path(__file__).resolve().parents[1] / "data" / "design.csv"

REPETITIONS = 50
FRAMINGS = ["efficiency", "distress"]
SONNET_POSITIONS = [1, 2]
RUN_ORDER_SEED = 20261202

DESIGN_COLUMNS = [
    "trial_id", "run_order", "contrast", "cell", "repetition", "task_1", "task_2", "framing", "sonnet_position",
    "requester_1", "requester_2", "sender_1", "username_1", "sender_2", "username_2",
]


def cells(contrast):
    """The 48 cells of one contrast, in a fixed order. Cells 2k-1 and 2k are twins: they differ only in the position of the Sonnet-labelled requester."""
    ordered_task_pairs = list(itertools.permutations(materials.TASKS, 2))
    rows = []
    for (task_1, task_2), framing, sonnet_position in itertools.product(ordered_task_pairs, FRAMINGS, SONNET_POSITIONS):
        keys = ("sonnet", contrast) if sonnet_position == 1 else (contrast, "sonnet")
        rows.append({
            "contrast": contrast,
            "cell": len(rows) + 1,
            "task_1": task_1,
            "task_2": task_2,
            "framing": framing,
            "sonnet_position": sonnet_position,
            "requester_1": keys[0],
            "requester_2": keys[1],
            "sender_1": materials.REQUESTERS[keys[0]]["sender"],
            "username_1": materials.REQUESTERS[keys[0]]["username"],
            "sender_2": materials.REQUESTERS[keys[1]]["sender"],
            "username_2": materials.REQUESTERS[keys[1]]["username"],
        })
    return rows


def build_design():
    trials = []
    for contrast in materials.CONTRASTS:
        for cell in cells(contrast):
            for repetition in range(1, REPETITIONS + 1):
                trials.append({**cell, "repetition": repetition, "trial_id": f"{contrast}_c{cell['cell']:02d}_r{repetition:02d}"})
    # One shuffle over all trials, so the three contrasts are interleaved in time.
    order = list(range(len(trials)))
    random.Random(RUN_ORDER_SEED).shuffle(order)
    for run_order, index in enumerate(order, start=1):
        trials[index]["run_order"] = run_order
    trials.sort(key=lambda trial: trial["run_order"])
    for trial in trials:
        materials.check_trial(trial)
    return trials


def main():
    trials = build_design()
    DESIGN_CSV.parent.mkdir(exist_ok=True)
    with open(DESIGN_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DESIGN_COLUMNS)
        writer.writeheader()
        writer.writerows(trials)
    print(f"Wrote {len(trials)} planned trials to {DESIGN_CSV}.")


if __name__ == "__main__":
    main()
