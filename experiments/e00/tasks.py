"""E00 room families and seeded task splits."""
from pathlib import Path

import numpy as np

from environments.generators.room import generate

COURSES = ("T01", "T02", "T03")
BUDGET = {"T01": 200, "T02": 320, "T03": 400}


def build(directory, seed):
    rng = np.random.default_rng(seed)
    manifest = {split: [] for split in ("train", "validation", "test")}
    for course in COURSES:
        # Whole rooms (including both travel directions) belong to one split.
        for index, split in enumerate(["train"] * 8 + ["validation"] * 3 + ["test"] * 6):
            name = f"LAB_E00_{course}_{index:02d}"
            length = 43 + index
            edge = length // 2 + index % 3 - 1
            width = 1 + index % 2
            rise = (index // 2) % 2 if course == "T03" else 1
            layout = dict(length=length, feature_x=edge, gap=width,
                          platform_width=width, rise=rise)
            if not (Path(directory) / (name + ".txt")).exists():
                generate(directory, name, dict(T01="flat", T02="bump", T03="gap")[course], **layout)

            if split == "train":
                cases = [(a, b, d) for a in range(3, 12) for b in range(3, 11)
                         for d in (1, -1)]
                rng.shuffle(cases)
            else:
                pairs = [(3, 5), (5, 4), (7, 7), (9, 8)] if split == "test" else [(4, 4), (7, 6)]
                cases = [(a, b, d) for a, b in pairs for d in (1, -1)]
            for number, (a, b, direction) in enumerate(cases):
                higher = rise if course == "T03" else 0
                left, right = (edge - a, 4), (edge + width + b, 4 + higher)
                if direction < 0:
                    left, right = right, left
                manifest[split].append(dict(
                    id=f"{name}_{number:03}", room=name, course=course,
                    spawn=left, target=(right[0] + 0.5, right[1] + 0.58),
                    floor=right[1] - 1, seed=int(rng.integers(2**31)),
                    geometry=layout, direction=direction,
                ))
    return manifest
