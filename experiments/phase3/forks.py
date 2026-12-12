"""Two floor pipes. One traverses a full-height wall, the other stays on the starting side."""

from environments.generators.room import generate

from . import exploration, models, ranking
from .core import ROOMS, batch, explore, learn, real


def make(i):
    start = 16 + i % 6
    left, right = start - 4 - i % 3, start + 4
    goal = 46 + i % 4
    wall = 34
    tunnel = right if i % 2 == 0 else left
    decoy = left if tunnel == right else right
    # An outer, deep U encloses the inner U. If the right mouth is
    # correct, place the decoy's other end to its left instead.
    partner = decoy - 5 if decoy == left else decoy + 5
    room = f"LAB_P3_FORK_{i}"
    path = generate(ROOMS, room, "flat")
    lines = path.read_text().splitlines()
    tiles = lines[11].split("|")
    for x in range(1, 63):
        for y in (4, 5):
            tiles[38 * x + 37 - y] = "1"
    for y in range(4, 37):
        tiles[38 * wall + 37 - y] = "1"
    for a, b, depth in ((tunnel, goal - 4, 1), (decoy, partner, 4)):
        for x in range(min(a, b), max(a, b) + 1):
            tiles[38 * x + 37 - depth] = "1,3"
        for x in (a, b):
            for y in range(depth + 1, 5):
                tiles[38 * x + 37 - y] = "1,3"
            tiles[38 * x + 37 - 5] = "4,3"
    lines[11] = "|".join(tiles)
    path.write_text("\n".join(lines) + "\n")
    if len(learn.layout(room)[3]) != 2:
        raise RuntimeError("Ambiguous pipe topology")
    return dict(
        room=room,
        spawn=[start, 6],
        goal=[goal, 7],
        seed=91200 + i,
        skill="pipe",
        limit=125,
        split="fork",
        through=tunnel,
        decoy=decoy,
    )


def choose(c, method, ranker):
    if method in ("rank", "blend"):
        return ranking.rank(c, ranker, method == "blend")[0]["option"]
    return explore.ranked(c, int(method[1]))[0]


def benchmark():
    tasks = [make(i) for i in range(12)]
    ranker = ranking.load()
    net, cfg = models.load("timed")
    for name in ("d0", "d2", "d8", "d9", "rank", "blend", "A4"):

        def create(c):
            if name == "A4":
                return exploration.policy(c, "A4", net, cfg)
            return explore.option_policy(choose(c, name, ranker), c)

        batch("fork-" + name, tasks, create, real)


if __name__ == "__main__":
    benchmark()
