"""Paired native digital input regression and single-frame edge probe."""
import json
from .native import ROOT, ENDPOINT, RainWorldEnvironment, trials, head, save


def main():
    rows = []
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for d in trials("pilot2"):
            c = d["case"]
            if c["skill"] not in ("slide", "roll", "gap", "jump", "pipe"):
                continue
            for mode in (False, True):
                for delay in (0, 1) if mode else (0,):
                    env.load_room(c["room"])
                    s = env.reset(spawn=tuple(c["spawn"]), seed=c["seed"], digital_axes=mode)
                    frames = []
                    shifted = False
                    for step in d["steps"]:
                        a, ticks = step["action"], step["requested_ticks"]
                        if delay and not shifted and a["jump"]:
                            shifted = True
                            plans = [(dict(a, jump=False), 1), (a, ticks-1)]
                        else:
                            plans = [(a, ticks)]
                        for action, length in plans:
                            result = env.step(action, length)
                            if result["termination"] != "tick_limit" or result["actual_ticks"] != length:
                                raise RuntimeError(result["termination"])
                            for f in result["frames"]:
                                frames.append(f)
                                if (f["requested"] != action or f["tick"] != len(frames)
                                        or f["game_clock"] != s["game_clock"]+len(frames)):
                                    raise ValueError("Input timing mismatch")
                    old = [f for step in d["steps"] for f in step["frames"]]
                    equal = all(f["chunks"] == g["chunks"] for f, g in zip(frames, old, strict=True))
                    first_diff = next((f["tick"] for f, g in zip(frames, old)
                                       if f["chunks"] != g["chunks"]), None)
                    if not mode and not equal and not (c["skill"] == "pipe" and
                            (old[first_diff-1]["shortcut_exit"] or frames[first_diff-1]["shortcut_exit"])):
                        raise ValueError("Legacy regression outside shortcut exit")
                    rows.append(dict(skill=c["skill"], digital=mode, delay=delay, shifted=shifted,
                                     matches_old=equal, first_diff=first_diff,
                                     old_clock=d["initial"]["game_clock"], clock=s["game_clock"],
                                     exits=[f["tick"] for f in frames if f["shortcut_exit"]],
                                     animations=sorted({f["animation"] for f in frames}),
                                     final=head(frames[-1]), peak=max(head(f)[1] for f in frames)))
                    save(ROOT/"edges"/f"{c['skill']}-{int(mode)}-{delay}.gz", dict(case=c, frames=frames))
    (ROOT/"edges"/"results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
