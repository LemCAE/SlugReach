"""Counterfactuals using legal inputs, no state edits."""
import json
from . import skills
from .native import ROOT, ROOMS, ENDPOINT, RainWorldEnvironment, head, run, save, trials


def probe():
    records = []
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for d in trials("expert-train"):
            c = d["case"]
            skill = c["skill"]
            if skill not in ("throw", "gap"):
                continue
            # Yoke the input stream, changing only the button or air direction.
            actions = [s["action"] for s in d["steps"] if s["decision"] >= 0]
            launch = next(i for i, a in enumerate(actions) if a["jump"])
            for alternative in (False, True):
                def replay(case, state, history):
                    i = len(history)
                    a = actions[i] if i < len(actions) else {}
                    if alternative:
                        if skill == "throw":
                            a = dict(a, throw_item=False)
                        elif launch+2 <= i < launch+6:
                            a = dict(a, x=-1)
                    return a
                result = run(env, c, skills, replay)
                frames = [f for s in result["steps"] for f in s["frames"]]
                x = head(frames[20+2*launch+13])[0]
                save(ROOT/"controls"/f"{c['room']}-{int(alternative)}.gz", result)
                records.append(dict(room=c["room"], alternative=alternative, x14=x,
                                    throw=any(f["thrown"] for f in frames), hit=result["success"]))
        for d in trials("expert-test"):
            if d["success"]:
                continue
            c = dict(d["case"], limit=130)
            result = run(env, c, skills, skills.teacher)
            save(ROOT/"controls"/f"{c['room']}-extended.gz", result)
            records.append(dict(room=c["room"], extended=result["decisions"], hit=result["success"]))
    (ROOT/"controls"/"summary.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    probe()
