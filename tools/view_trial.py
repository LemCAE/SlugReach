"""Export a standalone HTML trajectory viewer for one recorded trial."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trial = json.loads(args.trial.read_text(encoding="utf-8"))
    terrain_id = trial["environment"]["terrain_id"]
    terrain = json.loads((args.trial.parent.parent / "terrain" / (terrain_id + ".json")).read_text(encoding="utf-8"))
    states = [state for state in [trial["initial"], *trial["frames"]] if state is not None]
    data = json.dumps({"terrain": terrain, "title": trial["environment"]["room"],
                       "states": states}).replace("<", "\\u003c")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(HTML.replace("__DATA__", data), encoding="utf-8")


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SlugReach · 运动轨迹</title><link rel="icon" href="data:,">
<style>
:root { color-scheme: dark; background:#141a19; color:#e9f2ed; font:16px system-ui,sans-serif }
body { max-width:70rem; margin:2rem auto; padding:0 1rem }
h1 { font-size:1.5rem }
canvas { display:block; width:100%; background:#202927; border:1px solid #53615b }
.controls { display:flex; align-items:center; gap:1rem; margin:1rem 0; flex-wrap:wrap }
input { flex:1; min-width:10rem; accent-color:#78d4ab }
button { padding:.4rem .8rem }
pre { background:#202927; padding:1rem; overflow:auto; line-height:1.5 }
</style>
<h1 id="title"></h1>
<canvas id="view" aria-label="房间地形与蛞蝓猫运动轨迹"></canvas>
<div class="controls"><button id="play">播放</button><label for="tick">物理步</label>
<input id="tick" type="range" min="0" value="0"><output id="index"></output></div>
<pre id="info" aria-label="当前步状态"></pre>
<script>
const {terrain, title, states} = __DATA__;
const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const canvas = document.querySelector("#view"), ctx = canvas.getContext("2d");
const tick = document.querySelector("#tick"), info = document.querySelector("#info");
const play = document.querySelector("#play"), scale = 15, factor = scale / 20;
canvas.width = terrain.width * scale; canvas.height = terrain.height * scale;
document.querySelector("#title").textContent = title + " · 运动轨迹";
tick.max = states.length - 1;
const yToCanvas = y => canvas.height - y * factor;
function draw() {
  const i = Number(tick.value), current = states[i];
  document.querySelector("#index").textContent = current.tick + " / " + states.at(-1).tick;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let y = 0; y < terrain.height; y++) {
    for (let x = 0; x < terrain.width; x++) {
      const code = letters.indexOf(terrain.tiles[y * terrain.width + x]);
      const left = x * scale, top = canvas.height - (y + 1) * scale;
      ctx.fillStyle = "#547060";
      if (code & 7) ctx.fillRect(left, top, scale, scale);
      ctx.fillStyle = "#d5bc80";
      if (code & 8) ctx.fillRect(left + scale / 2, top, 2, scale);
      if (code & 16) ctx.fillRect(left, top + scale / 2, scale, 2);
    }
  }
  for (const [index, color] of ["#8af3c7", "#ffc581"].entries()) {
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 1.4;
    for (let j = 0; j <= i; j++) {
      const p = states[j]?.chunks[index].position;
      if (!p) continue;
      const op = j === 0 || states[j].room !== states[j - 1].room ? "moveTo" : "lineTo";
      ctx[op](p.x * factor, yToCanvas(p.y));
    }
    ctx.stroke();
    const p = current.chunks[index].position;
    ctx.beginPath(); ctx.fillStyle = color;
    ctx.arc(p.x * factor, yToCanvas(p.y), index === 0 ? 5 : 4, 0, 2 * Math.PI); ctx.fill();
  }
  const where = current.chunks[0].position;
  const vel = current.chunks[0].velocity;
  const input = current.input;
  info.textContent = [
    current.room + "  " + current.body_mode + " / " + current.animation,
    "头块位置 " + where.x.toFixed(2) + ", " + where.y.toFixed(2) +
      "  速度 " + vel.x.toFixed(2) + ", " + vel.y.toFixed(2),
    "方向 " + input.x + ", " + input.y + "  " +
      [["跳跃",input.jump],["抓取",input.grab],["投掷",input.throw_item]].filter(x=>x[1]).map(x=>x[0]).join(" "),
    "手持 " + current.held.filter(Boolean).join(", ") + (current.thrown ? "  已投掷 " + current.thrown : "")
  ].join("\\n");
}
let animation;
function pause() { clearInterval(animation); animation = undefined; play.textContent = "播放"; }
play.addEventListener("click", () => {
  if (animation) { pause(); return; }
  if (Number(tick.value) === Number(tick.max)) tick.value = 0;
  play.textContent = "暂停";
  animation = setInterval(() => {
    tick.valueAsNumber += 1; draw();
    if (Number(tick.value) === Number(tick.max)) pause();
  }, 25);
});
tick.addEventListener("input", draw); draw();
</script>
"""

if __name__ == "__main__":
    main()
