"""Build a self-contained HTML player for recorded native Phase 2 trials."""

import argparse
import json
from base64 import b64encode
from pathlib import Path

from experiments.phase2.fields import field, grid
from experiments.phase2.native import ROOMS, ROOT, trials


def encoded(values):
    return b64encode(values.astype("uint8").tobytes()).decode("ascii")


def replay_frame(frame, decision, events, action=None):
    if frame is None:
        return {"decision": decision, "events": events, "requested": action}
    chunks = [
        [c["position"]["x"], c["position"]["y"], c["velocity"]["x"], c["velocity"]["y"],
         c["contact_x"], c["contact_y"]]
        for c in frame["chunks"]
    ]
    return {
        **{key: frame[key] for key in (
            "tick", "game_clock", "body_mode", "animation", "input", "requested", "shortcut",
            "dead", "can_jump", "can_wall_jump", "charge", "held", "stun", "facing",
        )},
        "decision": decision,
        "events": events,
        "chunks": chunks,
        "water": frame["water_level"] if frame["has_water"] else None,
        "air": frame.get("air_in_lungs"),
        "exhausted": frame.get("lungs_exhausted"),
        "submersion": frame.get("head_submersion"),
    }


def load_data(folders, include=None):
    rooms, layers, recordings = {}, {}, []
    for folder in folders:
        before = len(recordings)
        for trial in trials(folder):
            if include is not None and not include(trial):
                continue
            case = trial["case"]
            room = case["room"]
            gravity = trial["initial"]["gravity"]
            if room not in rooms:
                rooms[room] = grid(ROOMS / room)
            geometry = rooms[room]
            key = f"{room}:{case['goal']}:{gravity}"
            if key not in layers:
                layers[key] = {
                    f"D{version}": encoded((255 * field((*geometry[:4], gravity), case["goal"], version)).round())
                    for version in (0, 8, 9)
                }

            frames = [replay_frame(trial["initial"], None, [])]
            for step in trial["steps"]:
                for frame in step["frames"]:
                    events = [e for e in step["events"] if frame is not None and e["tick"] == frame["tick"]]
                    point = replay_frame(frame, step["decision"], events, step["action"])
                    if "control" in step:
                        point["control"] = step["control"]
                    frames.append(point)
            recordings.append({
                "failure": trial.get("diagnostic", {}).get("labels", []),
                "group": folder, "method": trial.get("method", ""), "case": case, "layer": key, "frames": frames, "gravity": gravity,
                **{key: trial[key] for key in ("index", "end", "success", "success_tick")},
            })
        if len(recordings) == before:
            raise ValueError(f"找不到实机记录：{ROOT / folder}")
    terrain = {
        room: {"height": kind.shape[0], "width": kind.shape[1], "kind": encoded(kind),
               "vertical": encoded(vertical), "horizontal": encoded(horizontal)}
        for room, (kind, vertical, horizontal, _, _) in rooms.items()
    }
    return {"rooms": terrain, "layers": layers, "trials": recordings}


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SlugReach 实机回放</title>
<style>
:root { color-scheme: dark; font: 15px/1.5 system-ui,sans-serif; background:#111820; color:#e5edf4 }
body { max-width:1100px; margin:24px auto; padding:0 16px }
h1 { margin:0 0 13px; font-size:23px }
.toolbar,.timeline,.legend { display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; margin:10px 0 }
label { display:inline-flex; gap:6px; align-items:center }
button,select { font:inherit; border:1px solid #455565; border-radius:5px; padding:4px 8px; background:#222e3a }
button:focus-visible,select:focus-visible,input:focus-visible { outline:2px solid #6de1d7 }
button:disabled,select:disabled { opacity:.5 }
canvas { width:100%; height:auto; display:block; background:#18232e; outline:1px solid #455565 }
#seek { flex:1 1 200px; accent-color:#66dfd2 }
#keys { width:100%; height:62px }
#tick { min-width:12em; font-variant-numeric:tabular-nums }
.muted,.legend { color:#adc0ce; font-size:13px }
#status { min-height:1.5em }
#count { white-space:nowrap }
.legend span::before { content:""; display:inline-block; width:10px; height:10px; margin-right:4px; background:var(--key) }
.bar { width:110px; height:8px; background:linear-gradient(to right,#18232e,#00d7ff) }
#scale[hidden] { display:none }
#details { display:grid; grid-template-columns:repeat(auto-fit,minmax(249px,1fr)); gap:10px }
article { min-width:0; border-top:1px solid #455565; padding:7px 0 }
h2 { font-size:14px; margin:0 0 4px; color:#adc0ce }
article div { white-space:pre-wrap; overflow-wrap:anywhere; font-variant-numeric:tabular-nums }
</style>
</head>
<body>
<h1>SlugReach 实机回放</h1>
<div class="toolbar">
  <label>组别 <select id="group"></select></label>
  <label>诊断 <select id="failure"><option value="">全部</option></select></label>
  <label>叠加 <select id="overlay"></select></label>
  <label>结果 <select id="result"><option value="">全部</option><option value="true">成功</option><option value="false">失败</option></select></label>
  <label>试验 <select id="trial"></select></label>
  <label>势场 <select id="layer"><option value="">关闭</option><option>D0</option><option>D8</option><option selected>D9</option></select></label>
  <span class="muted" id="count"></span>
</div>
<div id="status"></div>
<canvas id="map" role="img" aria-label="房间地形、双质点轨迹与势场"></canvas>
<canvas id="keys" width="1100" height="62" aria-label="跳跃拾取投掷的按住时段和当前帧"></canvas>
<div class="legend">
  <span style="--key:#ffcc78">头块</span><span style="--key:#8e9dff">后块</span>
  <span style="--key:#79dba7">目标格</span><span style="--key:#9eacbc">杆件</span>
  <span style="--key:#d391e6">管口</span><label id="scale">势值 0 <i class="bar"></i> 1</label>
</div>
<div class="timeline">
  <button id="play">播放</button><button id="back">前一帧</button><button id="next">后一帧</button>
  <input id="seek" type="range" min="0" max="0" value="0" aria-label="物理步">
  <output id="tick"></output>
</div>
<div id="details">
  <article><h2>按键</h2><div id="input"></div></article>
  <article><h2>控制与诊断</h2><div id="control"></div></article>
  <article><h2>游戏状态</h2><div id="state"></div></article>
  <article><h2>双质点（游戏单位）</h2><div id="chunks"></div></article>
</div>
<script id="recordings" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("recordings").textContent);
const get = id => document.getElementById(id);
const group = get("group"), result = get("result"), trial = get("trial"), layer = get("layer");
const seek = get("seek"), play = get("play"), back = get("back"), next = get("next");
const canvas = get("map"), ctx = canvas.getContext("2d");
const ground = document.createElement("canvas"), terrain = ground.getContext("2d");
const size = 20, colors = ["#ffcc78", "#8e9dff"];
let rows, selected, timer = null, height;

for (const name of new Set(data.trials.map(t => t.group))) group.add(new Option(name, name));
for (const label of new Set(data.trials.flatMap(t => t.failure))) get("failure").add(new Option(label,label));

function filterTrials() {
  rows = data.trials.filter(t => t.group === group.value &&
    (!get("failure").value || t.failure.includes(get("failure").value)) &&
    (result.value === "" || String(t.success) === result.value));
  trial.replaceChildren(...rows.map((t, i) =>
    new Option(String(t.index).padStart(3, "0") + " · " + [t.case.source, t.case.skill, t.method].filter(Boolean).join(" · ") + (t.success ? " ✓" : " ×"), i)));
  get("count").textContent = rows.length + " 条";
  trial.disabled = !rows.length;
  selectTrial();
}

function selectTrial() {
  stop();
  selected = rows[Number(trial.value)];
  seek.value = 0;
  seek.max = selected ? selected.frames.length - 1 : 0;
  const t = selected;
  get("overlay").replaceChildren(new Option("关闭",""));
  if (t) data.trials.forEach((other,i) => {
    if (other !== t && other.case.room===t.case.room && other.case.seed===t.case.seed &&
        String(other.case.goal)===String(t.case.goal))
      get("overlay").add(new Option(other.group+" "+other.method,i));
  });
  get("status").textContent = t ?
    t.case.room + " · 种子 " + t.case.seed + " · 重力 " + t.gravity + " · " +
    (t.success ? "成功，第 " + t.success_tick + " 步达成" : "失败 · " + t.end) : "当前筛选无试验";
  buildMap();
}

function mapY(y) {
  return height - y;
}

function buildMap() {
  get("scale").hidden = !selected || !layer.value;
  if (!selected) {
    ground.width = canvas.width = 800;
    ground.height = canvas.height = 160;
    render();
    return;
  }
  const room = data.rooms[selected.case.room];
  ground.width = canvas.width = room.width * size;
  height = ground.height = canvas.height = room.height * size;
  const kind = atob(room.kind), vertical = atob(room.vertical), horizontal = atob(room.horizontal);
  const values = layer.value ? atob(data.layers[selected.layer][layer.value]) : null;
  terrain.fillStyle = "#18232e";
  terrain.fillRect(0, 0, ground.width, height);
  for (let y = 0; y < room.height; y++) {
    for (let x = 0; x < room.width; x++) {
      const i = y * room.width + x, px = x * size, py = mapY((y+1) * size);
      const type = kind.charCodeAt(i);
      if (values && values.charCodeAt(i)) {
        terrain.fillStyle = "rgba(0,215,255," + values.charCodeAt(i) / 255 + ")";
        terrain.fillRect(px, py, size, size);
      }
      if (type) {
        terrain.fillStyle = ({1:"#4a5965", 2:"#63727e", 3:"#708090", 4:"#d391e6"})[type] || "#526575";
        if (type === 3) terrain.fillRect(px, py, size, 3);
        else if (type === 4) terrain.fillRect(px+5, py+5, 10, 10);
        else terrain.fillRect(px, py, size, size);
      }
      terrain.strokeStyle = "#9eacbc";
      terrain.lineWidth = 2;
      if (vertical.charCodeAt(i)) line(terrain, px+10, py, px+10, py+size);
      if (horizontal.charCodeAt(i)) line(terrain, px, py+10, px+size, py+10);
    }
  }
  const [gx, gy] = selected.case.goal;
  terrain.strokeStyle = "#79dba7";
  terrain.lineWidth = 2;
  terrain.strokeRect(gx*size+1, mapY((gy+1)*size)+1, size-2, size-2);
  render();
}

function line(context, ax, ay, bx, by) {
  context.beginPath();
  context.moveTo(ax, ay);
  context.lineTo(bx, by);
  context.stroke();
}

function track(frames, end, chunk, opacity, color=colors[chunk]) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.globalAlpha = opacity;
  ctx.lineWidth = 2;
  let continuing = false;
  for (let i = 0; i <= end; i++) {
    const frame = frames[i];
    if (!frame.chunks || frame.shortcut) {
      continuing = false;
      continue;
    }
    const [x, y] = frame.chunks[chunk];
    if (continuing) ctx.lineTo(x, mapY(y));
    else ctx.moveTo(x, mapY(y));
    continuing = true;
  }
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function render() {
  const i = Number(seek.value), maximum = Number(seek.max);
  seek.disabled = !selected;
  play.disabled = !selected || !maximum;
  back.disabled = !selected || i === 0;
  next.disabled = !selected || i === maximum;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const bars = get("keys").getContext("2d");
  bars.clearRect(0,0,1100,62);
  ctx.drawImage(ground, 0, 0);
  for (const id of ["tick", "input", "state", "chunks","control"]) get(id).textContent = "";
  if (!selected) return;
  const frames = selected.frames, frame = frames[i];
  const width = 1030/frames.length;
  bars.font="13px system-ui";
  ["jump","grab","throw_item"].forEach((key,row)=>{
    bars.fillStyle="#c7d4e3";
    bars.fillText(["跳跃","拾取","投掷"][row],10,16+20*row);
    bars.fillStyle=["#ffcc78","#8e9dff","#79dba7"][row];
    frames.forEach((f,j)=>{if(f.input?.[key]) bars.fillRect(60+j*width,4+20*row,width+.4,14)});
  });
  bars.fillStyle="#ffffff";
  bars.fillRect(60+i*width,0,2,62);
  const overlay = data.trials[get("overlay").value];
  if (overlay) {
    ctx.setLineDash([6,4]);
    track(overlay.frames,overlay.frames.length-1,0,.85,"#ffffff");
    ctx.setLineDash([]);
  }
  const ctrl = frame.control || {};
  if (ctrl.target) {
    ctx.strokeStyle="#fb79ba";
    ctx.strokeRect(ctrl.target[0]*20,mapY((ctrl.target[1]+1)*20),20,20);
  }
  const prev = frames[i-1]?.requested || {};
  const changes = ["jump","grab","throw_item"].filter(k=>!!prev[k]!==!!frame.requested?.[k])
    .map(k=>k+(frame.requested[k]?" ↓":" ↑"));
  get("control").textContent = [
    selected.failure.join(" / "),changes.join(" "),
    ctrl.skill,ctrl.reason,ctrl.target && "局部目标 "+ctrl.target,
    ctrl.soft && "软预算 "+ctrl.soft+" · 剩余 "+ctrl.remaining,
    ctrl.confidence && "动作概率 "+ctrl.confidence.toFixed(3),
    ctrl.candidates?.length && JSON.stringify(ctrl.candidates),
    frame.air!=null && "气量 "+frame.air.toFixed(3)+" · 浸没 "+frame.submersion.toFixed(2)+(frame.exhausted?" · 耗尽":""),
    frame.water!=null && frame.chunks && "头块深度 "+((frame.water-frame.chunks[0][1])/20).toFixed(2)+" 格"
  ].filter(Boolean).join("\\n");
  if (frame.water !== null && frame.water !== undefined) {
    ctx.fillStyle = "rgba(48,106,222,.22)";
    ctx.fillRect(0, mapY(frame.water), canvas.width, frame.water);
    ctx.strokeStyle = "#568bff";
    line(ctx, 0, mapY(frame.water), canvas.width, mapY(frame.water));
  }
  for (let c = 0; c < colors.length; c++) {
    track(frames, maximum, c, .25);
    track(frames, i, c, .9);
  }
  get("tick").textContent = "帧 " + i + " / " + maximum + (frame.tick == null ? "" : " · 步 " + frame.tick);
  get("input").textContent = "请求  " + keys(frame.requested) + "\\n生效  " + keys(frame.input);
  if (!frame.chunks) {
    get("state").textContent = "本帧缺少角色状态";
    return;
  }
  const [head, rear] = frame.chunks;
  ctx.strokeStyle = "#e5edf4";
  if (!frame.shortcut) {
    line(ctx, head[0], mapY(head[1]), rear[0], mapY(rear[1]));
    frame.chunks.forEach(([x, y], c) => {
      ctx.fillStyle = colors[c];
      ctx.beginPath();
      ctx.arc(x, mapY(y), 4, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  const phase = frame.decision == null ? "初始" : frame.decision < 0 ? "热身" : "决策 " + frame.decision;
  const flags = [frame.dead && "死亡", frame.shortcut && "管道中", selected.success_tick === frame.tick && "达成目标"]
    .filter(Boolean).concat(frame.events.map(e => e.type));
  get("state").textContent = [
    phase + " · 原生时钟 " + frame.game_clock,
    frame.body_mode + " / " + frame.animation,
    "蓄力 " + frame.charge + " · 可跳 " + frame.can_jump + " · 蹬墙 " + frame.can_wall_jump,
    "朝向 " + frame.facing + " · 眩晕 " + frame.stun + " · 持物 " + (frame.held.filter(Boolean).join("、") || "—"),
    ...flags,
  ].join("\\n");
  const number = n => n.toFixed(2);
  get("chunks").textContent = frame.chunks.map(([x,y,vx,vy,cx,cy], c) =>
    (c ? "后" : "头") + " · 位置 (" + number(x) + ", " + number(y) + ")" +
    "\\n     速度 (" + number(vx) + ", " + number(vy) + ") · 接触 (" + cx + ", " + cy + ")").join("\\n");
}

function keys(action) {
  if (!action) return "—";
  return [
    action.x < 0 ? "←" : action.x > 0 ? "→" : "",
    action.y < 0 ? "↓" : action.y > 0 ? "↑" : "",
    action.jump && "跳跃", action.grab && "拾取", action.throw_item && "投掷",
  ].filter(Boolean).join("　") || "无";
}

function stop() {
  clearInterval(timer);
  timer = null;
  play.textContent = "播放";
}

function step(delta) {
  seek.value = Math.max(0, Math.min(Number(seek.max), Number(seek.value) + delta));
  render();
}

play.onclick = () => {
  if (timer !== null) return stop();
  if (seek.value === seek.max) seek.value = 0;
  render();
  play.textContent = "暂停";
  timer = setInterval(() => {
    step(1);
    if (seek.value === seek.max) stop();
  }, 25);
};
back.onclick = () => { stop(); step(-1); };
next.onclick = () => { stop(); step(1); };
seek.oninput = () => { stop(); render(); };
group.onchange = result.onchange = filterTrials;
get("failure").onchange = filterTrials;
get("overlay").onchange = render;
trial.onchange = selectTrial;
layer.onchange = buildMap;
filterTrials();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="将 Phase 2 实机记录生成离线回放页面")
    parser.add_argument("folders", nargs="+", help="outputs/phase2 内的试验组名")
    parser.add_argument("--out", type=Path, default=ROOT / "review.html")
    args = parser.parse_args()
    data = load_data(args.folders)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"{args.out} · {len(data['trials'])} 条试验")


if __name__ == "__main__":
    main()
