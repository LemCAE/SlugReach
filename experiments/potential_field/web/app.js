import {MapPlot, dimensions, directions, fmt, isFree, layerValues, makeScale, scaleLabels, terrainNames} from "./map.js";

const $ = id => document.getElementById(id);
const plots = ["map-a", "map-b", "map-diff"].map(id => new MapPlot($(id)));
const names = ["A", "B"];
const hints = {exit: "房间出口", den: "巢穴", npc: "NPC 通道", transport: "区域交通",
  normal: "内部快捷管道", dead: "未识别终点", shortcut: "快捷管道"};
const shortcutStatus = {
  unconfirmed_direction: "回程未确认", ambiguous_path: "管道路径有歧义",
  ambiguous_opening: "出入口开口未确认", world_entrance: "关联跨房间出口",
};
let catalogue, room, target, start, configs, solved;
let edited = 0;
let request = 0;
let roomRequest = 0;
let loadingRoom = false;
let hoverCell = null;
let pointer = null;
const view = {x: 0, y: 0, zoom: 1};
const optionControls = [...$("mechanisms").querySelectorAll("input")];
const parameterControls = {};
const groups = {
  "扩散": ["decay", "horizontal", "vertical", "gravity_bias", "tolerance"],
  "平台": ["platform_gain", "platform_retention", "platform_width", "platform_height"],
  "杆件": ["beam_gain", "beam_retention", "beam_width", "beam_height"],
  "距离基准": ["distance_scale", "weight_x", "weight_y"],
};

async function api(url, payload) {
  const config = payload ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)} : {};
  const response = await fetch(url, config);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function choices(id, items, value) {
  const select = $(id);
  select.replaceChildren(...items.map(([key, label]) => new Option(label, key)));
  if (items.some(([key]) => key === value)) select.value = value;
}

function status(message, error = false) {
  $("solve-status").textContent = message;
  $("solve-status").classList.toggle("error", error);
}

function preset(key) {
  return {
    options: {preset: key, ...catalogue.presets[key].options},
    parameters: Object.fromEntries(Object.entries(catalogue.parameters).map(([name, spec]) => [name, spec.default])),
  };
}

function editConfig() {
  const config = configs[edited];
  $("tab-a").ariaPressed = String(edited === 0);
  $("tab-b").ariaPressed = String(edited === 1);
  $("preset").value = config.options.preset;
  $("mechanisms").disabled = config.options.preset < "D3";
  for (const input of optionControls) input.checked = config.options[input.name];
  for (const [name, input] of Object.entries(parameterControls)) {
    input.value = config.parameters[name];
    input.disabled = config.options.preset < "D3"
      ? !groups["距离基准"].includes(name) || (name !== "distance_scale" && config.options.preset !== "D1")
      : groups["距离基准"].includes(name);
  }
}

function buildControls() {
  choices("preset", Object.entries(catalogue.presets).map(([k, entry]) => [k, k + "  " + entry.label]));
  for (const [group, keys] of Object.entries(groups)) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = group;
    details.append(summary);
    details.open = group === "扩散";
    for (const key of keys) {
      const spec = catalogue.parameters[key];
      const label = document.createElement("label");
      const input = document.createElement("input");
      label.className = "parameter";
      label.textContent = spec.label;
      Object.assign(input, {type: "number", min: spec.min, max: spec.max, step: spec.step, required: true});
      label.append(input);
      details.append(label);
      parameterControls[key] = input;
      input.addEventListener("change", () => {
        if (input.reportValidity()) {
          configs[edited].parameters[key] = input.valueAsNumber;
          solve();
        } else {
          input.value = configs[edited].parameters[key];
        }
      });
    }
    $("parameters").append(details);
  }
  configs = [preset("D8"), preset("D9")];
  edited = 1;
  editConfig();
}

function refreshRegions() {
  const rooms = catalogue.rooms.filter(r => r.version === $("version").value);
  const regions = [...new Set(rooms.map(r => r.region))].sort();
  choices("region", regions.map(r => [r, r]));
  refreshRoomList(true);
}

function refreshRoomList(loadFirst) {
  const query = $("search").value.trim().toUpperCase();
  const rooms = catalogue.rooms.filter(r => r.version === $("version").value && r.region === $("region").value &&
    (r.label.toUpperCase().includes(query) || r.key.toUpperCase().includes(query)));
  const previous = $("room").value;
  const matches = rooms.map(r => [r.key, r.label]);
  const preferred = loadFirst ? (previous || ($("version").value === "lab" ? "lab/shortcut-detour" : "")) : room?.key;
  if (!loadFirst || !matches.length) matches.unshift(["", matches.length ? "选择匹配房间" : "没有匹配的房间"]);
  choices("room", matches, preferred);
  if (loadFirst && $("room").value && $("room").value !== room?.key) loadRoom();
}

function syncOutlets() {
  const exits = room.portals.filter(p => p.kind === "exit");
  const items = exits.map(p => [p.cell.join(","), p.cell.join(", ") + (p.target ? " → " + p.target : "")]);
  choices("outlet", [["", exits.length ? "选择出口" : "无已知出口"], ...items], target.join(","));
  $("outlet").disabled = !exits.length;
  $("target-label").textContent = "目标 (" + target.join(", ") + ")" + (start ? " · 起点 (" + start.join(", ") + ")" : "");
}

async function loadRoom() {
  const key = $("room").value;
  if (!key) return;
  const current = ++roomRequest;
  ++request;
  loadingRoom = true;
  $("spacing-label").hidden = key !== "lab/spacing";
  try {
    status("载入房间…");
    solved = null;
    updateDisplay();
    const params = new URLSearchParams({key, spacing: activeSpacing()});
    const next = await api("/api/room?" + params);
    if (current !== roomRequest) return;
    room = next;
    target = [...room.target];
    start = hoverCell = null;
    $("hover").textContent = "悬停查看地形和局部参数";
    $("gravity").value = room.gravity;
    $("gravity-source").textContent = room.gravity_source;
    $("room-title").textContent = room.label;
    $("room-meta").textContent = room.key + "  /  " + room.width + " × " + room.height + " 格";
    $("source-detail").textContent = JSON.stringify(room.provenance, null, 2);
    syncOutlets();
    setSection(target);
    fit();
    loadingRoom = false;
    await solve();
  } catch (error) {
    if (current !== roomRequest) return;
    loadingRoom = false;
    status(error.message, true);
  }
}

function activeSpacing() {
  return $("room").value === "lab/spacing" ? $("spacing").valueAsNumber : 10;
}

async function solve() {
  if (!room || loadingRoom || !$("gravity").reportValidity()) return;
  const current = ++request;
  solved = null;
  updateDisplay();
  status("求解中…");
  try {
    const data = await api("/api/solve", {
      key: room.key, target, gravity: $("gravity").valueAsNumber,
      spacing: room.provenance.spacing ?? 10, configs: configs.slice(0, $("compare").checked ? 2 : 1),
    });
    if (current !== request) return;
    solved = data;
    status(data.results.some(entry => entry.diagnostics.converged === false) ? "残差超出容差" : "已更新");
    updateDisplay();
  } catch (error) {
    if (current === request) status(error.message, true);
  }
}

function summary(entry) {
  if (!entry) return "";
  const d = entry.diagnostics;
  const elapsed = d.solve_ms.toFixed(1) + " ms";
  if (d.solver === "distance") return elapsed + " · 距离计算";
  return elapsed + " · 直接求解 · " + (d.converged ? "达标" : "未达标") +
    " " + d.residual.toExponential(1) + (entry.shortcut_topology.enabled ? " · 管道 " + d.shortcut_pairs : "") +
    (d.numeric_zeros ? " · 连通零值 " + d.numeric_zeros : "");
}

let display;
function updateDisplay() {
  const compare = $("compare").checked;
  const results = solved?.results || [];
  const layer = $("layer").value;
  const log = $("scale").value === "log";
  const auto = $("domain").value === "auto";
  const values = results.map(r => layerValues(r, layer));
  const potential = results.map(r => r.potential);
  const diff = compare && $("difference").checked && results.length === 2
    ? potential[0].map((a, i) => a == null || potential[1][i] == null ? null : potential[1][i] - a) : null;
  const scale = makeScale(values, layer, log, auto);
  const potentialScale = makeScale(potential, "potential", log, auto);
  const diffScale = diff ? makeScale([diff], "difference", false, auto) : null;
  const contour = $("contours").checked;
  display = {layer, scale, potential, potentialScale, diff, diffScale};
  $("maps").classList.toggle("single", !compare);
  $("panel-b").hidden = $("tab-b").hidden = !compare;
  $("panel-diff").hidden = !diff;
  $("difference").disabled = !compare;
  $("quantitative").hidden = layer === "terrain";
  $("ramp").style.background = scale.ramp;
  $("legend-min").textContent = (scaleLabels[layer] || "") + " " + fmt(scale.low);
  $("legend-max").textContent = fmt(scale.high);
  $("panel-diff").querySelector("figcaption span").textContent = diffScale
    ? "原始势值差 · " + fmt(diffScale.low) + " 至 " + fmt(diffScale.high) : "";
  $("matrix").disabled = $("image").disabled = !solved;
  for (const [i, suffix] of ["a", "b"].entries()) {
    const choice = configs?.[i]?.options.preset;
    if (choice) $("label-" + suffix).textContent = names[i] + " / " + choice + " " + catalogue.presets[choice].label;
    $("status-" + suffix).textContent = summary(results[i]);
    if (room && (i === 0 || compare)) {
      plots[i].prepare(room, values[i], scale, layer, potential[i], potentialScale, contour);
    }
  }
  if (room && diff) plots[2].prepare(room, diff, diffScale, "difference", null, null, false);
  draw();
  showCell(hoverCell);
}

function baseZoom() {
  const visible = plots.filter(plot => !plot.canvas.parentElement.hidden);
  return Math.max(.1, Math.min(...visible.map(plot => {
    const box = plot.canvas.getBoundingClientRect();
    return Math.min((box.width - 20) / room.width, (box.height - 24) / room.height);
  })));
}

function draw() {
  if (!room || !display) return;
  const base = baseZoom();
  const section = $("section").open ? [$("section-axis").value, $("section-index").valueAsNumber] : null;
  plots.forEach((plot, index) => {
    if (!plot.canvas.parentElement.hidden) plot.draw(view, base, {
      layer: index === 2 ? "difference" : display.layer,
      opacity: 1 - $("opacity").valueAsNumber, target, start, section,
      gradients: $("gradient").checked, potential: display.potential[index],
      shortcuts: solved?.results[index]?.shortcut_topology.connections,
    });
  });
  if (section) drawSection(section);
}

function fit() {
  if (!room) return;
  Object.assign(view, {x: room.width / 2, y: room.height / 2, zoom: 1});
  draw();
}

function setSection(cell) {
  if (!room) return;
  const lateral = $("section-axis").value === "x";
  $("section-index").max = (lateral ? room.height : room.width) - 1;
  $("section-index").value = (cell || target)[lateral ? 1 : 0];
}

function drawSection([axis, index]) {
  const dim = dimensions($("section-chart"));
  if (!dim) return;
  const {ctx, w, h} = dim;
  ctx.clearRect(0, 0, w, h);
  if (!solved) return;
  const {width, height} = room;
  const count = axis === "x" ? width : height;
  const x0 = 58;
  const y0 = 12;
  const dx = Math.max(.1, (w - x0 - 22) / Math.max(1, count - 1));
  const dy = h - y0 - 25;
  const scale = display.potentialScale;
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.strokeStyle = "#c3d2d9";
  ctx.fillStyle = "#365561";
  ctx.fillText(fmt(scale.high), 2, y0 + 4);
  ctx.fillText(fmt(scale.low), 2, y0 + dy);
  ctx.fillText(axis.toUpperCase() + " 0", x0, h - 4);
  ctx.fillText(String(count - 1), w - 27, h - 4);
  ctx.strokeRect(x0, y0, dx * (count - 1), dy);
  display.potential.forEach((values, group) => {
    ctx.strokeStyle = group === 0 ? "#156482" : "#a86411";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(names[group], x0 + 14 + group * 22, y0 + 14);
    ctx.beginPath();
    let previous = false;
    for (let i = 0; i < count; i++) {
      const cell = axis === "x" ? i + index * width : index + i * width;
      const normalized = scale.normalize(values[cell]);
      if (normalized == null) {
        previous = false;
        continue;
      }
      const x = x0 + i * dx;
      const y = y0 + (1 - normalized) * dy;
      if (previous) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      previous = true;
    }
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.lineWidth = 1;
  });
}

function showCell(cell) {
  hoverCell = cell;
  if (!cell || !room) {
    $("hover").textContent = "悬停查看地形和局部参数";
    return;
  }
  const [x, y] = cell;
  const i = x + y * room.width;
  const [kind, ...flags] = room.palette[room.indices[i]];
  const portal = room.portals.find(p => p.cell[0] === x && p.cell[1] === y);
  const types = [terrainNames[kind] ?? "未知地形"];
  if (room.support[i]) types.push("支撑");
  if (flags.includes(1)) types.push("竖杆");
  if (flags.includes(2)) types.push("横杆");
  if (flags.includes(3)) types.push("管道");
  if (portal) types.push((hints[portal.kind] || portal.kind) + (portal.target ? " → " + portal.target : ""));
  const data = ["(" + x + ", " + y + ")", types.join(" / "), "原始格码 " + [kind, ...flags].join(",")];
  if (portal && shortcutStatus[portal.topology_status]) data.push(shortcutStatus[portal.topology_status]);
  const connection = room.shortcuts.find(link => link.endpoints.some(([px, py]) => px === x && py === y));
  if (connection) {
    const here = connection.endpoints.findIndex(([px, py]) => px === x && py === y);
    const [px, py] = connection.endpoints[1 - here];
    data.push("双向 ⇄ (" + px + ", " + py + ") · 本侧开口 (" + connection.openings[here].join(", ") + ")");
    for (const [group, entry] of (solved?.results || []).entries()) {
      data.push(names[group] + " 端点 " + fmt(entry.potential[i]) + " ⇄ " + fmt(entry.potential[px + py * room.width]) +
        (entry.shortcut_topology.enabled ? " · 已耦合" : " · 未耦合"));
    }
  }
  for (const [group, entry] of (solved?.results || []).entries()) {
    const label = names[group] + " " + fmt(entry.potential[i]);
    if (!Object.keys(entry.coefficients).length || !isFree(kind)) {
      data.push(label);
      continue;
    }
    const k = Object.entries(entry.coefficients).map(([dir, values]) => directions[dir] + fmt(values[i])).join(" ");
    data.push(label + " · λ " + fmt(entry.decay[i]) + " · k " + k +
      " · 平台 " + fmt(entry.platform[i]) + " · 杆 " + fmt(Math.max(entry.vertical_beam[i], entry.horizontal_beam[i])));
  }
  if (display?.diff) data.push("B − A " + fmt(display.diff[i]));
  $("hover").textContent = data.join("  |  ");
}

function selectCell(cell) {
  if (!cell) return;
  const [x, y] = cell;
  if ($("click").value === "section") {
    $("section").open = true;
    setSection(cell);
    draw();
    return;
  }
  if (!isFree(room.palette[room.indices[x + y * room.width]][0])) {
    status("请选择可用格点", true);
    return;
  }
  if ($("click").value === "start") {
    start = start?.[0] === x && start?.[1] === y ? null : cell;
    syncOutlets();
    draw();
  } else if (target[0] !== x || target[1] !== y) {
    target = cell;
    syncOutlets();
    solve();
  }
}

function bindMap(plot) {
  const canvas = plot.canvas;
  canvas.addEventListener("wheel", event => {
    if (!room) return;
    event.preventDefault();
    const base = baseZoom();
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left - bounds.width / 2;
    const y = event.clientY - bounds.top - bounds.height / 2;
    const before = base * view.zoom;
    view.zoom = Math.min(32, Math.max(.2, view.zoom * Math.exp(-event.deltaY * .0015)));
    const after = base * view.zoom;
    view.x += x / before - x / after;
    view.y += y / before - y / after;
    draw();
  }, {passive: false});
  canvas.addEventListener("pointerdown", event => {
    if (!room || event.button !== 0) return;
    pointer = {id: event.pointerId, plot, x: event.clientX, y: event.clientY, vx: view.x, vy: view.y, drag: false};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    if (!room || !plot.room) return;
    const base = baseZoom();
    if (pointer?.plot === plot && event.pointerId === pointer.id) {
      const dx = event.clientX - pointer.x;
      const dy = event.clientY - pointer.y;
      pointer.drag ||= Math.hypot(dx, dy) >= 4;
      if (pointer.drag) {
        view.x = pointer.vx - dx / (base * view.zoom);
        view.y = pointer.vy - dy / (base * view.zoom);
        draw();
      }
    }
    showCell(plot.cell(event, view, base));
  });
  canvas.addEventListener("pointerup", event => {
    if (pointer?.plot !== plot || pointer.id !== event.pointerId) return;
    const drag = pointer.drag;
    pointer = null;
    if (!drag && plot.room === room) selectCell(plot.cell(event, view, baseZoom()));
  });
  canvas.addEventListener("lostpointercapture", () => { if (pointer?.plot === plot) pointer = null; });
  canvas.addEventListener("pointerleave", () => showCell(null));
}

function download(file, blob) {
  const anchor = document.createElement("a");
  anchor.href = URL.createObjectURL(blob);
  anchor.download = file;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(anchor.href), 60_000);
}
const jsonBlob = data => new Blob([JSON.stringify(data)], {type: "application/json"});
const fileName = extension => room.key.replaceAll("/", "_") + "_" + target.join("-") + "." + extension;

function exportPng() {
  if (!solved) return;
  const out = document.createElement("canvas");
  const figures = plots.filter(plot => !plot.canvas.parentElement.hidden);
  const a = figures[0].canvas;
  const b = figures[1]?.canvas;
  const diff = figures[2]?.canvas;
  const w = Math.max(a.width + (b?.width || 0), diff?.width || 0);
  const h = Math.max(a.height, b?.height || 0);
  out.width = w;
  out.height = 64 + h + (diff ? diff.height + 28 : 0) + 61;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#142637";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.fillStyle = "#f0f8f9";
  ctx.font = "15px Segoe UI, sans-serif";
  ctx.fillText(room.key + "   " + $("target-label").textContent, 12, 21);
  ctx.fillText($("label-a").textContent, 12, 51, a.width - 20);
  ctx.drawImage(a, 0, 64);
  if (b) {
    ctx.fillText($("label-b").textContent, a.width + 12, 51, b.width - 20);
    ctx.drawImage(b, a.width, 64);
  }
  let legendY = h + 69;
  if (diff) {
    ctx.fillText("B − A  " + fmt(display.diffScale.low) + " 至 " + fmt(display.diffScale.high), 12, legendY + 13);
    ctx.drawImage(diff, 0, legendY + 21);
    legendY += diff.height + 28;
  }
  ctx.fillText(($("quantitative").hidden ? "原始地形" :
    (scaleLabels[display.layer] || "") + "  " + fmt(display.scale.low) + " 至 " +
    fmt(display.scale.high) + (display.scale.log ? "（对数）" : "")) + "  ·  重力 " + solved.gravity, 12, legendY + 16);
  if (display.layer !== "terrain") {
    const gradient = ctx.createLinearGradient(12, 0, 132, 0);
    for (let i = 0; i <= 20; i++) {
      const {low, high, log} = display.scale;
      const raw = log ? low * Math.pow(high / low, i / 20) : low + (high - low) * i / 20;
      gradient.addColorStop(i / 20, display.scale.paint(raw));
    }
    ctx.fillStyle = gradient;
    ctx.fillRect(12, legendY + 23, 120, 8);
  }
  ctx.fillStyle = "#b2c9d4";
  ctx.fillText("灰：实体  ·  深蓝：零值  ·  紫：不可用  ·  青：支撑  ·  黄：杆  ·  蓝：管道  ·  粉色虚线：零成本连接", 12, legendY + 49);
  const filename = fileName("png");
  out.toBlob(blob => { if (blob) download(filename, blob); }, "image/png");
}

async function loadPreset(file) {
  const importData = JSON.parse(await file.text());
  if (importData.schema !== 1 || !Array.isArray(importData.configs) || importData.configs.length !== 2) {
    throw new Error("需要本查看器导出的两组预设 JSON");
  }
  if (typeof importData.gravity !== "number" || importData.gravity < 0 || importData.gravity > 3) {
    throw new Error("预设重力超出范围");
  }
  const next = importData.configs.map(config => {
    if (!Object.hasOwn(catalogue.presets, config.options.preset)) throw new Error("预设算法未知");
    const checked = preset(config.options.preset);
    for (const key of Object.keys(checked.options).filter(key => key !== "preset")) {
      if (key === "shortcut" && config.options[key] === undefined) continue;
      if (typeof config.options[key] !== "boolean") throw new Error("预设机制值需要布尔值");
      checked.options[key] = config.options[key];
    }
    for (const [key, entry] of Object.entries(catalogue.parameters)) {
      const value = config.parameters[key];
      if (typeof value !== "number" || value < entry.min || value > entry.max) throw new Error(entry.label + "超出范围");
      checked.parameters[key] = value;
    }
    return checked;
  });
  configs = next;
  $("gravity").value = importData.gravity;
  editConfig();
  await solve();
}

function bind() {
  $("version").onchange = () => { $("search").value = ""; refreshRegions(); };
  $("region").onchange = () => { $("search").value = ""; refreshRoomList(true); };
  $("search").oninput = () => refreshRoomList(false);
  $("search").onkeydown = event => {
    if (event.key !== "Enter") return;
    const matching = [...$("room").options].filter(option => option.value);
    if (!$("room").value && matching.length) $("room").value = matching[0].value;
    if ($("room").value !== room?.key) loadRoom();
  };
  $("room").onchange = loadRoom;
  $("spacing").required = $("gravity").required = true;
  $("spacing").onchange = () => { if ($("spacing").reportValidity()) loadRoom(); };
  $("gravity").onchange = solve;
  $("compare").onchange = () => {
    if (!$("compare").checked) { edited = 0; editConfig(); }
    solve();
  };
  ["layer", "scale", "domain", "contours", "difference"].forEach(id => { $(id).onchange = updateDisplay; });
  $("fit").onclick = fit;
  $("gradient").onchange = draw;
  $("opacity").oninput = draw;
  $("outlet").onchange = () => {
    if (!$("outlet").value) return;
    target = $("outlet").value.split(",").map(Number);
    syncOutlets();
    solve();
  };
  $("section").ontoggle = draw;
  $("section-axis").onchange = () => { setSection(); draw(); };
  $("section-index").onchange = () => { if ($("section-index").reportValidity()) draw(); };
  $("tab-a").onclick = () => { edited = 0; editConfig(); };
  $("tab-b").onclick = () => { edited = 1; editConfig(); };
  $("preset").onchange = () => {
    const key = $("preset").value;
    configs[edited].options = {preset: key, ...catalogue.presets[key].options};
    editConfig();
    solve();
  };
  for (const input of optionControls) {
    input.onchange = () => { configs[edited].options[input.name] = input.checked; solve(); };
  }
  $("reset").onclick = () => {
    configs[edited] = preset(configs[edited].options.preset);
    editConfig();
    solve();
  };
  $("save").onclick = () => {
    if ($("gravity").reportValidity()) download("slugreach-presets.json",
      jsonBlob({schema: 1, configs, gravity: $("gravity").valueAsNumber}));
  };
  $("load").onclick = () => $("preset-file").click();
  $("preset-file").onchange = async () => {
    try {
      const [file] = $("preset-file").files;
      if (file) await loadPreset(file);
    } catch (error) {
      status(error.message, true);
    } finally {
      $("preset-file").value = "";
    }
  };
  $("matrix").onclick = () => {
    if (!solved) return;
    download(fileName("json"), jsonBlob({
      schema: 1, coordinates: {origin: "bottom_left", order: "index=y*width+x", game_units_per_tile: 20},
      room: {key: room.key, width: room.width, height: room.height, provenance: room.provenance,
        gravity_source: room.gravity_source, default_gravity: room.gravity, palette: room.palette,
        indices: room.indices, shortcuts: room.shortcuts},
      start, ...solved,
    }));
  };
  $("image").onclick = exportPng;
  for (const plot of plots) bindMap(plot);
  const watcher = new ResizeObserver(draw);
  for (const plot of plots) watcher.observe(plot.canvas);
  watcher.observe($("section-chart"));
}

try {
  catalogue = await api("/api/catalogue");
  $("source").textContent = catalogue.source_message;
  const versions = [...new Set(catalogue.rooms.map(r => r.version))];
  choices("version", versions.map(v => [v, v === "lab" ? "合成实验" : v === "white" ? "white / 白猫" : v]));
  buildControls();
  bind();
  refreshRegions();
} catch (error) {
  $("source").textContent = "初始化失败";
  status(error.message, true);
}
