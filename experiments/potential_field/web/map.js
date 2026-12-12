export const colors = {
  background: "#10202d", wall: "#293748", slope: "#4a5162", zero: "#182640", missing: "#725478",
  air: "#142936", support: "#63d0c1", vertical: "#efd080", horizontal: "#f5a873",
  pipe: "#7b9ddd", shortcut: "#ed9cfa", exit: "#d0f4fb", goal: "#ffc96d", start: "#c2ffdf",
};
const stops = [[38, 44, 85], [49, 73, 131], [37, 127, 159], [79, 181, 165], [199, 216, 140], [255, 207, 118]];
const differences = [[81, 181, 242], [23, 35, 56], [253, 176, 94]];
export const scaleLabels = {
  potential: "势值", overlay: "势值", platform: "平台影响", beam: "杆件影响",
  vertical_beam: "竖杆影响", horizontal_beam: "横杆影响", decay: "λ",
  left: "向左 k", right: "向右 k", up: "向上 k", down: "向下 k",
};
export const directions = {left: "左", right: "右", up: "上", down: "下"};
export const terrainNames = ["空气", "实体", "斜坡", "单向地板", "管口"];
export const fmt = value => value == null ? "—" : Number(value.toPrecision(4)).toString();
export const isFree = kind => kind === 0 || kind === 3 || kind === 4;
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));

function color(t, palette) {
  const p = clamp(t, 0, 1) * (palette.length - 1);
  const i = Math.min(Math.floor(p), palette.length - 2);
  return "rgb(" + palette[i].map((v, c) => Math.round(v + (palette[i + 1][c] - v) * (p - i))).join(",") + ")";
}

export function layerValues(result, layer) {
  if (!result) return null;
  if (layer === "overlay") return result.potential;
  if (layer === "beam") return result.vertical_beam.map((v, i) => v == null ? null : Math.max(v, result.horizontal_beam[i]));
  return result[layer] || result.coefficients[layer] || null;
}

export function makeScale(values, layer, log, auto) {
  let low = Infinity;
  let high = -Infinity;
  const diff = layer === "difference";
  log = log && (layer === "overlay" || layer === "potential");
  for (const list of values) {
    if (!list) continue;
    for (const v of list) {
      if (v == null || v === 0) continue;
      if (v < low) low = v;
      if (v > high) high = v;
    }
  }
  if (diff) {
    high = auto && Number.isFinite(low) ? Math.max(Math.abs(low), Math.abs(high)) : 1;
    low = -high;
  } else if (!auto || !Number.isFinite(low)) {
    low = log ? 1e-12 : 0;
    high = layer in directions ? 5 : 1;
  } else if (!log) {
    low = 0;
  }
  const min = log ? Math.log10(low) : low;
  const max = log ? Math.log10(high) : high;
  const palette = diff ? differences : stops;
  return {
    low, high, log, diff,
    ramp: "linear-gradient(90deg," + palette.map(rgb => "rgb(" + rgb + ")").join(",") + ")",
    normalize(value) {
      if (value == null || (log && value <= 0)) return null;
      return max === min ? 1 : clamp(((log ? Math.log10(value) : value) - min) / (max - min), 0, 1);
    },
    paint(value) {
      if (value == null) return colors.missing;
      if (value === 0) return colors.zero;
      return color(this.normalize(value), palette);
    },
  };
}

export function dimensions(canvas) {
  const bounds = canvas.getBoundingClientRect();
  const density = window.devicePixelRatio || 1;
  const w = Math.round(bounds.width * density);
  const h = Math.round(bounds.height * density);
  if (w <= 0 || h <= 0) return null;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(density, 0, 0, density, 0, 0);
  return {ctx, w: bounds.width, h: bounds.height, density};
}

function raster(room, values, scale, mode) {
  const canvas = document.createElement("canvas");
  canvas.width = room.width;
  canvas.height = room.height;
  const ctx = canvas.getContext("2d");
  if (mode === "overlay") ctx.fillStyle = colors.air;
  for (let y = 0; y < room.height; y++) {
    const py = room.height - 1 - y;
    for (let x = 0; x < room.width; x++) {
      const i = x + y * room.width;
      const kind = room.palette[room.indices[i]][0];
      const terrain = kind === 1 ? colors.wall : kind === 2 ? colors.slope : isFree(kind) ? colors.air : colors.missing;
      if (mode === "overlay" && !isFree(kind)) continue;
      if (mode === "base" || !isFree(kind)) ctx.fillStyle = terrain;
      else ctx.fillStyle = scale.paint(values?.[i]);
      ctx.fillRect(x, py, 1, 1);
    }
  }
  return canvas;
}

function annotations(room) {
  const paths = Object.fromEntries(["support", "vertical", "horizontal", "pipe", "exit", "missing"].map(k => [k, new Path2D()]));
  for (let y = 0; y < room.height; y++) {
    const py = room.height - 1 - y;
    for (let x = 0; x < room.width; x++) {
      const i = x + y * room.width;
      const [kind, ...flags] = room.palette[room.indices[i]];
      if (room.support[i]) {
        paths.support.moveTo(x + .04, py + .95);
        paths.support.lineTo(x + .96, py + .95);
      }
      if (kind === 3) {
        paths.support.moveTo(x + .05, py + .14);
        paths.support.lineTo(x + .95, py + .14);
      }
      if (flags.includes(1)) {
        paths.vertical.moveTo(x + .5, py);
        paths.vertical.lineTo(x + .5, py + 1);
      }
      if (flags.includes(2)) {
        paths.horizontal.moveTo(x, py + .5);
        paths.horizontal.lineTo(x + 1, py + .5);
      }
      if (flags.includes(3)) {
        paths.pipe.moveTo(x + .72, py + .5);
        paths.pipe.arc(x + .5, py + .5, .22, 0, 2 * Math.PI);
      }
      if (kind === 4) {
        paths.pipe.rect(x + .22, py + .22, .56, .56);
      }
      if (kind === 2 || !terrainNames[kind]) {
        paths.missing.moveTo(x, py + .92);
        paths.missing.lineTo(x + .92, py);
      }
    }
  }
  for (const portal of room.portals) {
    const [x, y] = portal.cell;
    const py = room.height - 1 - y;
    const path = paths[portal.kind === "exit" ? "exit" : "pipe"];
    path.rect(x + .06, py + .06, .88, .88);
    for (const [i, [px, wy]] of portal.path.entries()) {
      const py = room.height - .5 - wy;
      if (i) paths.pipe.lineTo(px + .5, py);
      else paths.pipe.moveTo(px + .5, py);
    }
  }
  return paths;
}

function isolines(room, values, scale) {
  const path = new Path2D();
  const {width, height} = room;
  const levels = [.2, .4, .6, .8].map(t => scale.log
    ? Math.exp(Math.log(scale.low) * (1 - t) + Math.log(scale.high) * t)
    : scale.low + (scale.high - scale.low) * t);
  for (let y = 0; y < height - 1; y++) {
    for (let x = 0; x < width - 1; x++) {
      const py = height - y - .5;
      const i = x + y * width;
      const corners = [[x + .5, py, values[i]], [x + 1.5, py, values[i + 1]],
        [x + 1.5, py - 1, values[i + 1 + width]], [x + .5, py - 1, values[i + width]]];
      if (corners.some(c => c[2] == null)) continue;
      for (const level of levels) {
        const points = [];
        for (let j = 0; j < 4; j++) {
          const [x0, y0, a] = corners[j];
          const [x1, y1, b] = corners[(j + 1) % 4];
          if ((a >= level) === (b >= level)) continue;
          const t = (level - a) / (b - a);
          points.push([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]);
        }
        const highCenter = corners.reduce((acc, c) => acc + c[2], 0) / 4 >= level;
        if (points.length === 4 && highCenter !== (corners[0][2] >= level)) points.push(points.shift());
        for (let j = 0; j < points.length; j += 2) {
          path.moveTo(...points[j]);
          path.lineTo(...points[j + 1]);
        }
      }
    }
  }
  return path;
}

function gradients(ctx, room, values, zoom) {
  const skip = Math.max(1, Math.ceil(19 / zoom));
  const width = room.width;
  const height = room.height;
  ctx.beginPath();
  for (let y = 1; y < height - 1; y += skip) {
    for (let x = 1; x < width - 1; x += skip) {
      const i = x + y * width;
      const m = values[i];
      if (m == null || m <= 0) continue;
      const neighbors = [values[i - 1], values[i + 1], values[i - width], values[i + width]];
      const [left, right, down, up] = neighbors.map(n => n ?? m);
      // Scale differences before normalizing, preserving direction in low-potential areas.
      const magnitude = Math.max(m, left, right, down, up);
      const dx = right / magnitude - left / magnitude;
      const dy = down / magnitude - up / magnitude;
      const length = Math.hypot(dx, dy);
      if (!length) continue;
      const a = dx / length * .36 * skip;
      const b = dy / length * .36 * skip;
      const bx = x + .5;
      const by = height - y - .5;
      const tx = bx + a;
      const ty = by + b;
      ctx.moveTo(bx, by);
      ctx.lineTo(tx, ty);
      ctx.moveTo(tx - .42 * a - .26 * b, ty - .42 * b + .26 * a);
      ctx.lineTo(tx, ty);
      ctx.lineTo(tx - .42 * a + .26 * b, ty - .42 * b - .26 * a);
    }
  }
  ctx.strokeStyle = "#f1ffffb8";
  ctx.lineWidth = 1 / zoom;
  ctx.stroke();
}

export class MapPlot {
  constructor(canvas) {
    this.canvas = canvas;
  }

  prepare(room, values, scale, layer, potential, potentialScale, contour) {
    if (this.room !== room) {
      this.room = room;
      this.base = raster(room, null, null, "base");
      this.paths = annotations(room);
    }
    this.heat = layer === "terrain" ? null : raster(room, values, scale, layer);
    this.contour = contour && potential ? isolines(room, potential, potentialScale) : null;
  }

  measure(view, baseZoom, bounds) {
    const box = bounds || this.canvas.getBoundingClientRect();
    const zoom = baseZoom * view.zoom;
    return {zoom, left: box.width / 2 - view.x * zoom, top: box.height / 2 - view.y * zoom};
  }

  cell(event, view, baseZoom) {
    const bounds = this.canvas.getBoundingClientRect();
    const {zoom, left, top} = this.measure(view, baseZoom, bounds);
    const x = Math.floor((event.clientX - bounds.left - left) / zoom);
    const y = this.room.height - 1 - Math.floor((event.clientY - bounds.top - top) / zoom);
    if (x < 0 || y < 0 || x >= this.room.width || y >= this.room.height) return null;
    return [x, y];
  }

  draw(view, baseZoom, options) {
    if (!this.room) return;
    const dim = dimensions(this.canvas);
    if (!dim) return;
    const {ctx, w, h} = dim;
    const {zoom, left, top} = this.measure(view, baseZoom, {width: w, height: h});
    ctx.fillStyle = colors.background;
    ctx.fillRect(0, 0, w, h);
    ctx.save();
    ctx.translate(left, top);
    ctx.scale(zoom, zoom);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.base, 0, 0);
    if (this.heat) {
      ctx.globalAlpha = options.opacity;
      ctx.drawImage(this.heat, 0, 0);
      ctx.globalAlpha = 1;
    }
    const annotated = options.layer !== "potential";
    for (const [name, path] of Object.entries(this.paths)) {
      if (!annotated && name !== "missing") continue;
      ctx.strokeStyle = colors[name];
      ctx.globalAlpha = name === "pipe" ? .65 : .95;
      ctx.lineWidth = Math.min(.24, (name === "support" ? 1.2 : 1.7) / zoom);
      ctx.stroke(path);
    }
    ctx.globalAlpha = 1;
    if (this.contour) {
      ctx.strokeStyle = "#effaf3bb";
      ctx.lineWidth = 1.1 / zoom;
      ctx.stroke(this.contour);
    }
    if (options.gradients && options.potential) gradients(ctx, this.room, options.potential, zoom);
    if (options.shortcuts?.length) {
      ctx.strokeStyle = colors.shortcut;
      ctx.fillStyle = colors.background;
      for (const link of options.shortcuts) {
        ctx.beginPath();
        for (const [i, [x, y]] of link.path.entries()) {
          const px = x + .5;
          const py = this.room.height - y - .5;
          if (i) ctx.lineTo(px, py);
          else ctx.moveTo(px, py);
        }
        ctx.setLineDash([]);
        ctx.lineWidth = 4 / zoom;
        ctx.strokeStyle = colors.background;
        ctx.stroke();
        ctx.strokeStyle = colors.shortcut;
        ctx.setLineDash([5 / zoom, 3 / zoom]);
        ctx.lineWidth = 2 / zoom;
        ctx.stroke();
        ctx.setLineDash([]);
        for (const [x, y] of link.endpoints) {
          ctx.beginPath();
          ctx.arc(x + .5, this.room.height - y - .5, Math.max(.39, 4 / zoom), 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
        }
      }
    }
    if (options.section) {
      const [axis, index] = options.section;
      ctx.strokeStyle = "#f5f9ff9e";
      ctx.lineWidth = 1 / zoom;
      ctx.setLineDash([4 / zoom, 4 / zoom]);
      ctx.beginPath();
      if (axis === "x") {
        const y = this.room.height - .5 - index;
        ctx.moveTo(0, y);
        ctx.lineTo(this.room.width, y);
      } else {
        ctx.moveTo(index + .5, 0);
        ctx.lineTo(index + .5, this.room.height);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const [cell, paint] of [[options.start, colors.start], [options.target, colors.goal]]) {
      if (!cell) continue;
      const px = cell[0] + .5;
      const py = this.room.height - cell[1] - .5;
      const size = Math.max(.7, 5 / zoom);
      ctx.strokeStyle = paint;
      ctx.lineWidth = 1.6 / zoom;
      ctx.beginPath();
      ctx.arc(px, py, size, 0, 2 * Math.PI);
      ctx.moveTo(px - size * 1.35, py);
      ctx.lineTo(px + size * 1.35, py);
      ctx.moveTo(px, py - size * 1.35);
      ctx.lineTo(px, py + size * 1.35);
      ctx.stroke();
    }
    ctx.restore();
  }
}
