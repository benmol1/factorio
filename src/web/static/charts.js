"use strict";

// A small SVG line chart with a crosshair, tooltip, legend and table view. Uses `el` from app.js

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text = "") {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text) node.textContent = text;
  return node;
}

// Round axis ticks that cover 0 (or min) to max
function axisTicks(min, max, count) {
  const raw = (max - min || 1) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((m) => m * mag >= raw * 0.999) * mag;
  const ticks = [];
  for (let i = Math.ceil(min / step - 1e-9); i * step <= max + step * 1e-9; i++) ticks.push(i * step || 0); // || 0 turns -0 into 0
  return { ticks, step };
}

const tickLabel = (x) => x.toLocaleString(undefined, { maximumFractionDigits: 3, notation: Math.abs(x) >= 1e4 ? "compact" : "standard" });

// Linear interpolation between a series' points. Null outside its range
function valueAt(points, x) {
  if (!points.length || x < points[0][0] - 1e-9 || x > points.at(-1)[0] + 1e-9) return null;
  const i = points.findIndex((p) => p[0] >= x - 1e-9);
  if (i <= 0) return points[0][1];
  const [[x0, y0], [x1, y1]] = [points[i - 1], points[i]];
  return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0 || 1);
}

/* Draws a chart card.
   series: [{ name, color, points: [[x, y], ...] }]   fmtX / fmtY: text for the tooltip and table
   marker: { x, series, label } puts a dot on a series   refY: { value, label } draws a dashed line
   snap: only stop the crosshair on data points         extra: (x) => text, a last line in the tooltip */
function lineChart({ title, subtitle = "", xLabel, yLabel, series, fmtX, fmtY, marker, refY, snap = false, extra }) {
  const W = 460, H = 250, L = 46, R = 14, T = 22, B = 38;
  const card = el("div", { class: "chart" });
  const heading = el("h3");
  heading.textContent = title;
  card.append(heading);
  if (subtitle) {
    const p = el("p", { class: "chart-sub" });
    p.textContent = subtitle;
    card.append(p);
  }
  series = series.filter((s) => s.points.length > 1);
  if (!series.length) {
    card.append(el("p", { class: "placeholder" }, "Not enough thrust to move, so there's nothing to plot."));
    return card;
  }

  const key = (color) => el("i", { class: "line-key", style: `background:${color}` });
  if (series.length > 1) card.append(el("div", { class: "legend" }, ...series.map((s) => el("span", {}, key(s.color), s.name))));

  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  const ys = series.flatMap((s) => s.points.map((p) => p[1]));
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const { ticks: yTicks, step } = axisTicks(0, Math.max(...ys, refY?.value ?? 0) || 1, 4);
  let yMax = yTicks.at(-1);
  if (yMax < Math.max(...ys, refY?.value ?? 0) - 1e-9) yTicks.push((yMax += step));
  const px = (x) => L + ((x - xMin) / (xMax - xMin || 1)) * (W - L - R);
  const py = (y) => H - B - (y / yMax) * (H - T - B);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": `${title}. Use the arrow keys to read values.` });
  for (const t of yTicks) {
    svg.append(svgEl("line", { class: "grid-line", x1: L, x2: W - R, y1: py(t), y2: py(t) }));
    svg.append(svgEl("text", { x: L - 6, y: py(t) + 4, "text-anchor": "end" }, tickLabel(t)));
  }
  for (const t of axisTicks(xMin, xMax, 6).ticks) svg.append(svgEl("text", { x: px(t), y: H - B + 16, "text-anchor": "middle" }, tickLabel(t)));
  svg.append(svgEl("text", { x: 4, y: 12 }, yLabel));
  svg.append(svgEl("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, xLabel));
  if (refY) {
    svg.append(svgEl("line", { class: "ref-line", x1: L, x2: W - R, y1: py(refY.value), y2: py(refY.value) }));
  }
  // First series last, so it's drawn on top
  for (const s of [...series].reverse()) {
    svg.append(svgEl("polyline", { class: "series", stroke: s.color, points: s.points.map(([x, y]) => `${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ") }));
  }
  if (refY) svg.append(svgEl("text", { class: "on-lines", x: W - R, y: py(refY.value) + 15, "text-anchor": "end" }, refY.label));
  if (marker) {
    const s = series[marker.series ?? 0];
    const y = valueAt(s.points, marker.x);
    if (y !== null) {
      svg.append(svgEl("circle", { class: "dot", cx: px(marker.x), cy: py(y), r: 5, fill: s.color }));
      const onRight = px(marker.x) > W * 0.7;
      svg.append(svgEl("text", { x: px(marker.x) + (onRight ? -9 : 9), y: py(y) + 19, class: "on-lines", "text-anchor": onRight ? "end" : "start", style: "fill:var(--text)" }, marker.label));
    }
  }

  // Crosshair and tooltip
  const cross = svgEl("g", { visibility: "hidden" });
  const line = svgEl("line", { class: "crosshair", y1: T, y2: H - B });
  const dots = series.map((s) => svgEl("circle", { class: "dot", r: 4, fill: s.color }));
  cross.append(line, ...dots);
  svg.append(cross);
  const tip = el("div", { class: "chart-tip", hidden: "" });
  const stops = [...new Set(xs)].sort((a, b) => a - b);
  let current = null;

  function show(x) {
    current = x;
    cross.setAttribute("visibility", "visible");
    line.setAttribute("x1", px(x));
    line.setAttribute("x2", px(x));
    tip.replaceChildren(el("div", {}, fmtX(x)));
    series.forEach((s, i) => {
      const y = valueAt(s.points, x);
      dots[i].setAttribute("visibility", y === null ? "hidden" : "inherit");
      if (y === null) return;
      dots[i].setAttribute("cx", px(x));
      dots[i].setAttribute("cy", py(y));
      tip.append(el("div", {}, key(s.color), el("b", {}, fmtY(y)), series.length > 1 ? s.name : ""));
    });
    const more = extra?.(x);
    if (more) tip.append(el("div", {}, more));
    tip.hidden = false;
    const scale = svg.clientWidth / W;
    const left = svg.offsetLeft + px(x) * scale;
    const flip = left + 12 + tip.offsetWidth > card.clientWidth;
    tip.style.left = `${Math.max(0, flip ? left - 12 - tip.offsetWidth : left + 12)}px`;
    tip.style.top = `${heading.offsetTop + card.querySelector("svg").getBoundingClientRect().top - heading.getBoundingClientRect().top + T * scale}px`;
  }
  function hide() {
    current = null;
    cross.setAttribute("visibility", "hidden");
    tip.hidden = true;
  }
  const nearest = (x) => stops.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a));
  const onPointer = (e) => {
    const box = svg.getBoundingClientRect();
    const x = xMin + ((((e.clientX - box.left) / box.width) * W - L) / (W - L - R)) * (xMax - xMin);
    const clamped = Math.min(xMax, Math.max(xMin, x));
    show(snap ? nearest(clamped) : clamped);
  };
  svg.addEventListener("pointermove", onPointer);
  svg.addEventListener("pointerdown", onPointer);
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (e) => {
    const dir = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!dir) return;
    e.preventDefault();
    const i = current === null ? (dir > 0 ? -1 : stops.length) : stops.indexOf(nearest(current));
    show(stops[Math.min(stops.length - 1, Math.max(0, i + dir))]);
  });
  card.append(svg, tip);

  // Table view: at most a dozen or so evenly spaced rows
  const every = Math.ceil(stops.length / 12);
  const rows = stops.filter((_, i) => i % every === 0 || i === stops.length - 1);
  const table = el("table", { class: "results-table" },
    el("thead", {}, el("tr", {}, el("th", {}, xLabel), ...series.map((s) => el("th", {}, s.name)))),
    el("tbody", {}, ...rows.map((x) => el("tr", {}, el("td", {}, fmtX(x)), ...series.map((s) => {
      const y = valueAt(s.points, x);
      return el("td", { class: "num" }, y === null ? "–" : fmtY(y));
    })))));
  card.append(el("details", {}, el("summary", {}, "Show as table"), el("div", { class: "table-scroll" }, table)));
  return card;
}
