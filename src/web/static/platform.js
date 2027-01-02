"use strict";

// The space platform tab. It recalculates as you type. Uses the helpers in app.js and `lineChart` from charts.js

const NEW_RULES = "2.1";
const OLD_RULES = "2.0";
// Colour follows the thing being shown: this design, the old rules, and the pinned design
const COLOUR = { design: "var(--s1)", old: "var(--s2)", pinned: "var(--s3)" };

const kms = (x) => `${fmt(x, 0)} km/s`;
const count = (x) => x.toLocaleString(undefined, { maximumFractionDigits: 0 });
const tonnes = (kg) => `${count(kg / 1000)} t`;

function duration(seconds) {
  if (seconds === null) return "can't get there";
  const s = Math.round(seconds);
  const parts = [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60];
  if (parts[0]) return `${parts[0]}h ${String(parts[1]).padStart(2, "0")}m`;
  return `${parts[1]}m ${String(parts[2]).padStart(2, "0")}s`;
}

function initPlatform() {
  const form = $("#form-platform");
  for (const [key, r] of Object.entries(GAME.routes)) form.route.append(el("option", { value: key }, `${r.name} (${count(r.length)} km)`));
  for (const [key, t] of Object.entries(GAME.thrusters)) form.elements.thruster_type.append(el("option", { value: key }, t.name));
  restoreForm(form);

  let timer;
  const refresh = () => {
    clearTimeout(timer);
    timer = setTimeout(updatePlatform, 150);
  };
  ["input", "change"].forEach((ev) => form.addEventListener(ev, refresh));
  form.addEventListener("submit", (e) => { e.preventDefault(); updatePlatform(); });
  $$("[data-platform]", form).forEach((b) => b.addEventListener("click", () => usePlatform(...b.dataset.platform.split(","))));
  $("#pin-platform").addEventListener("click", () => setPinned(JSON.stringify(platformDesign(form))));
  $("#unpin-platform").addEventListener("click", () => setPinned(""));
  updatePlatform();
}

function setPinned(value) {
  const form = $("#form-platform");
  form.pinned.value = value;
  form.pinned.dispatchEvent(new Event("change", { bubbles: true }));
}

function usePlatform(width, length, thrusters) {
  const form = $("#form-platform");
  form.elements.width.value = width;
  form.elements.hull_length.value = length;
  form.thrusters.value = thrusters;
  form.thrusters.dispatchEvent(new Event("change", { bubbles: true }));
}

function platformDesign(form) {
  const n = (name) => Number(form.elements[name].value);
  return {
    width: n("width"),
    length: n("hull_length"),
    thrusters: n("thrusters"),
    thruster: form.elements.thruster_type.value,
    quality: getQuality($(".quality-picker", form)),
    fill: n("fill") / 100,
  };
}

// Designs pinned before there was a choice of thruster have no type
const thrusterType = (d) => GAME.thrusters[d.thruster ?? "thruster"];
const plural = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;
const designName = (d) => `${d.width}×${d.length}, ${plural(d.thrusters, thrusterType(d).name.toLowerCase())}`;

function fillHint(type) {
  const trend = type.high.efficiency < type.low.efficiency
    ? "Running it lower is slower but uses less fuel per km."
    : "This type gets more thrust out of each unit of fuel the fuller it is.";
  return `How full the emptier of a thruster's two tanks is. ${pct(type.high.fill, 0)}${type.high.fill < 1 ? " and up" : ""} is full thrust. ${trend}`;
}

// Like `post`, but keeps the last results on screen while it waits
async function postQuietly(url, body, out) {
  try {
    const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(formatError(data));
    return () => data;
  } catch (err) {
    return () => {
      out.replaceChildren(el("h2", {}, "Results"), el("div", { class: "error-box" }, err.message.replaceAll("Value error, ", "")));
      return null;
    };
  }
}

let platformRequest = 0;

async function updatePlatform() {
  const form = $("#form-platform");
  const field = (name) => form.elements[name];
  const design = platformDesign(form);
  const pinned = field("pinned").value ? JSON.parse(field("pinned").value) : null;
  const margin = Number(field("edge_margin").value);
  const type = thrusterType(design);
  $(".thruster-icon", form).src = ICON(type.icon);
  $("#fill-hint").textContent = fillHint(type);
  const fits = Math.max(0, Math.floor((design.width - margin) / type.width));
  $("#platform-fit").textContent = `${fits} thruster${fits === 1 ? "" : "s"} fit across ${design.width} tiles with ${margin} left free.`;
  $("#unpin-platform").hidden = !pinned;
  $("#target-speed").hidden = field("mode").value !== "speed";
  $("#formulae-old").hidden = field("show_old").value !== "1";

  const out = $("#results-platform");
  const optOut = $("#results-platform-optimiser");
  const id = ++platformRequest;
  const [evaluated, optimised] = await Promise.all([
    postQuietly("/api/platform/evaluate", {
      designs: pinned ? [design, pinned] : [design],
      edge_margin: margin,
      route: field("route").value,
    }, out),
    postQuietly("/api/platform/optimise", {
      mode: field("mode").value,
      usable_tiles: Number(field("usable_tiles").value),
      target_speed: Number(field("target_speed").value),
      thruster: design.thruster,
      quality: design.quality,
      fill: design.fill,
      edge_margin: margin,
      max_width: Number(field("max_width").value),
      min_length: Number(field("min_length").value),
      max_thrusters: optionalNumber(field("max_thrusters")),
    }, optOut),
  ]);
  if (id !== platformRequest) return; // A newer request is on its way
  const data = evaluated();
  if (data) renderPlatform(data, design, pinned, field("show_old").value === "1", field("route").value, out);
  const found = optimised();
  if (found) renderOptimiser(found, field("mode").value, Number(field("target_speed").value), design, field("show_old").value === "1", optOut);
}

function renderPlatform(data, design, pinned, showOld, route, out) {
  const [d, p] = data.designs;
  const now = d.rules[NEW_RULES];
  const old = d.rules[OLD_RULES];
  const pin = p?.rules[NEW_RULES];
  const trip = now.trips[route];
  const type = thrusterType(design);
  const perKm = (t) => (t.fuel === null ? "–" : fmt(t.fuel / GAME.routes[route].length, 1));

  const card = (label, value, unit, oldText, pinText, note = "") => `
    <div class="stat-card"><div class="label">${label}</div>
      <div class="value">${value} <small>${unit}</small></div>
      ${note ? `<div class="old">${note}</div>` : ""}
      ${showOld && oldText ? `<div class="old">2.0 rules: ${oldText}</div>` : ""}
      ${pin && pinText ? `<div class="old">Pinned: ${pinText}</div>` : ""}</div>`;
  const seconds = (x) => (x === null ? "–" : `${fmt(x, 0)} s`);

  out.innerHTML = `
    <h2>${designName(design)}</h2>
    ${now.top_speed === 0 ? `<div class="error-box">This platform doesn't move: the thrust doesn't beat the fixed 0.6 GN of drag every platform has. Add thrusters or raise the fill level.</div>` : ""}
    <div class="stat-cards">
      ${card("Top speed", fmt(now.top_speed, 0), "km/s", kms(old.top_speed), pin && kms(pin.top_speed))}
      ${card("Acceleration at launch", fmt(now.launch_acceleration, 1), "km/s²", "the same", pin && fmt(pin.launch_acceleration, 1))}
      ${card("Time to 90% of top speed", now.time_to_90 === null ? "–" : fmt(now.time_to_90, 0), "s", seconds(old.time_to_90), pin && seconds(pin.time_to_90))}
      ${card("Weight", count(d.weight / 1000), "t", "", p && tonnes(p.weight), `${count(d.tiles)} tiles, ${count(d.usable_tiles)} usable`)}
      ${card("Thrust", fmt(d.thrust_mn / 1000, 1), "GN", "", p && `${fmt(p.thrust_mn / 1000, 1)} GN`, `${pct(d.efficiency, 0)} fuel efficiency`)}
      ${card("Fuel use", fmt(d.fluid_rate, 0), "/ s", "", p && `${fmt(p.fluid_rate, 0)} / s`, `${type.fuel.toLowerCase()}, and the same of ${type.oxidizer.toLowerCase()}`)}
      ${card("Trip time", duration(trip.time), "", duration(old.trips[route].time), pin && duration(pin.trips[route].time), `${perKm(trip)} fuel per km`)}
      ${card("Asteroid exposure", fmt(now.exposure, 1), "×", `${fmt(old.exposure, 1)}×`, pin && `${fmt(pin.exposure, 1)}×`, "estimate; 1× is 14 wide at 100 km/s")}
    </div>
    <p class="hint">Near a planet the game shows your speed 10 km/s lower as you leave and 10 km/s higher as you approach.</p>
    <div class="chart-grid" id="platform-charts"></div>
    <div class="section-title"><img src="${ICON("thruster_fuel")}" alt="">Trips</div>
    <div class="table-scroll"><table class="results-table">
      <thead><tr><th>Route</th><th>Time</th><th>${type.fuel}</th><th>${type.oxidizer}</th>${showOld ? "<th>Time in 2.0</th>" : ""}${pin ? "<th>Pinned time</th><th>Pinned fuel</th>" : ""}</tr></thead>
      <tbody>${Object.entries(GAME.routes).map(([key, r]) => {
        const t = now.trips[key];
        const fuel = (x) => (x === null ? "–" : fmtFlow(x));
        return `<tr class="${key === route ? "chosen" : ""}"><td>${r.name}</td><td class="num">${duration(t.time)}</td>
          <td class="num">${fuel(t.fuel)}</td><td class="num">${fuel(t.fuel)}</td>
          ${showOld ? `<td class="num">${duration(old.trips[key].time)}</td>` : ""}
          ${pin ? `<td class="num">${duration(pin.trips[key].time)}</td><td class="num">${fuel(pin.trips[key].fuel)}</td>` : ""}</tr>`;
      }).join("")}</tbody>
    </table></div>
    <p class="hint">From a standing start, with the thrusters on all the way. Filling the tanks first isn't included.</p>`;

  // One line per design, plus this design under the old rules
  const lines = (points, withOld = true) => [
    { name: "This design", color: COLOUR.design, points: points(d, NEW_RULES) },
    ...(showOld && withOld ? [{ name: "This design, 2.0 rules", color: COLOUR.old, points: points(d, OLD_RULES) }] : []),
    ...(p ? [{ name: `Pinned: ${designName(pinned)}`, color: COLOUR.pinned, points: points(p, NEW_RULES) }] : []),
  ];
  const zip = (xs, ys) => xs.map((x, i) => [x, ys[i]]);
  const moves = (x, rules) => x.rules[rules].top_speed > 0;
  const fillShown = 100 * Math.min(type.high.fill, Math.max(type.low.fill, design.fill));
  const routeName = GAME.routes[route].name;

  $("#platform-charts").append(
    lineChart({
      title: "Speed after launch", xLabel: "Seconds under thrust", yLabel: "km/s",
      series: lines((x, rules) => (moves(x, rules) ? zip(data.times, x.rules[rules].speed_curve) : [])),
      fmtX: (x) => `${fmt(x, 1)} s`, fmtY: kms,
    }),
    lineChart({
      title: "Acceleration at each speed", subtitle: "It falls to zero at top speed", xLabel: "Speed (km/s)", yLabel: "km/s²",
      series: lines((x, rules) => (moves(x, rules) ? zip(x.rules[rules].acceleration_curve.speed, x.rules[rules].acceleration_curve.acceleration) : [])),
      fmtX: kms, fmtY: (y) => `${fmt(y, 2)} km/s²`,
    }),
    lineChart({
      title: "Top speed by fill level", subtitle: type.high.fill < 1 ? `Nothing changes above ${pct(type.high.fill, 0)} full` : "", xLabel: "Thruster fill level (%)", yLabel: "km/s",
      series: lines((x) => x.throttle.map((r) => [r.fill * 100, r.top_speed]), false),
      fmtX: (x) => `${fmt(x, 0)}% full`, fmtY: kms,
      marker: { x: fillShown, label: kms(now.top_speed) },
    }),
    lineChart({
      title: "Fuel per trip by fill level", subtitle: `${routeName}; ${type.oxidizer.toLowerCase()} is the same again`, xLabel: "Thruster fill level (%)", yLabel: "Units of fuel",
      series: lines((x) => x.throttle.filter((r) => r.trip_fuel !== null).map((r) => [r.fill * 100, r.trip_fuel]), false),
      fmtX: (x) => `${fmt(x, 0)}% full`, fmtY: (y) => `${fmtFlow(y)} fuel`,
      extra: (x) => {
        const row = d.throttle.find((r) => r.fill * 100 >= x - 0.5);
        return row && row.trip_time !== null ? `This design takes ${duration(row.trip_time)}` : "";
      },
      ...(trip.fuel === null ? {} : { marker: { x: fillShown, label: fmtFlow(trip.fuel) } }),
    }),
    lineChart({
      title: "Top speed by width", subtitle: `${design.length} tiles long, with as many thrusters as fit`, xLabel: "Width (tiles)", yLabel: "km/s", snap: true,
      series: [NEW_RULES, ...(showOld ? [OLD_RULES] : [])].map((rules) => ({
        name: `${rules} rules`,
        color: rules === NEW_RULES ? COLOUR.design : COLOUR.old,
        points: data.width_sweep.map((r) => [r.width, r.top_speed[rules]]),
      })),
      fmtX: (x) => `${x} wide`, fmtY: kms,
      extra: (x) => `${data.width_sweep.find((r) => r.width === x)?.thrusters} thrusters`,
    }),
    lineChart({
      title: "Top speed by length", subtitle: `${design.width} wide with ${design.thrusters} thruster${design.thrusters === 1 ? "" : "s"}: extra length is only weight`, xLabel: "Length (tiles)", yLabel: "km/s", snap: true,
      series: [NEW_RULES, ...(showOld ? [OLD_RULES] : [])].map((rules) => ({
        name: `${rules} rules`,
        color: rules === NEW_RULES ? COLOUR.design : COLOUR.old,
        points: data.length_sweep.map((r) => [r.length, r.top_speed[rules]]),
      })),
      fmtX: (x) => `${x} long`, fmtY: kms,
      extra: (x) => tonnes(data.length_sweep.find((r) => r.length === x)?.weight),
      marker: { x: design.length, label: kms(now.top_speed) },
    }),
  );
}

function renderOptimiser(data, mode, target, design, showOld, out) {
  const { best, compact, fastest } = data;
  const use = (c) => `<button type="button" class="btn small" data-use="${c.width},${c.length},${c.thrusters}">Use</button>`;
  const summary = (label, c) => `
    <div class="stat-card"><div class="label">${label}</div>
      <div class="value">${c.width} × ${c.length} <small>${c.thrusters} thruster${c.thrusters === 1 ? "" : "s"}</small></div>
      <div class="old">${kms(c.top_speed)} · ${tonnes(c.weight)} · ${fmt(c.exposure, 1)}× asteroids</div>
      <div class="old">${count(c.usable_tiles)} usable tiles ${use(c)}</div></div>`;
  let cards;
  if (mode === "area") cards = summary("Fastest", best) + summary("Narrowest within 10% of the fastest", compact);
  else if (best) cards = summary(`Smallest that reaches ${kms(target)}`, best);
  else cards = `<div class="error-box">Nothing within these limits reaches ${kms(target)}.</div>${summary("The fastest possible", fastest)}`;

  const isBest = (c) => best && c.thrusters === best.thrusters;
  // In speed mode the chosen shape can be narrower than the fastest one with that many thrusters, so show what was chosen
  const rows = data.by_thrusters.map((c) => (isBest(c) ? best : c));
  out.innerHTML = `
    <div class="section-title"><img src="${ICON("space_platform_hub")}" alt="">Optimiser</div>
    <div class="stat-cards">${cards}</div>
    <div class="chart-grid" id="optimiser-chart"></div>
    <div class="table-scroll"><table class="results-table">
      <thead><tr><th>Thrusters</th><th>Best shape</th><th>Top speed</th><th>Weight</th><th>Usable tiles</th><th>Asteroids</th><th></th></tr></thead>
      <tbody>${rows.map((c) => `
        <tr class="${isBest(c) ? "chosen" : ""}"><td>${c.thrusters}</td><td class="num">${c.width} × ${c.length}</td>
          <td class="num">${kms(c.top_speed)}</td><td class="num">${tonnes(c.weight)}</td><td class="num">${count(c.usable_tiles)}</td>
          <td class="num">${fmt(c.exposure, 1)}×</td><td>${use(c)}</td></tr>`).join("")}</tbody>
    </table></div>
    <p class="hint">Top speed depends on thrusters and tiles, so wide and short beats narrow and long. The cost is a wider front to defend: the asteroid figure is a rough estimate from width × speed, where 1× is a 14-wide platform at 100 km/s.</p>`;
  $$("[data-use]", out).forEach((b) => b.addEventListener("click", () => usePlatform(...b.dataset.use.split(","))));

  const points = (rules) => data.by_width.map((r) => [r.width, r[rules]]);
  $("#optimiser-chart").append(lineChart({
    title: "Fastest platform at each width", subtitle: "With your build area and limits", xLabel: "Width (tiles)", yLabel: "km/s", snap: true,
    series: [
      { name: "2.1 rules", color: COLOUR.design, points: points(NEW_RULES) },
      ...(showOld ? [{ name: "2.0 rules", color: COLOUR.old, points: points(OLD_RULES) }] : []),
    ],
    fmtX: (x) => `${x} wide`, fmtY: kms,
    extra: (x) => `${data.by_width.find((r) => r.width === x)?.thrusters} thrusters in 2.1`,
    ...(mode === "speed" ? { refY: { value: target, label: `Target ${kms(target)}` } } : {}),
  }));
}
