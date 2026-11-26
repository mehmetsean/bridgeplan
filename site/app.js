"use strict";

const SVG = "http://www.w3.org/2000/svg";
const NAMES = {
  do_nothing: "Do nothing",
  worst_first: "Worst first",
  worst_first_menu: "Worst first, menu",
  greedy_ratio: "Greedy ratio",
  milp: "MILP",
};
const MODEL_NAMES = {
  persistence: "Persistence",
  empirical: "Empirical per gap",
  pooled: "Pooled chain",
  cohort: "Cohort chain",
};
const METRIC_NAMES = {
  accuracy: "Accuracy",
  within_one: "Within one",
  mae: "MAE",
  brier: "Brier",
  log_loss: "Log loss",
  rps: "RPS",
};
const TIMEOUT_MS = 15000;

function el(tag, text, attrs) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}

function svg(tag, attrs) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
  return node;
}

function missing(value) {
  return value === null || value === undefined || !Number.isFinite(Number(value));
}

function fixed(value, digits) {
  return missing(value) ? "n/a" : Number(value).toFixed(digits);
}

function grouped(value) {
  if (missing(value)) return "n/a";
  const text = Math.round(value).toString();
  return text.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function range(box, digits) {
  return `${fixed(box.estimate, digits)} (${fixed(box.lower, digits)} to ${fixed(box.upper, digits)})`;
}

function fill(table, head, rows, firstIsText) {
  table.replaceChildren();
  const thead = el("thead");
  const tr = el("tr");
  for (const h of head) tr.append(el("th", h, { scope: "col" }));
  thead.append(tr);
  const tbody = el("tbody");
  for (const row of rows) {
    const r = el("tr");
    row.forEach((cell, i) => {
      if (i === 0 && firstIsText !== false) r.append(el("th", cell, { scope: "row" }));
      else r.append(el("td", cell));
    });
    tbody.append(r);
  }
  table.append(thead, tbody);
}

function axisTicks(low, high, count) {
  const out = [];
  for (let i = 0; i <= count; i++) out.push(low + ((high - low) * i) / count);
  return out;
}

function frame(width, height, label, description) {
  const chart = svg("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "chart",
    role: "img",
    "aria-label": label,
  });
  chart.append(svg("title"), svg("desc"));
  chart.firstChild.textContent = label;
  chart.lastChild.textContent = description;
  return chart;
}

function text(chart, x, y, value, anchor) {
  const t = svg("text", { x, y, "text-anchor": anchor || "middle" });
  t.textContent = value;
  chart.append(t);
}

const BOX = { left: 56, right: 16, top: 12, bottom: 40, width: 640, height: 320 };

function scaler(xLow, xHigh, yLow, yHigh) {
  const w = BOX.width - BOX.left - BOX.right;
  const h = BOX.height - BOX.top - BOX.bottom;
  return {
    x: (v) => BOX.left + ((v - xLow) / (xHigh - xLow)) * w,
    y: (v) => BOX.top + h - ((v - yLow) / (yHigh - yLow)) * h,
  };
}

function axes(chart, s, xTicks, yTicks, xLabel, yLabel, digits) {
  for (const v of yTicks) {
    const y = s.y(v);
    chart.append(svg("line", { class: "grid", x1: BOX.left, x2: BOX.width - BOX.right, y1: y, y2: y }));
    text(chart, BOX.left - 6, y + 4, fixed(v, digits), "end");
  }
  for (const t of xTicks) text(chart, s.x(t.value), BOX.height - BOX.bottom + 16, t.label, "middle");
  chart.append(svg("path", { class: "axis", d: `M${BOX.left} ${BOX.top}V${BOX.height - BOX.bottom}H${BOX.width - BOX.right}` }));
  text(chart, (BOX.left + BOX.width - BOX.right) / 2, BOX.height - 6, xLabel, "middle");
  const rot = svg("text", { x: 12, y: BOX.height / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${BOX.height / 2})` });
  rot.textContent = yLabel;
  chart.append(rot);
}

function drawReliability(host, entry) {
  const chart = frame(
    BOX.width,
    BOX.height,
    `Reliability chart for origin ${entry.origin}`,
    "Mean forecast P(poor) against the observed poor share in 10 groups. The dashed line is a perfect forecast.",
  );
  const top = Math.max(0.05, ...entry.bins.map((b) => Math.max(b.mean_pred, b.mean_obs))) * 1.1;
  const s = scaler(0, top, 0, top);
  const ticks = axisTicks(0, top, 5);
  axes(chart, s, ticks.map((v) => ({ value: v, label: fixed(v, 2) })), ticks, "Mean forecast P(poor)", "Observed poor share", 2);
  chart.append(svg("line", { class: "diag", x1: s.x(0), y1: s.y(0), x2: s.x(top), y2: s.y(top) }));
  for (const b of entry.bins) {
    chart.append(svg("circle", { class: "dot", cx: s.x(b.mean_pred), cy: s.y(b.mean_obs), r: 5 }));
  }
  host.replaceChildren(chart);
}

function drawShares(host, level, years, methods) {
  const chart = frame(
    BOX.width,
    BOX.height,
    "Expected poor deck area share over 10 years",
    "One line per method. The values are in the table below.",
  );
  const all = methods.flatMap((m) => level.methods[m].share);
  let low = Math.min(...all);
  let high = Math.max(...all);
  const pad = (high - low) * 0.1 || 0.01;
  low = Math.max(0, low - pad);
  high += pad;
  const s = scaler(years[0], years[years.length - 1], low, high);
  const xTicks = years.map((y, i) => ({ value: y, label: i % 2 === 0 ? String(y) : "" }));
  axes(chart, s, xTicks, axisTicks(low, high, 5), "Plan year", "Poor deck area share", 3);
  methods.forEach((m, i) => {
    const d = level.methods[m].share.map((v, k) => `${k === 0 ? "M" : "L"}${s.x(years[k]).toFixed(1)} ${s.y(v).toFixed(1)}`).join("");
    chart.append(svg("path", { class: `line s${i}`, d, "data-method": m }));
  });
  host.replaceChildren(chart);
}

function drawLegend(list, methods) {
  list.replaceChildren();
  methods.forEach((m, i) => {
    const item = el("li");
    const mark = svg("svg", { viewBox: "0 0 40 12", "aria-hidden": "true" });
    mark.append(svg("line", { class: `line s${i}`, x1: 0, x2: 40, y1: 6, y2: 6 }));
    item.append(mark, el("span", NAMES[m]));
    list.append(item);
  });
}

function forecastTables(data) {
  const f = data.forecasts;
  const head = ["Model", "Window", ...f.metrics.map((m) => METRIC_NAMES[m])];
  const rows = [];
  for (const w of f.windows) {
    for (const model of f.models) {
      const cells = f.metrics.map((m) => range(w.models[model][m], 4));
      rows.push([MODEL_NAMES[model], `origin ${w.origin}`, ...cells]);
    }
  }
  fill(document.getElementById("scores"), head, rows, false);
  const work = f.windows.map((w) => [`origin ${w.origin}`, grouped(w.n_test), grouped(w.n_work), fixed(w.work_share, 4)]);
  fill(document.getElementById("work"), ["Window", "Test transitions", "Work-flagged", "Share"], work);
  const matrix = data.plans.matrix;
  const labels = matrix.map((_, i) => String(i));
  fill(
    document.getElementById("matrix"),
    ["From rating", ...labels.map((l) => `to ${l}`)],
    matrix.map((row, i) => [String(i), ...row.map((v) => fixed(v, 4))]),
  );
}

function reliabilityView(data) {
  const select = document.getElementById("origin");
  const entries = data.forecasts.reliability;
  for (const e of entries) select.append(el("option", String(e.origin), { value: String(e.origin) }));
  const show = () => {
    const entry = entries.find((e) => String(e.origin) === select.value) || entries[0];
    drawReliability(document.getElementById("reliability-chart"), entry);
    const rows = entry.bins.map((b, i) => [String(i + 1), grouped(b.n), fixed(b.mean_pred, 4), fixed(b.mean_obs, 4)]);
    fill(document.getElementById("reliability"), ["Group", "Starts", "Mean forecast", "Observed share"], rows);
  };
  select.addEventListener("change", show);
  show();
}

function planView(data) {
  const p = data.plans;
  const methods = ["do_nothing", "worst_first", "worst_first_menu", "greedy_ratio", "milp"];
  const select = document.getElementById("level");
  for (const l of p.levels) select.append(el("option", `${l} times the base budget`, { value: l }));
  select.value = "1";
  drawLegend(document.getElementById("legend"), methods);
  const show = () => {
    const level = p.by_level[select.value] || p.by_level[p.levels[0]];
    document.getElementById("level-line").textContent =
      `Yearly budget ${grouped(level.yearly_budget)} USD for ${grouped(p.bridges)} bridges, plan years ${p.years[0]} to ${p.years[p.years.length - 1]}.`;
    drawShares(document.getElementById("share-chart"), level, p.years, methods);
    const yearHead = p.years.map(String);
    fill(document.getElementById("share-table"), ["Method", ...yearHead], methods.map((m) => [NAMES[m], ...level.methods[m].share.map((v) => fixed(v, 4))]));
    fill(document.getElementById("spend-table"), ["Method", ...yearHead], methods.map((m) => [NAMES[m], ...level.methods[m].spend.map(grouped)]));
    fill(
      document.getElementById("avoided-table"),
      ["Method", "Avoided per dollar (95% interval)", "Avoided m2-years (95% interval)", "Treated bridges"],
      methods.map((m) => {
        const r = level.methods[m];
        return [NAMES[m], range(r.per_dollar, 4), `${grouped(r.avoided.estimate)} (${grouped(r.avoided.lower)} to ${grouped(r.avoided.upper)})`, grouped(r.treated)];
      }),
    );
    const sv = level.solver;
    fill(document.getElementById("solver-table"), ["Item", "Value"], [
      ["MILP status", sv.status],
      ["Gap", fixed(sv.gap, 5)],
      ["Ladder step that finished", sv.step],
      ["Heuristic plan", sv.heuristic ? "yes" : "no"],
      ["Objective", grouped(sv.objective)],
      ["Dual bound", grouped(sv.dual_bound)],
      ["Options before pruning", grouped(sv.options_before)],
      ["Options after pruning", grouped(sv.options_after_prune)],
    ]);
  };
  select.addEventListener("change", show);
  show();
  fill(document.getElementById("assumptions-table"), ["Name", "Value", "Note"], p.assumptions.map((a) => [a.name, a.value, a.note]));
}

async function load() {
  const status = document.getElementById("status");
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch("data.json", { signal: controller.signal });
    if (!response.ok) throw new Error(`data.json answered ${response.status}`);
    const data = await response.json();
    forecastTables(data);
    reliabilityView(data);
    planView(data);
    status.textContent = "Numbers loaded.";
  } catch (error) {
    status.textContent = `The numbers could not be loaded: ${error.message}`;
  } finally {
    clearTimeout(timer);
  }
}

load();
