/* Project 2 page. Same idea as app.js: no libraries, charts are drawn as SVG.
   The numbers come from ml_data.js, which ml/export_ml_web.py creates from outputs/ml/metrics.json. */
"use strict";

const M = window.ML_DATA;
const C = { ink: "#1f2937", muted: "#6b7280", grid: "#e5e7eb", accent: "#2563eb", light: "#93b4f5", warn: "#c2410c" };
const NS = "http://www.w3.org/2000/svg";
const $ = (sel) => document.querySelector(sel);

function el(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}
function html(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const f2 = (v) => v.toFixed(2);
const pct = (v) => Math.round(v * 100) + "%";

const tip = $("#tip");
function showTip(text, ev) {
  tip.textContent = text;
  tip.hidden = false;
  const w = tip.offsetWidth;
  tip.style.left = Math.max(8, Math.min(ev.clientX + 14, window.innerWidth - w - 8)) + "px";
  tip.style.top = Math.max(8, ev.clientY - 44) + "px";
}
const hideTip = () => { tip.hidden = true; };

function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

/* ---------- drawing frame ---------- */
function frame(box, label, height, m) {
  box.innerHTML = "";
  const w = Math.max(box.clientWidth, 280), h = height;
  const mm = Object.assign({ t: 14, r: 14, b: 44, l: 52 }, m || {});
  const svg = el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
  box.appendChild(svg);
  const g = el("g", { transform: `translate(${mm.l},${mm.t})` });
  svg.appendChild(g);
  return { svg, g, m: mm, iw: w - mm.l - mm.r, ih: h - mm.t - mm.b };
}

/* vertical y axis from 0 to a "nice" top. Returns the scale function. */
function yAxis(f, yMax, title) {
  const step = niceStep(yMax / 5);
  const top = Math.ceil(yMax / step) * step;
  const Y = (v) => f.ih - (v / top) * f.ih;
  for (let v = 0; v <= top + 1e-9; v += step) {
    f.g.appendChild(el("line", { x1: 0, x2: f.iw, y1: Y(v), y2: Y(v), stroke: v === 0 ? C.muted : C.grid }));
    f.g.appendChild(el("text", { x: -8, y: Y(v) + 4, "text-anchor": "end", fill: C.muted, "font-size": 11 }, +v.toFixed(6)));
  }
  if (title) {
    f.g.appendChild(el("text", { transform: `translate(${-f.m.l + 12},${f.ih / 2}) rotate(-90)`,
      "text-anchor": "middle", fill: C.muted, "font-size": 11 }, title));
  }
  return Y;
}

/* rounded top, flat bottom (same bar shape as the Project 1 charts) */
function barPath(x, y, w, h) {
  const r = Math.min(4, w / 2, h);
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

/* label split over two lines when long: "Logistic regression" -> ["Logistic", "regression"] */
function wrapLabel(s, max) {
  const words = s.split(" "), lines = [];
  let cur = "";
  words.forEach((w) => {
    if ((cur + " " + w).trim().length > max && cur) { lines.push(cur); cur = w; } else cur = (cur + " " + w).trim();
  });
  lines.push(cur);
  return lines;
}
function xLabel(f, cx, text, max) {
  const lines = wrapLabel(text, max || 14);
  const t = el("text", { x: cx, "text-anchor": "middle", fill: C.muted, "font-size": 11 });
  lines.forEach((ln, i) => t.appendChild(el("tspan", { x: cx, y: f.ih + 18 + i * 13 }, ln)));
  f.g.appendChild(t);
}

/* ---------- grouped bars: groups = [{label, series:[{v, color, tip, err?}]}] ---------- */
function groupedBars(box, groups, o) {
  const f = frame(box, o.label, o.height || 300, { b: 54 });
  const yMax = Math.max(...groups.flatMap((g) => g.series.map((s) => s.v + (s.err || 0))), 0.1) * 1.12;
  const Y = yAxis(f, yMax, o.yTitle);
  const band = f.iw / groups.length;
  const n = groups[0].series.length;
  const bw = Math.min((band * 0.78) / n, 44);
  groups.forEach((g, gi) => {
    const x0 = gi * band + (band - bw * n) / 2;
    g.series.forEach((s, si) => {
      const x = x0 + si * bw, y = Y(s.v), h = Math.max(f.ih - y, 0.5);
      const bar = el("path", { d: barPath(x, y, bw - 2, h), fill: s.color });
      bar.addEventListener("pointermove", (ev) => { bar.setAttribute("opacity", 0.75); showTip(s.tip, ev); });
      bar.addEventListener("pointerleave", () => { bar.removeAttribute("opacity"); hideTip(); });
      f.g.appendChild(bar);
      if (s.err) {
        const cx = x + (bw - 2) / 2;
        f.g.appendChild(el("line", { x1: cx, x2: cx, y1: Y(Math.max(0, s.v - s.err)), y2: Y(s.v + s.err), stroke: C.muted, "stroke-width": 1 }));
        [s.v - s.err, s.v + s.err].forEach((v) => f.g.appendChild(el("line", { x1: cx - 3, x2: cx + 3, y1: Y(Math.max(0, v)), y2: Y(Math.max(0, v)), stroke: C.muted })));
      }
      f.g.appendChild(el("text", { x: x + (bw - 2) / 2, y: Y(s.v + (s.err || 0)) - 5, "text-anchor": "middle", fill: C.muted, "font-size": 11 }, (o.fmt || f2)(s.v)));
    });
    xLabel(f, gi * band + band / 2, g.label, Math.max(10, Math.floor(band / 8)));
  });
}

/* ---------- horizontal bars (can go below zero) ---------- */
function hBars(box, items, o) {
  // items sorted top to bottom: [{label, v, err, tip}]
  const rowH = 34;
  const narrow = box.clientWidth < 520;
  const f = frame(box, o.label, items.length * rowH + 46, { l: narrow ? 112 : 150, b: 36, r: 52 });
  const lo = Math.min(0, ...items.map((i) => i.v - (i.err || 0)));
  const hi = Math.max(...items.map((i) => i.v + (i.err || 0)), 0.01);
  const X = (v) => ((v - lo) / (hi - lo)) * f.iw;
  const step = niceStep((hi - lo) / 5);
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    f.g.appendChild(el("line", { x1: X(v), x2: X(v), y1: 0, y2: items.length * rowH, stroke: C.grid }));
    f.g.appendChild(el("text", { x: X(v), y: items.length * rowH + 16, "text-anchor": "middle", fill: C.muted, "font-size": 11 }, +v.toFixed(4)));
  }
  f.g.appendChild(el("line", { x1: X(0), x2: X(0), y1: 0, y2: items.length * rowH, stroke: C.muted }));
  f.g.appendChild(el("text", { x: f.iw / 2, y: items.length * rowH + 32, "text-anchor": "middle", fill: C.ink, "font-size": 12 }, o.xTitle));
  items.forEach((it, i) => {
    const y = i * rowH + 6, h = rowH - 12;
    const x1 = X(Math.min(0, it.v)), x2 = X(Math.max(0, it.v));
    const bar = el("rect", { x: x1, y, width: Math.max(x2 - x1, 1), height: h, rx: 3, fill: C.accent });
    bar.addEventListener("pointermove", (ev) => { bar.setAttribute("opacity", 0.75); showTip(it.tip, ev); });
    bar.addEventListener("pointerleave", () => { bar.removeAttribute("opacity"); hideTip(); });
    f.g.appendChild(bar);
    if (it.err) {
      f.g.appendChild(el("line", { x1: X(it.v - it.err), x2: X(it.v + it.err), y1: y + h / 2, y2: y + h / 2, stroke: C.muted }));
    }
    f.g.appendChild(el("text", { x: -8, y: y + h / 2 + 4, "text-anchor": "end", fill: C.ink, "font-size": narrow ? 10.5 : 12 }, it.label));
    f.g.appendChild(el("text", { x: X(Math.max(it.v + (it.err || 0), 0)) + 6, y: y + h / 2 + 4, fill: C.muted, "font-size": 11 }, it.v.toFixed(3)));
  });
}

/* ---------- vertical bars with a dashed reference line ---------- */
function refBars(box, items, ref, o) {
  const f = frame(box, o.label, o.height || 280, { b: 54 });
  const Y = yAxis(f, Math.max(...items.map((i) => i.v), ref.v, 0.1) * 1.15, o.yTitle);
  const band = f.iw / items.length, bw = Math.min(band * 0.55, 80);
  f.g.appendChild(el("line", { x1: 0, x2: f.iw, y1: Y(ref.v), y2: Y(ref.v), stroke: C.warn, "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
  f.g.appendChild(el("text", { x: f.iw, y: Y(ref.v) - 6, "text-anchor": "end", fill: C.warn, "font-size": 11 }, `${ref.label}: ${f2(ref.v)}`));
  items.forEach((it, i) => {
    const x = i * band + (band - bw) / 2, y = Y(it.v);
    const bar = el("path", { d: barPath(x, y, bw, Math.max(f.ih - y, 0.5)), fill: it.color });
    bar.addEventListener("pointermove", (ev) => { bar.setAttribute("opacity", 0.75); showTip(it.tip, ev); });
    bar.addEventListener("pointerleave", () => { bar.removeAttribute("opacity"); hideTip(); });
    f.g.appendChild(bar);
    f.g.appendChild(el("text", { x: x + bw / 2, y: y - 5, "text-anchor": "middle", fill: C.muted, "font-size": 11 }, f2(it.v)));
    xLabel(f, x + bw / 2, it.label, 18);
  });
}

/* ---------- small helpers for tables ---------- */
function fillTable(t, header, rows, bestRow) {
  t.innerHTML = "";
  const hr = html("tr");
  header.forEach((h) => hr.appendChild(html("th", "", h)));
  t.appendChild(hr);
  rows.forEach((r, i) => {
    const tr = html("tr", i === bestRow ? "best" : "");
    r.forEach((v) => tr.appendChild(html("td", "", String(v))));
    t.appendChild(tr);
  });
}
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));

/* ---------- sections ---------- */
function bestModel() { return M.models.find((m) => m.name === M.best); }
function baseline() { return M.models[0]; }

function renderKpis() {
  const b = bestModel(), base = baseline();
  const cards = [
    ["Best model", b.name, "", `Chosen by cross-validation (macro F1 ${f2(b.cv_macro_f1)})`],
    ["Test accuracy", pct(b.accuracy), "", `Baseline (most common class): ${pct(base.accuracy)}`],
    ["Test macro F1", f2(b.macro_f1), "", `Baseline: ${f2(base.macro_f1)}`],
    ["Training / test hours", `${M.data.train_rows.toLocaleString()} / ${M.data.test_rows.toLocaleString()}`, "", `Test = newest ${M.data.test_start} to ${M.data.test_end}`],
  ];
  const box = $("#kpis");
  cards.forEach(([label, value, unit, hint]) => {
    const c = html("div", "kpi");
    c.appendChild(html("div", "label", label));
    c.appendChild(html("div", "value", String(value)));
    c.appendChild(html("div", "hint", hint));
    box.appendChild(c);
  });
  const v = box.querySelectorAll(".value")[0];
  v.style.fontSize = "1.25rem";
}

function renderClasses() {
  fillTable($("#t-classes"), ["Class", "PM2.5 (µg/m³)", "EPA categories", "Training hours", "Test hours"],
    M.classes.map((c) => [c.name, c.range, c.epa, `${c.train.toLocaleString()} (${c.train_pct}%)`, `${c.test.toLocaleString()} (${c.test_pct}%)`]));
  const groups = M.classes.map((c) => ({
    label: c.name,
    series: [
      { v: c.train_pct, color: C.light, tip: `${c.name}\nTraining: ${c.train.toLocaleString()} hours (${c.train_pct}%)` },
      { v: c.test_pct, color: C.accent, tip: `${c.name}\nTest: ${c.test.toLocaleString()} hours (${c.test_pct}%)` },
    ],
  }));
  groupedBars($("#c-classes"), groups, { label: "Share of hours in each severity class, training vs test", yTitle: "Share of hours (%)", height: 280, fmt: (v) => Math.round(v) + "%" });
}

function renderModels() {
  const groups = M.models.map((m) => ({
    label: m.name,
    series: [
      { v: Math.max(m.cv_macro_f1, 0), err: m.cv_std, color: C.light, tip: `${m.name}\nCross-validation macro F1: ${f2(m.cv_macro_f1)} ± ${f2(m.cv_std)}` },
      { v: m.macro_f1, color: C.accent, tip: `${m.name}\nTest macro F1: ${f2(m.macro_f1)}\nTest accuracy: ${pct(m.accuracy)}` },
    ],
  }));
  groupedBars($("#c-models"), groups, { label: "Macro F1 per model", yTitle: "Macro F1", height: 300 });
  const bi = M.models.findIndex((m) => m.name === M.best);
  fillTable($("#t-models"), ["Model", "Search", "CV macro F1", "Test accuracy", "Test macro F1", "Chosen settings"],
    M.models.map((m) => [m.name, m.search === "none" ? "none" : m.search, `${f2(m.cv_macro_f1)} ± ${f2(m.cv_std)}`, pct(m.accuracy), f2(m.macro_f1),
      Object.keys(m.best_params).length ? Object.entries(m.best_params).map(([k, v]) => `${k}=${v}`).join(", ") : "-"]), bi);
}

function renderConfusion() {
  const t = $("#t-cm");
  t.innerHTML = "";
  const head = html("tr");
  head.appendChild(html("th"));
  M.classes.forEach((c) => head.appendChild(html("th", "", "Pred: " + c.name)));
  t.appendChild(head);
  const blue = [37, 99, 235], pale = [243, 244, 246];
  M.confusion.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    const tr = html("tr");
    tr.appendChild(html("th", "row", "Actual: " + M.classes[i].name));
    row.forEach((n) => {
      const share = tot ? n / tot : 0;
      const td = html("td");
      td.style.background = "rgb(" + mix(pale, blue, share).join(",") + ")";
      td.style.color = share > 0.55 ? "#fff" : C.ink;
      td.appendChild(html("b", "", n.toLocaleString()));
      td.appendChild(document.createTextNode(Math.round(share * 100) + "%"));
      tr.appendChild(td);
    });
    t.appendChild(tr);
  });
  fillTable($("#t-perclass"), ["Class", "Precision", "Recall", "F1", "Test hours"],
    M.per_class.map((p) => [p.class, f2(p.precision), f2(p.recall), f2(p.f1), p.support.toLocaleString()]));
}

function renderCharts() {
  renderClasses();
  renderModels();
  const perm = M.permutation.map((p) => ({ label: p.label, v: p.mean, err: p.std,
    tip: `${p.label}\nMacro F1 drop when shuffled: ${p.mean.toFixed(3)} ± ${p.std.toFixed(3)}` }));
  hBars($("#c-perm"), perm, { label: "Permutation importance of each input", xTitle: "Drop in macro F1 when shuffled" });
  const last = M.feature_sets.length - 1;
  refBars($("#c-sets"), M.feature_sets.map((s, i) => ({
    label: s.name, v: s.test_macro_f1, color: i === last ? C.accent : C.light,
    tip: `${s.name}\nTest macro F1: ${f2(s.test_macro_f1)}\nTest accuracy: ${pct(s.test_accuracy)}`,
  })), { v: baseline().macro_f1, label: "Baseline" }, { label: "Test macro F1 by feature set", yTitle: "Macro F1", height: 280 });
}

function renderText() {
  const d = M.data;
  $("#subtitle").textContent = `Same Lahore dataset as Project 1 · ${d.rows.toLocaleString()} hourly records · train ${d.train_start} to ${d.train_end} · test ${d.test_start} to ${d.test_end}`;
  $("#generated").textContent = "Model results generated " + M.generated + ".";
  const ul = $("#findings");
  M.findings.forEach((f) => ul.appendChild(html("li", "", f)));

  const steps = [
    ["Read", "<code>ml/data.py</code> reads the <code>air_weather</code> table from the SQLite database that Project 1 created. Nothing is downloaded again."],
    ["Label", "PM2.5 is turned into 4 severity classes with the US EPA breakpoints. PM2.5 and the other pollutant columns are <b>not</b> used as inputs, so the model cannot read the answer."],
    ["Split by time", `The oldest 80% of hours train the model and the newest 20% are the test set, with a ${d.gap_hours}-hour gap. No shuffling: the model must predict the future from the past.`],
    ["Features", "<code>ml/data.py</code> adds <b>recent weather</b> (wind, rain, temperature, humidity and pressure change over the previous 24-72 hours, looking only backwards), because smog builds up over days and is washed out by rain."],
    ["Pipeline", "<code>ml/features.py</code> builds one scikit-learn <code>Pipeline</code>: a <code>ColumnTransformer</code> (fill missing values, scale, log-transform rain, sine/cosine for hour and month) followed by the model."],
    ["Tune", `<code>ml/train.py</code> compares a baseline, logistic regression, random forest and gradient boosting. <code>GridSearchCV</code> and <code>RandomizedSearchCV</code> search the settings with <code>TimeSeriesSplit</code> (${M.cv.splits} folds) and class weights for rare classes.`],
    ["Evaluate", "The test set is scored once per model. We report accuracy, macro F1, a confusion matrix, per-class precision and recall and permutation importance."],
    ["Save", "The chosen pipeline is saved with <code>joblib</code>, so <code>python -m ml.predict</code> can reload it and classify any hour of the database."],
  ];
  const ol = $("#steps");
  steps.forEach(([title, body]) => {
    const li = html("li");
    li.appendChild(html("h3", "", title));
    const p = html("p");
    p.innerHTML = body;           // written by us above, not user input
    li.appendChild(p);
    ol.appendChild(li);
  });
}

/* ---------- start ---------- */
if (!M) {
  const e = $("#error");
  e.hidden = false;
  e.textContent = "ml_data.js was not found. Run  python run_ml.py  to create it, then reload this page.";
} else {
  renderKpis();
  renderText();
  renderConfusion();
  renderCharts();
  let timer;
  window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(renderCharts, 150); });
}
