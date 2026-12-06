/* Project 3 page. Same idea as model.js: no libraries, charts are drawn as SVG.
   The numbers come from dl_data.js, which dl/export_dl_web.py creates from outputs/dl/. */
"use strict";

const D = window.DL_DATA;
const C = { ink: "#1f2937", muted: "#6b7280", grid: "#e5e7eb", accent: "#2563eb", light: "#93b4f5", grey: "#d1d5db", warn: "#c2410c" };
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
const num = (v) => (v < 0.001 ? v.toExponential(1) : String(v));   // 2.4e-6, not 0.0000024

const tip = $("#tip");
function showTip(text, ev) {
  tip.textContent = text;
  tip.hidden = false;
  const w = tip.offsetWidth;
  tip.style.left = Math.max(8, Math.min(ev.clientX + 14, window.innerWidth - w - 8)) + "px";
  tip.style.top = Math.max(8, ev.clientY - 44) + "px";
}
const hideTip = () => { tip.hidden = true; };
function hover(node, text) {
  node.addEventListener("pointermove", (ev) => { node.setAttribute("opacity", 0.75); showTip(text, ev); });
  node.addEventListener("pointerleave", () => { node.removeAttribute("opacity"); hideTip(); });
}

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

/* vertical y axis between lo and hi with "nice" ticks. Returns the scale function. */
function yAxis(f, lo, hi, title, bottom) {
  const step = niceStep((hi - lo) / 5);
  const a = Math.floor(lo / step) * step, b = Math.ceil(hi / step) * step;
  const H = bottom === undefined ? f.ih : bottom;
  const Y = (v) => H - ((v - a) / (b - a)) * H;
  for (let v = a; v <= b + 1e-9; v += step) {
    f.g.appendChild(el("line", { x1: 0, x2: f.iw, y1: Y(v), y2: Y(v), stroke: Math.abs(v) < 1e-9 ? C.muted : C.grid }));
    f.g.appendChild(el("text", { x: -8, y: Y(v) + 4, "text-anchor": "end", fill: C.muted, "font-size": 11 }, +v.toFixed(6)));
  }
  if (title) {
    f.g.appendChild(el("text", { transform: `translate(${-f.m.l + 12},${H / 2}) rotate(-90)`,
      "text-anchor": "middle", fill: C.muted, "font-size": 11 }, title));
  }
  return Y;
}

/* rounded top, flat bottom (same bar shape as the other pages) */
function barPath(x, y, w, h) {
  const r = Math.min(4, w / 2, h);
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}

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

/* ---------- grouped bars: groups = [{label, series:[{v, color, tip}]}] ---------- */
function groupedBars(box, groups, o) {
  const f = frame(box, o.label, o.height || 300, { b: 54 });
  const yMax = Math.max(...groups.flatMap((g) => g.series.map((s) => s.v)), 0.1) * 1.12;
  const Y = yAxis(f, 0, yMax, o.yTitle);
  const band = f.iw / groups.length;
  const n = groups[0].series.length;
  const bw = Math.min((band * 0.8) / n, 56);
  groups.forEach((g, gi) => {
    const x0 = gi * band + (band - bw * n) / 2;
    g.series.forEach((s, si) => {
      const x = x0 + si * bw, y = Y(s.v), h = Math.max(f.ih - y, 0.5);
      const bar = el("path", { d: barPath(x, y, bw - 2, h), fill: s.color });
      hover(bar, s.tip);
      f.g.appendChild(bar);
      f.g.appendChild(el("text", { x: x + (bw - 2) / 2, y: y - 5, "text-anchor": "middle", fill: C.muted,
        "font-size": bw < 26 ? 9.5 : 11 }, f2(s.v)));
    });
    xLabel(f, gi * band + band / 2, g.label, Math.max(10, Math.floor(band / 8)));
  });
}

/* ---------- Optuna trials: finished = dots, pruned = crosses at the bottom, best-so-far line ---------- */
function trialChart(box) {
  const trials = D.trials;
  const done = trials.filter((t) => t.state === "COMPLETE");
  const f = frame(box, "Cross-validation macro F1 of every Optuna trial", 300, { b: 46 });
  const strip = 20;                                   // bottom strip for pruned trials
  const vals = done.map((t) => t.value);
  const Y = yAxis(f, Math.min(...vals) - 0.01, Math.max(...vals) + 0.01, "Cross-validation macro F1", f.ih - strip);
  const N = trials.length;
  const X = (n) => ((n + 0.5) / N) * f.iw;

  const xStep = N > 30 ? 10 : 5;
  for (let n = 0; n < N; n += xStep) {
    f.g.appendChild(el("text", { x: X(n), y: f.ih + 16, "text-anchor": "middle", fill: C.muted, "font-size": 11 }, n));
  }
  f.g.appendChild(el("line", { x1: 0, x2: f.iw, y1: f.ih, y2: f.ih, stroke: C.muted }));
  f.g.appendChild(el("text", { x: f.iw / 2, y: f.ih + 36, "text-anchor": "middle", fill: C.ink, "font-size": 12 }, "Trial number"));

  // best-so-far step line
  let best = null, d = "";
  trials.forEach((t) => {
    if (t.state === "COMPLETE" && (best === null || t.value > best)) {
      if (best !== null) d += ` H${X(t.number)} V${Y(t.value)}`;
      else d = `M${X(t.number)},${Y(t.value)}`;
      best = t.value;
    }
  });
  if (d) {
    d += ` H${X(N - 1)}`;
    f.g.appendChild(el("path", { d, fill: "none", stroke: C.warn, "stroke-width": 1.8 }));
  }

  const params = (t) => `${t.params.layers} layer${t.params.layers > 1 ? "s" : ""} × ${t.params.size}, dropout ${t.params.dropout}\nlr ${t.params.lr}, batch ${t.params.batch}`;
  trials.forEach((t) => {
    const g = el("g");
    if (t.state === "COMPLETE") {
      const isBest = t.number === D.tuning.best_trial;
      g.appendChild(el("circle", { cx: X(t.number), cy: Y(t.value), r: isBest ? 6.5 : 4.5, fill: C.accent,
        stroke: isBest ? C.ink : "none", "stroke-width": 1.5 }));
      g.appendChild(el("circle", { cx: X(t.number), cy: Y(t.value), r: 11, fill: "transparent" }));
      hover(g, `Trial ${t.number}${isBest ? " (best)" : ""}\nCV macro F1 ${f2(t.value)} (mean of ${t.folds} folds)\n${params(t)}`);
    } else {
      const cx = X(t.number), cy = f.ih - strip / 2, s = 4;
      g.appendChild(el("path", { d: `M${cx - s},${cy - s} L${cx + s},${cy + s} M${cx - s},${cy + s} L${cx + s},${cy - s}`,
        stroke: C.muted, "stroke-width": 1.8 }));
      g.appendChild(el("circle", { cx, cy, r: 10, fill: "transparent" }));
      hover(g, `Trial ${t.number}: pruned after ${t.folds} of ${D.tuning.cv_splits} folds\n${params(t)}`);
    }
    f.g.appendChild(g);
  });
}

/* ---------- tables ---------- */
function fillTable(t, header, rows) {
  t.innerHTML = "";
  const hr = html("tr");
  header.forEach((h) => hr.appendChild(html("th", "", h)));
  t.appendChild(hr);
  rows.forEach((r) => {
    const tr = html("tr");
    r.forEach((v) => tr.appendChild(html("td", "", String(v))));
    t.appendChild(tr);
  });
}
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));

/* ---------- sections ---------- */
const row = (kind) => D.comparison.find((c) => c.kind === kind);

function renderKpis() {
  const mlp = row("mlp"), p2 = row("p2"), base = row("baseline"), t = D.tuning, ml = D.mlflow;
  const cards = [
    ["Project 3 test macro F1", f2(mlp.macro_f1), "", `Project 2: ${f2(p2.macro_f1)} · Baseline: ${f2(base.macro_f1)}`],
    ["Cross-validation macro F1", f2(t.cv_macro_f1), `± ${f2(t.cv_std)}`, `Best Optuna trial, ${t.cv_splits} time-series folds`],
    ["Optuna trials", String(t.n_trials), "", `${t.n_complete} finished · ${t.n_pruned} pruned`],
    ["MLflow registered model", ml.registered_model, "",
      (ml.version ? `Version ${ml.version}` : "Registered in MLflow") + (ml.n_runs ? ` · ${ml.n_runs} runs tracked` : "")],
  ];
  const box = $("#kpis");
  cards.forEach(([label, value, small, hint], i) => {
    const c = html("div", "kpi");
    c.appendChild(html("div", "label", label));
    const v = html("div", i === 3 ? "value small" : "value", value);
    if (small) { v.appendChild(document.createTextNode(" ")); v.appendChild(html("small", "", small)); }
    c.appendChild(v);
    c.appendChild(html("div", "hint", hint));
    box.appendChild(c);
  });
}

function renderCompare() {
  const colors = { baseline: C.grey, p2: C.light, mlp: C.accent };
  const metrics = [["accuracy", "Accuracy"], ["macro_f1", "Macro F1"], ["balanced_accuracy", "Balanced accuracy"]];
  const groups = metrics.map(([k, label]) => ({
    label,
    series: D.comparison.map((c) => ({ v: c[k], color: colors[c.kind], tip: `${c.model}\nTest ${label.toLowerCase()}: ${f2(c[k])}` })),
  }));
  groupedBars($("#c-compare"), groups, { label: "Test accuracy, macro F1 and balanced accuracy for each model", yTitle: "Score on the test set", height: 300 });
}

function renderTables() {
  $("#p2-name").textContent = row("p2").model;
  fillTable($("#t-compare"), ["Model", "Test accuracy", "Test macro F1", "Test balanced accuracy"],
    D.comparison.map((c) => [c.model, pct(c.accuracy), f2(c.macro_f1), f2(c.balanced_accuracy)]));

  const t = $("#t-cm");
  t.innerHTML = "";
  const head = html("tr");
  head.appendChild(html("th"));
  // "Pred:" / "Actual:" are hidden on phones (see deep.css) so the matrix fits the screen
  const labelled = (tag, cls, prefix, text) => {
    const th = html(tag, cls);
    th.appendChild(html("span", "pfx", prefix));
    th.appendChild(document.createTextNode(text.replace("/", "/​")));   // may break after "/"
    return th;
  };
  D.classes.forEach((c) => head.appendChild(labelled("th", "", "Pred: ", c)));
  t.appendChild(head);
  const blue = [37, 99, 235], pale = [243, 244, 246];
  D.confusion.forEach((r, i) => {
    const tot = r.reduce((a, b) => a + b, 0);
    const tr = html("tr");
    tr.appendChild(labelled("th", "row", "Actual: ", D.classes[i]));
    r.forEach((n) => {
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
    D.per_class.map((p) => [p.class, f2(p.precision), f2(p.recall), f2(p.f1), p.support.toLocaleString()]));
}

function renderText() {
  const d = D.data, t = D.tuning, bp = t.best_params, ml = D.mlflow;
  $("#subtitle").textContent = `Same Lahore dataset as Projects 1 and 2 · train ${d.train_start} to ${d.train_end} · test ${d.test_start} to ${d.test_end} (same test set as Project 2)`;
  $("#generated").textContent = "Model results generated " + D.generated + ".";
  $("#optuna-note").textContent = `Each trial is one set of hyperparameters, scored by ${t.cv_splits}-fold time-series cross-validation (${t.cv_gap_hours} h gap) on the training data only. ${t.n_trials} trials: ${t.n_complete} finished, ${t.n_pruned} pruned.`;
  $("#best-params").textContent = `Best trial (${t.best_trial}): ${bp.layers} hidden layer${bp.layers > 1 ? "s" : ""} of ${bp.hidden_size} neurons, dropout ${bp.dropout}, learning rate ${num(bp.lr)}, weight decay ${num(bp.weight_decay)}, batch size ${bp.batch_size}. Fold scores in time order: ${t.fold_f1s.map(f2).join(", ")}. The final model was retrained on all training data for ${t.final_epochs} epochs.`;

  const ul = $("#findings");
  D.findings.forEach((f) => ul.appendChild(html("li", "", f)));

  const m = $("#mlflow");
  m.appendChild(html("li", "", `Experiment "${ml.experiment}"${ml.n_runs ? ` with ${ml.n_runs} tracked runs` : ""}: the Optuna study (one child run per trial) and the final model, each with its settings, scores and charts.`));
  const reg = html("li", "", `Registered model "${ml.registered_model}"${ml.version ? `, version ${ml.version}` : ""}. The prediction script (`);
  reg.appendChild(html("code", "nowrap", "python -m dl.predict"));
  reg.appendChild(document.createTextNode(") loads it from the registry."));
  m.appendChild(reg);
  const li = html("li", "", "To browse the runs on the project computer: ");
  li.appendChild(html("code", "", ml.ui_command));
  li.appendChild(document.createTextNode(", then open http://127.0.0.1:5000."));
  m.appendChild(li);
}

function renderCharts() {
  renderCompare();
  trialChart($("#c-trials"));
}

/* ---------- start ---------- */
if (!D) {
  const e = $("#error");
  e.hidden = false;
  e.textContent = "dl_data.js was not found. Run  python run_dl.py  (or  python -m dl.export_dl_web ) to create it, then reload this page.";
} else {
  renderKpis();
  renderText();
  renderTables();
  renderCharts();
  let timer;
  window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(renderCharts, 150); });
}
