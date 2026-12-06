// Model names and tags are untrusted Hub input: build DOM with textContent only.
const COLORS = { finetune: "#1f77b4", adapter: "#2ca02c", quantized: "#ff7f0e", merge: "#9467bd" };
const $ = (id) => document.getElementById(id);
const number = (n) => (n == null ? "unknown" : n.toLocaleString("en-US"));
const percent = (x) => (x == null ? "not in test set" : (100 * x).toFixed(1) + "%");

function element(tag, text, parent) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

function table(id, header, rows) {
  const root = $(id);
  const head = element("tr", null, root);
  header.forEach((h) => element("th", h, head));
  rows.forEach((row) => {
    const tr = element("tr", null, root);
    row.forEach((cell) => element("td", cell, tr));
  });
}

function count(items, key) {
  const result = new Map();
  items.forEach((item) => result.set(key(item), (result.get(key(item)) || 0) + 1));
  return result;
}

function plot(id, traces, layout = {}) {
  Plotly.newPlot(id, traces, { margin: { t: 20, r: 20 }, ...layout }, { responsive: true, displaylogo: false });
}

function overview(snapshot) {
  const { models, missing, caps, seeds } = snapshot;
  $("updated").textContent = new Date(snapshot.updated).toUTCString();
  $("scope").textContent = `${number(models.length)} models: ${seeds.length} seed models and a sample of their derivatives ` +
    `(up to ${caps.level1} per seed and relation; one more level below the top ${caps.expanded_per_seed} derivatives and top ${caps.expanded_per_seed} fine-tunes of each seed, ` +
    `up to ${caps.level2} per relation). This is not the whole Hub.`;
  $("missing").textContent = "Records with missing fields (kept, shown as “unknown”): " +
    `license ${missing.license}, size ${missing.params}, relation ${missing.relation}, ` +
    `downloads ${missing.downloads}, likes ${missing.likes}, creation date ${missing.created}.`;
}

function charts(snapshot) {
  const { models } = snapshot;
  const totals = new Map();
  models.forEach((m) => totals.set(m.family, (totals.get(m.family) || 0) + (m.downloads || 0)));
  const sorted = [...totals].sort((a, b) => b[1] - a[1]);
  plot("downloads", [{ type: "bar", x: sorted.map((s) => s[0]), y: sorted.map((s) => s[1]) }],
    { yaxis: { title: "downloads, last 30 days" } });

  const licenses = [...count(models, (m) => m.license || "unknown")].sort((a, b) => b[1] - a[1]);
  const shown = licenses.slice(0, 12);
  const rest = licenses.slice(12).reduce((sum, l) => sum + l[1], 0);
  if (rest) shown.push(["all others", rest]);
  shown.reverse();
  plot("licenses", [{ type: "bar", orientation: "h", x: shown.map((l) => l[1]), y: shown.map((l) => l[0]) }],
    { margin: { t: 20, l: 130 }, xaxis: { title: "models" } });

  const bins = [["<1B", 1e9], ["1–3B", 3e9], ["3–10B", 1e10], ["10–30B", 3e10], ["30–100B", 1e11], ["≥100B", Infinity]];
  const sizes = count(models, (m) => (m.params == null ? "unknown" : bins.find((b) => m.params < b[1])[0]));
  const names = [...bins.map((b) => b[0]), "unknown"];
  plot("sizes", [{ type: "bar", x: names, y: names.map((n) => sizes.get(n) || 0) }],
    { xaxis: { type: "category" }, yaxis: { title: "models" } });

  const formats = [["GGUF", /gguf/], ["GPTQ", /gptq/], ["AWQ", /awq/], ["MLX", /mlx/], ["EXL2/3", /exl[23]/],
    ["bitsandbytes", /bnb|bitsandbytes/], ["ONNX", /onnx/], ["other", /./]];
  const quantized = models.filter((m) => m.relation === "quantized" && m.depth > 0);
  const formatOf = (m) => {
    const text = [m.id, ...m.tags.filter((t) => !t.startsWith("base_model:"))].join(" ").toLowerCase();
    return formats.find((f) => f[1].test(text))[0];
  };
  const families = [...new Set(quantized.map((m) => m.family))].sort();
  plot("quantization", formats.map(([format]) => {
    const per = count(quantized.filter((m) => formatOf(m) === format), (m) => m.family);
    return { type: "bar", name: format, x: families, y: families.map((f) => per.get(f) || 0) };
  }), { barmode: "stack", yaxis: { title: "sampled quantized models" } });
}

function trend(history) {
  const line = (name, y) => ({ type: "scatter", mode: "lines+markers", name, x: history.map((h) => h.date), y });
  const keys = (field) => [...new Set(history.flatMap((h) => Object.keys(h[field])))];
  const xaxis = { type: "category" };
  plot("trend-downloads", keys("downloads_by_family").map((f) => line(f, history.map((h) => h.downloads_by_family[f]))),
    { xaxis, yaxis: { title: "downloads (30 days), sampled models" } });
  plot("trend-relations", keys("derivatives_by_relation").map((r) =>
    ({ ...line(r, history.map((h) => h.derivatives_by_relation[r])), line: { color: COLORS[r] } })),
    { xaxis, yaxis: { title: "direct derivatives of seeds (Hub total)" } });
}

function explorer(snapshot) {
  const byId = new Map(snapshot.models.map((m) => [m.id, m]));
  const select = $("family");
  [...new Set(snapshot.seeds.map((s) => s.family))].forEach((f) => element("option", f, select));
  Object.entries(COLORS).concat([["seed model", "#d62728"]]).forEach(([name, color]) => {
    element("span", "● " + name, $("legend")).style.color = color;
  });

  function drawGraph() {
    const members = snapshot.models.filter((m) => m.family === select.value);
    // a third of the slots go to second-level models, so that depth stays visible
    const ranked = [...members].sort((a, b) => (b.downloads || 0) - (a.downloads || 0));
    const limit = Number($("limit").value);
    const deep = ranked.filter((m) => m.depth === 2).slice(0, Math.round(limit / 3));
    const top = [...deep, ...ranked.filter((m) => m.depth === 1).slice(0, limit - deep.length)];
    const chosen = new Set(members.filter((m) => m.depth === 0).map((m) => m.id));
    const include = (id) => {
      if (chosen.has(id) || !byId.has(id)) return;
      chosen.add(id);
      byId.get(id).parents.forEach(include);
    };
    top.forEach((m) => include(m.id));
    const nodes = [...chosen].map((id) => {
      const m = byId.get(id);
      return { data: { id, label: m.depth === 0 ? id.split("/").pop() : "", color: m.depth === 0 ? "#d62728" : COLORS[m.relation] || "#999" } };
    });
    const edges = [];
    chosen.forEach((id) => {
      const m = byId.get(id);
      if (m.depth === 0) return;
      m.parents.filter((p) => chosen.has(p)).forEach((p) =>
        edges.push({ data: { source: p, target: id, color: COLORS[m.relation] || "#999" } }));
    });
    window.cy = cytoscape({
      container: $("graph"),
      elements: [...nodes, ...edges],
      style: [
        { selector: "node", style: { "background-color": "data(color)", label: "data(label)", "font-size": 12, width: 16, height: 16 } },
        { selector: "edge", style: { width: 1, "line-color": "data(color)", "target-arrow-color": "data(color)", "target-arrow-shape": "triangle", "curve-style": "bezier", opacity: 0.6 } },
      ],
      layout: { name: "cose", animate: false, nodeRepulsion: () => 12000, randomize: false },
    });
    window.cy.on("tap", "node", (event) => {
      const m = byId.get(event.target.id());
      $("selected").textContent = `${m.id}: ${m.depth === 0 ? "seed" : m.relation || "unknown"}; ` +
        `${number(m.downloads)} downloads (last 30 days); license ${m.license || "unknown"}; parameters ${number(m.params)}.`;
    });
  }

  function drawTree() {
    const children = new Map();
    snapshot.models.filter((m) => m.depth > 0 && m.relation === "finetune").forEach((m) =>
      m.parents.forEach((p) => children.set(p, [...(children.get(p) || []), m])));
    const branch = (m, parent, seen) => {
      const li = element("li", null, parent);
      const kids = (children.get(m.id) || []).filter((k) => !seen.has(k.id))
        .sort((a, b) => (b.downloads || 0) - (a.downloads || 0));
      let label = li;
      if (kids.length) {
        const details = element("details", null, li);
        details.open = m.depth === 0;
        label = element("summary", null, details);
        const list = element("ul", null, details);
        kids.slice(0, 15).forEach((k) => branch(k, list, new Set([...seen, m.id])));
        if (kids.length > 15) element("li", `…and ${kids.length - 15} more`, list);
      }
      const link = element("a", m.id, label);
      link.href = "https://huggingface.co/" + m.id;
      label.append(` (${number(m.downloads)})` + (kids.length ? ` · ${kids.length} fine-tunes` : ""));
    };
    $("tree").replaceChildren();
    const root = element("ul", null, $("tree"));
    snapshot.models.filter((m) => m.depth === 0 && m.family === select.value).forEach((m) => branch(m, root, new Set()));
  }

  select.value = "qwen";
  select.onchange = () => { drawGraph(); drawTree(); };
  $("limit").onchange = drawGraph;
  drawGraph();
  drawTree();
}

function github(snapshot) {
  table("github", ["Family", "Repository", "Stars", "Last push", "Archived"],
    Object.entries(snapshot.github).map(([family, r]) =>
      [family, r.repo, number(r.stars), r.pushed_at.slice(0, 10), r.archived ? "yes" : "no"]));
}

function classifier(r) {
  const support = (s) => r.labels.map((l) => `${l} ${s[l]}`).join(", ");
  $("split").textContent = `Train: ${r.train.n} models from ${r.train.families.join(", ")} (${support(r.train.support)}). ` +
    `Test: ${r.test.n} models from ${r.test.families.join(", ")} (${support(r.test.support)}). ` +
    `Left out: ${r.excluded.no_label} without a label, ${r.excluded.multi_family} reached from two families.`;
  table("metrics", ["", "Accuracy", "Macro-F1", "Cohen’s κ"], [
    [`Majority class (always “${r.majority.label}”)`, percent(r.majority.accuracy), "–", "–"],
    ["Keyword rules", percent(r.baseline.accuracy), r.baseline.macro_f1.toFixed(3), r.baseline.kappa.toFixed(3)],
    ["TF-IDF + logistic regression", percent(r.model.accuracy), r.model.macro_f1.toFixed(3), r.model.kappa.toFixed(3)],
  ]);
  const m = r.mcnemar;
  const b = r.uploader_bootstrap;
  $("mcnemar").textContent = `McNemar (exact): only the model is right on ${m.model_only_correct} test models, ` +
    `only the keyword rules on ${m.baseline_only_correct}; p = ${m.p_value.toPrecision(2)} ` +
    `(this treats every model as independent). Resampling whole uploaders (${b.uploaders} in the test set) instead, ` +
    `the model’s accuracy minus the rules’ is ${(100 * b.accuracy_diff).toFixed(1)} points, 95% interval ` +
    `${(100 * b.ci95[0]).toFixed(1)} to ${(100 * b.ci95[1]).toFixed(1)}.`;
  table("recall", ["Class", "Test models", "Model", "Keyword rules"],
    r.labels.map((l) => [l, r.test.support[l], percent(r.model.recall[l]), percent(r.baseline.recall[l])]));
  plot("confusion", [{
    type: "heatmap", x: r.labels, y: r.labels, z: r.model.confusion, colorscale: "Blues", reversescale: true,
    text: r.model.confusion, texttemplate: "%{text}",
  }], { margin: { t: 20, l: 90 }, xaxis: { title: "predicted" }, yaxis: { title: "Hub label", autorange: "reversed" } });
  table("by-family", ["Family", "Test models", "Model", "Keyword rules"],
    Object.entries(r.accuracy_by_test_family).map(([f, v]) => [f, v.n, percent(v.model), percent(v.baseline)]));
  const l = r.leave_one_family_out;
  $("lofo").textContent = `Each family is held out once and the model is trained on the others. The model beats the rules in ` +
    `${l.folds_model_better} of ${l.folds_total} families; mean accuracy ${percent(l.mean_model)} vs ${percent(l.mean_baseline)}, ` +
    `mean gap ${(100 * l.mean_gap).toFixed(1)} points, standard deviation ${(100 * l.sd_gap).toFixed(1)} points.`;
  table("lofo-table", ["Held-out family", "Models", "Model", "Keyword rules"],
    Object.entries(l.folds).map(([f, v]) => [f, v.n, percent(v.model), percent(v.baseline)]));
}

async function load(name) {
  const response = await fetch(`data/${name}.json`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${name}.json: HTTP ${response.status}`);
  return response.json();
}

Promise.all(["snapshot", "history", "results"].map(load)).then(([snapshot, history, results]) => {
  overview(snapshot);
  charts(snapshot);
  trend(history);
  explorer(snapshot);
  github(snapshot);
  classifier(results);
}).catch((error) => {
  $("updated").textContent = "could not load data: " + error.message;
  throw error;
});
