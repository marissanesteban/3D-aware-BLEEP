const SVGNS = "http://www.w3.org/2000/svg";
const METHODS = ["bleep", "raw", "spatial"];

let DATA = null;
let KNN = { bleep: null, raw: null, spatial: null };
let POOLS = { bleep: null, raw: null, spatial: null };   // pre-rank pool size per query spot
let BYSEC = { bleep: null, raw: null, spatial: null };   // per-spot {E1: n, E3: n} of SELECTED
let GENE = null;
let selected = null;
let radiusPx = null;       // current radius in downsampled panel pixels (null = off)
// Dragging the radius slider fires overlapping recomputes; each run claims a
// generation number and discards its results if a newer run has started, so a
// slow early response can't overwrite the current radius's counts.
let knnGeneration = 0;

const SECTION_COLORS = ["#4584ea", "#26a878", "#c084fc", "#f59e0b", "#ef4444"];

function el(tag, attrs) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}

const VIRIDIS = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
function viridis(t) {
  t = Math.max(0, Math.min(1, t));
  const seg = t * (VIRIDIS.length - 1);
  const i = Math.floor(seg), f = seg - i;
  const a = VIRIDIS[i], b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
  return "rgb(" + Math.round(a[0]+(b[0]-a[0])*f) + "," +
    Math.round(a[1]+(b[1]-a[1])*f) + "," + Math.round(a[2]+(b[2]-a[2])*f) + ")";
}
function exprColor(v, vmin, vmax) {
  if (vmax <= vmin) return viridis(0.5);
  return viridis((v - vmin) / (vmax - vmin));
}
function setFill(node, color, r) { node.style.fill = color; if (r !== undefined) node.setAttribute("r", r); }
function clearFill(node, r) { node.style.fill = ""; if (r !== undefined) node.setAttribute("r", r); }
function fmt(x) { return (Math.round(x * 100) / 100).toFixed(2); }

// ----------------------------------------------------------------------
// Drawing
// ----------------------------------------------------------------------

// Spatial panel: viewBox = downsampled H&E pixel dims, so spots and image align 1:1.
function drawSpatial(svg, coords, dims, opts) {
  opts = opts || {};
  const W = dims[0], H = dims[1];
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  const frame = svg.closest(".frame");
  if (frame) {
    const MAXH = 260;
    frame.style.aspectRatio = W + " / " + H;
    frame.style.maxHeight = MAXH + "px";
    frame.style.maxWidth = (MAXH * W / H) + "px";
  }
  svg.innerHTML = "";
  const r = opts.r || Math.max(W, H) * 0.006;
  const spots = [];
  coords.forEach(function(c, i) {
    const dot = el("circle", { cx: c[0], cy: c[1], r: r,
      "class": opts.interactive ? "dot spot" : "dot", "data-i": i });
    if (opts.interactive) {
      dot.addEventListener("mouseenter", function() { selectSpot(i); });
      dot.addEventListener("click", function() { selectSpot(i, true); });
    }
    svg.appendChild(dot);
    spots.push(dot);
  });
  return { spots: spots, r: r };
}

// UMAP coords arrive rescaled to [0,1]; plot into a 0-100 viewBox.
function drawUmap(svg, coords, opts) {
  opts = opts || {};
  svg.innerHTML = "";
  const r = opts.r || 0.9;
  const spots = [];
  coords.forEach(function(c, i) {
    const dot = el("circle", { cx: c[0]*100, cy: (1-c[1])*100, r: r,
      "class": opts.interactive ? "dot spot" : "dot", "data-i": i });
    if (opts.interactive) {
      dot.addEventListener("mouseenter", function() { selectSpot(i); });
      dot.addEventListener("click", function() { selectSpot(i, true); });
    }
    svg.appendChild(dot);
    spots.push(dot);
  });
  return spots;
}

// Reference sections in the SHARED aligned frame.
//
// Every sub-panel uses the same world-units-per-panel-unit scale, so a radius
// drawn as a circle of the same pixel size is geometrically correct in each one.
// Sections are laid out side by side by translating each into its own column
// while preserving that common scale.
function drawRefSections(svg, bySection, sections, frame) {
  svg.innerHTML = "";
  const n = sections.length;
  const fx = frame[0], fy = frame[1], fw = frame[2], fh = frame[3];

  // Each column is the full common frame; total viewBox is n frames wide.
  const VB_W = fw * n, VB_H = fh;
  svg.setAttribute("viewBox", "0 0 " + VB_W + " " + VB_H);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

  const spotR = Math.max(fw, fh) * 0.004;
  const nodeMap = {};
  const groups = {};

  sections.forEach(function(sid, s) {
    const col = SECTION_COLORS[s % SECTION_COLORS.length];
    const info = bySection[sid];
    // translate this section's column into place; scale is untouched
    const g = el("g", { transform: "translate(" + (s * fw - fx) + "," + (-fy) + ")" });

    const label = el("text", { x: fx + fw * 0.5, y: fy + fh * 0.06,
      "text-anchor": "middle", "font-size": fh * 0.05, fill: col });
    label.textContent = sid;
    g.appendChild(label);

    info.coords.forEach(function(c, j) {
      const globalIdx = info.indices[j];
      const dot = el("circle", { cx: c[0], cy: c[1], r: spotR,
        "class": "dot", "data-ref": globalIdx });
      g.appendChild(dot);
      nodeMap[globalIdx] = dot;
    });

    // radius ring for this column, positioned per hovered spot
    const ring = el("circle", { "class": "radius-ring", r: 0,
      "stroke-width": Math.max(fw, fh) * 0.0025, visibility: "hidden" });
    g.appendChild(ring);

    svg.appendChild(g);
    groups[sid] = { g: g, ring: ring };
  });

  return { nodeMap: nodeMap, groups: groups, spotR: spotR, sections: sections };
}

const views = {};

function buildViews() {
  const qd = DATA.query.dims, qc = DATA.query.spatial;
  const qres = drawSpatial(document.getElementById("querySvg"), qc, qd, { interactive: true });
  views.querySpots = qres.spots;
  views.queryR = qres.r;
  views.truthSpots = drawSpatial(document.getElementById("truthSvg"), qc, qd, {}).spots;

  document.querySelectorAll(".panels").forEach(function(panelRow) {
    const method = panelRow.dataset.method;
    const v = {};
    v.predSpots = drawSpatial(panelRow.querySelector(".predSvg"), qc, qd, {}).spots;

    // spatial-only has no embedding space, so those two panels stay empty
    const embQ = panelRow.querySelector(".embQuery");
    const embR = panelRow.querySelector(".embRef");
    if (embQ && embR) {
      const umapKey = method === "bleep" ? "umap_bleep" : "umap_raw";
      v.qSpots = drawUmap(embQ, DATA.query[umapKey], { interactive: true, r: 0.9 });
      v.rSpots = drawUmap(embR, DATA.reference[umapKey], { r: 0.7 });
    } else {
      v.qSpots = null;
      v.rSpots = null;
    }

    v.ref = drawRefSections(panelRow.querySelector(".refSpatial"),
                            DATA.reference.by_section, DATA.reference.sections,
                            DATA.reference.common_frame);
    v.poolbar = panelRow.querySelector(".poolbar");
    views[method] = v;
  });
}

// ----------------------------------------------------------------------
// Painting
// ----------------------------------------------------------------------
function paintExpression() {
  if (!GENE) return;
  document.getElementById("truthGene").textContent = GENE.gene;
  document.getElementById("truthMin").textContent = fmt(GENE.vmin_truth);
  document.getElementById("truthMax").textContent = fmt(GENE.vmax_truth);
  GENE.truth.forEach(function(v, i) {
    setFill(views.truthSpots[i], exprColor(v, GENE.vmin_truth, GENE.vmax_truth));
  });

  const LABEL = { bleep: "Bleep", raw: "Raw", spatial: "Spatial" };
  METHODS.forEach(function(m) {
    const pred = GENE["pred_" + m];
    const vmin = GENE["vmin_" + m], vmax = GENE["vmax_" + m];
    pred.forEach(function(v, i) { setFill(views[m].predSpots[i], exprColor(v, vmin, vmax)); });
    const row = document.querySelector('.panels[data-method="' + m + '"]');
    row.querySelectorAll(".predMin").forEach(function(e) { e.textContent = fmt(vmin); });
    row.querySelectorAll(".predMax").forEach(function(e) { e.textContent = fmt(vmax); });
    const p = fmt(GENE["pcc_" + m]);
    document.getElementById("pcc" + LABEL[m]).textContent = p;
  });
}

function clearHighlights() {
  views.querySpots.forEach(function(d) { clearFill(d, views.queryR); });
  METHODS.forEach(function(m) {
    const v = views[m];
    if (v.qSpots) v.qSpots.forEach(function(d) { clearFill(d, 0.9); });
    if (v.rSpots) v.rSpots.forEach(function(d) { clearFill(d, 0.7); });
    Object.values(v.ref.nodeMap).forEach(function(d) { clearFill(d, v.ref.spotR); });
    Object.values(v.ref.groups).forEach(function(gr) { gr.ring.setAttribute("visibility", "hidden"); });
    v.poolbar.innerHTML = "";
  });
}

// Position + size the dashed radius ring on the hovered spot, in every section column.
function paintRadiusRing(method, spotIdx) {
  const v = views[method];
  const gated = (method === "spatial") || constrainOn();
  if (!gated || radiusPx === null || spotIdx === null) {
    Object.values(v.ref.groups).forEach(function(gr) { gr.ring.setAttribute("visibility", "hidden"); });
    return;
  }
  const p = DATA.query.aligned[spotIdx];
  Object.values(v.ref.groups).forEach(function(gr) {
    gr.ring.setAttribute("cx", p[0]);
    gr.ring.setAttribute("cy", p[1]);
    gr.ring.setAttribute("r", radiusPx);
    gr.ring.setAttribute("visibility", "visible");
  });
}

// Live counter: how many reference spots the radius admits, and how many survive top-k.
function paintPoolCounter(method, spotIdx) {
  const v = views[method];
  const bar = v.poolbar;
  if (spotIdx === null) { bar.innerHTML = ""; return; }

  const gated = (method === "spatial") || constrainOn();
  const selectedIdx = (KNN[method] && KNN[method][spotIdx]) || [];

  if (!gated) {
    bar.innerHTML = '<span class="used">' + selectedIdx.length +
      "</span> retrieved &middot; whole reference pool eligible";
    return;
  }

  const pool = POOLS[method] ? POOLS[method][spotIdx] : selectedIdx.length;
  const secs = (BYSEC[method] && BYSEC[method][spotIdx]) || {};
  const parts = DATA.reference.sections.map(function(sid) {
    return sid + " " + (secs[sid] || 0);
  }).join(" \u00b7 ");

  let html = '<span class="count">' + pool + "</span> in radius";
  if (method === "spatial") {
    html += " &middot; all averaged &middot; <span class=\"sec\">" + parts + "</span>";
  } else {
    html += ' &middot; <span class="used">' + selectedIdx.length +
      "</span> used (top-k) &middot; <span class=\"sec\">" + parts + "</span>";
  }
  if (pool === 0) html = '<span class="count">0</span> in radius &middot; no prediction possible';
  bar.innerHTML = html;
}

function selectSpot(i, pin) {
  selected = i;
  clearHighlights();
  setFill(views.querySpots[i], "var(--query)", views.queryR * 2.0);

  METHODS.forEach(function(method) {
    const v = views[method];
    if (v.qSpots) setFill(v.qSpots[i], "var(--query)", 1.8);

    const gated = (method === "spatial") || constrainOn();
    const neighbors = (KNN[method] && KNN[method][i]) || [];
    const chosen = new Set(neighbors);

    // Inside-radius-but-not-chosen spots get a muted fill so the difference
    // between the physical gate and the similarity rank is visible.
    if (gated && radiusPx !== null && method !== "spatial") {
      const p = DATA.query.aligned[i];
      DATA.reference.sections.forEach(function(sid) {
        const info = DATA.reference.by_section[sid];
        info.coords.forEach(function(c, j) {
          const gi = info.indices[j];
          if (chosen.has(gi)) return;
          const dx = c[0] - p[0], dy = c[1] - p[1];
          if (dx*dx + dy*dy <= radiusPx*radiusPx) {
            setFill(v.ref.nodeMap[gi], "var(--pool)", v.ref.spotR * 1.15);
          }
        });
      });
    }

    neighbors.forEach(function(refIdx) {
      if (v.rSpots && v.rSpots[refIdx]) setFill(v.rSpots[refIdx], "var(--neighbor)", 1.4);
      if (v.ref.nodeMap[refIdx]) setFill(v.ref.nodeMap[refIdx], "var(--neighbor)", v.ref.spotR * 1.7);
    });

    paintRadiusRing(method, i);
    paintPoolCounter(method, i);
  });
}

// ----------------------------------------------------------------------
// Controls / data fetching
// ----------------------------------------------------------------------
function constrainOn() {
  return document.getElementById("constrainToggle").checked;
}

function currentRadiusUm() {
  return +document.getElementById("radiusSlider").value;
}

// Convert the radius from microns into the downsampled pixel units the panels use.
function syncRadiusPx() {
  const cfg = DATA.config;
  const um = currentRadiusUm();
  radiusPx = (um / cfg.microns_per_pixel) / cfg.he_downsample;
}

function updateGatedLabels() {
  const on = constrainOn();
  const um = currentRadiusUm();
  document.querySelectorAll("[data-gated]").forEach(function(node) {
    const m = node.dataset.gated;
    if (m === "spatial") {
      node.textContent = "always radius-gated \u00b7 R = " + um + " \u00b5m";
      node.classList.add("on");
    } else if (on) {
      node.textContent = "radius-gated \u00b7 R = " + um + " \u00b5m";
      node.classList.add("on");
    } else {
      node.textContent = "unconstrained";
      node.classList.remove("on");
    }
  });
}

let geneGeneration = 0;

async function loadGene(gene) {
  const gen = ++geneGeneration;
  const k = +document.getElementById("kSlider").value;
  // Always send BOTH the radius and the toggle state. The spatial-only row is
  // gated regardless of the toggle, so withholding the radius when the toggle is
  // off would freeze its PCC at the server default while its dots kept moving.
  // The backend decides per method what to apply; the client just reports state.
  const url = "/api/gene?gene=" + encodeURIComponent(gene) +
    "&k=" + k +
    "&radius=" + currentRadiusUm() +
    "&constrain=" + (constrainOn() ? 1 : 0);
  const res = await fetch(url);
  const body = await res.json();
  if (gen !== geneGeneration) return;   // superseded by a newer gene/k/radius
  GENE = body;
  paintExpression();
}

async function recomputeKnn() {
  const gen = ++knnGeneration;
  const k = +document.getElementById("kSlider").value;
  const on = constrainOn();
  const um = currentRadiusUm();
  syncRadiusPx();

  const results = {};
  for (const method of METHODS) {
    // Same contract as loadGene: always report radius + toggle, let the backend
    // resolve what applies to each method.
    const url = "/api/knn?method=" + method +
      "&k=" + k +
      "&radius=" + um +
      "&constrain=" + (on ? 1 : 0);
    const res = await fetch(url);
    const body = await res.json();
    if (gen !== knnGeneration) return;   // a newer request superseded this one
    results[method] = body;
  }
  if (gen !== knnGeneration) return;

  METHODS.forEach(function(method) {
    KNN[method] = results[method].knn;
    POOLS[method] = results[method].pools;
    BYSEC[method] = results[method].by_section || null;
  });

  updateGatedLabels();
  if (selected !== null) selectSpot(selected, true);
  if (GENE) loadGene(GENE.gene);
}

function setupHE() {
  const toggle = document.getElementById("heToggle");
  if (!DATA.config.has_he) { toggle.disabled = true; toggle.parentElement.style.opacity = .4; return; }
  const map = { "QUERY": DATA.query.section };
  document.querySelectorAll("img.he-img").forEach(function(img) {
    const sec = map[img.dataset.he] || img.dataset.he;
    img.addEventListener("error", function() {
      console.warn("H&E image failed to load for section " + sec + " (/api/he/" + sec + ")");
    });
    img.src = "/api/he/" + sec;
  });
  toggle.addEventListener("change", function() {
    document.querySelectorAll(".viz.he-target").forEach(function(w) {
      w.classList.toggle("he-on", toggle.checked);
    });
  });
}

function wireControls() {
  const cfg = DATA.config;

  const geneSelect = document.getElementById("geneSelect");
  cfg.genes.forEach(function(g) {
    const opt = document.createElement("option");
    opt.value = g; opt.textContent = g;
    geneSelect.appendChild(opt);
  });
  geneSelect.selectedIndex = 0;
  geneSelect.addEventListener("change", function() { loadGene(geneSelect.value); });

  const kSlider = document.getElementById("kSlider");
  const kVal = document.getElementById("kVal");
  kSlider.max = cfg.max_k;
  kSlider.value = cfg.default_k;
  kVal.textContent = cfg.default_k;
  let kTimer = null;
  kSlider.addEventListener("input", function() {
    kVal.textContent = kSlider.value;
    clearTimeout(kTimer);
    kTimer = setTimeout(recomputeKnn, 150);
  });

  // radius slider, in microns
  const radiusCtl = document.getElementById("radiusCtl");
  const radiusSlider = document.getElementById("radiusSlider");
  const radiusVal = document.getElementById("radiusVal");
  radiusSlider.min = cfg.radius_min_um;
  radiusSlider.max = cfg.radius_max_um;
  radiusSlider.value = cfg.radius_default_um;

  function labelRadius() {
    const um = +radiusSlider.value;
    const mult = um / cfg.spot_spacing_um;
    radiusVal.textContent = um + " \u00b5m (" + mult.toFixed(1) + "\u00d7)";
  }
  labelRadius();

  const constrainToggle = document.getElementById("constrainToggle");
  function syncRadiusEnabled() {
    // the slider still drives the spatial-only row even when the toggle is off,
    // so it never becomes fully inert
    radiusCtl.classList.remove("disabled");
  }
  syncRadiusEnabled();

  constrainToggle.addEventListener("change", function() {
    updateGatedLabels();
    recomputeKnn();
  });

  let rTimer = null;
  radiusSlider.addEventListener("input", function() {
    labelRadius();
    syncRadiusPx();
    updateGatedLabels();
    // redraw the ring immediately so it grows/shrinks with the slider,
    // then debounce the backend recompute
    if (selected !== null) {
      METHODS.forEach(function(m) { paintRadiusRing(m, selected); });
    }
    clearTimeout(rTimer);
    rTimer = setTimeout(recomputeKnn, 160);
  });

  document.getElementById("scaleNote").innerHTML =
    "Scale: <b>" + cfg.microns_per_pixel.toFixed(4) + " &micro;m/px</b> (" +
    cfg.microns_per_pixel_source + ") &middot; median spot spacing <b>" +
    Math.round(cfg.spot_spacing_um) + " &micro;m</b> (" +
    cfg.spot_spacing_px.toFixed(1) + " px) &middot; radius shown as a multiple of that spacing.";

  return geneSelect.value;
}

async function init() {
  const res = await fetch("/api/data");
  DATA = await res.json();

  document.getElementById("subtitle").textContent =
    "query " + DATA.query.section + " \u00b7 " + DATA.query.n_spots + " spots \u00b7 reference: " +
    DATA.reference.sections.join(" + ") + " (" + DATA.reference.n_spots + " spots)";
  document.getElementById("qName").textContent = DATA.query.section;

  KNN.bleep = DATA.knn.bleep;
  KNN.raw = DATA.knn.raw;
  KNN.spatial = DATA.knn.spatial;
  POOLS.spatial = DATA.pools.spatial;

  buildViews();
  const startGene = wireControls();
  syncRadiusPx();
  updateGatedLabels();
  setupHE();
  await recomputeKnn();   // gets by_section breakdowns for the counters
  loadGene(startGene);
}

init();
