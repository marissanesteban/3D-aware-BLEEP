/**
 * jsdom harness for BLEEP Explorer frontend.
 *
 * Exercises: three-row build, radius ring sizing/positioning, pool counters,
 * constrain toggle, gene painting, and highlight clearing between hovers.
 * Run:  npm install jsdom && node test_frontend.js
 */
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

let passed = 0, failed = 0;
function check(name, cond, detail) {
  if (cond) { passed++; console.log("  PASS  " + name); }
  else { failed++; console.log("  FAIL  " + name + (detail ? "  -> " + detail : "")); }
}

// ---------------------------------------------------------------- mock data
const N_Q = 40, N_E1 = 30, N_E3 = 25, N_REF = N_E1 + N_E3;
const HE_DS = 8, MPP = 0.5;   // 0.5 um/px -> 200um spacing = 400 full-res px

function grid(n, x0, y0) {
  const out = [];
  const side = Math.ceil(Math.sqrt(n));
  for (let i = 0; i < n; i++) {
    out.push([x0 + (i % side) * 400, y0 + Math.floor(i / side) * 400]);
  }
  return out;
}
const qFull = grid(N_Q, 2000, 2000);
const e1Full = grid(N_E1, 2100, 2050);
const e3Full = grid(N_E3, 1950, 2100);
const refFull = e1Full.concat(e3Full);

const ds = (c) => c.map((p) => [p[0] / HE_DS, p[1] / HE_DS]);
const qAligned = ds(qFull), e1DS = ds(e1Full), e3DS = ds(e3Full), refDS = ds(refFull);

const all = qAligned.concat(refDS);
const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
const fx0 = Math.min(...xs), fx1 = Math.max(...xs);
const fy0 = Math.min(...ys), fy1 = Math.max(...ys);
const px = (fx1 - fx0) * 0.04, py = (fy1 - fy0) * 0.04;
const COMMON_FRAME = [fx0 - px, fy0 - py, fx1 - fx0 + 2 * px, fy1 - fy0 + 2 * py];

const rand = (n, seed) => {
  const out = [];
  let s = seed;
  for (let i = 0; i < n; i++) {
    s = (s * 1103515245 + 12345) % 2147483648;
    const a = (s / 2147483648);
    s = (s * 1103515245 + 12345) % 2147483648;
    out.push([a, s / 2147483648]);
  }
  return out;
};

function knnFor(n, pool, k, seed) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (let j = 0; j < k; j++) row.push((i * 7 + j * 3 + seed) % pool);
    out.push(row);
  }
  return out;
}

// spots within radius R (full-res px) of each query spot
function gate(Rfull) {
  return qFull.map((q) =>
    refFull.map((r, j) => [j, Math.hypot(r[0] - q[0], r[1] - q[1])])
      .filter((d) => d[1] <= Rfull).map((d) => d[0]));
}

const DATA = {
  query: {
    section: "E2", n_spots: N_Q,
    spatial: qAligned, dims: [1800, 1800], aligned: qAligned,
    umap_bleep: rand(N_Q, 11), umap_raw: rand(N_Q, 22),
  },
  reference: {
    sections: ["E1", "E3"], n_spots: N_REF,
    section_of_spot: Array(N_E1).fill("E1").concat(Array(N_E3).fill("E3")),
    umap_bleep: rand(N_REF, 33), umap_raw: rand(N_REF, 44),
    by_section: {
      E1: { indices: [...Array(N_E1).keys()], coords: e1DS },
      E3: { indices: [...Array(N_E3).keys()].map((i) => i + N_E1), coords: e3DS },
    },
    common_frame: COMMON_FRAME,
  },
  knn: { bleep: knnFor(N_Q, N_REF, 10, 1), raw: knnFor(N_Q, N_REF, 10, 2), spatial: gate(1200 / MPP) },
  pools: { bleep: null, raw: null, spatial: gate(1200 / MPP).map((r) => r.length) },
  config: {
    default_k: 10, max_k: 200, genes: ["ERBB2", "GNAS", "FASN"],
    methods: { bleep: "b", raw: "r", spatial: "s" },
    has_he: false, has_aligned_coords: true,
    microns_per_pixel: MPP, microns_per_pixel_source: "test",
    he_downsample: HE_DS, spot_spacing_px: 400, spot_spacing_um: 200,
    radius_min_um: 100, radius_max_um: 2000, radius_default_um: 1200,
  },
};

// Mirrors effective_radius() in app.py: spatial is always gated, bleep/raw only
// when the toggle is on.
function effectiveRadius(method, radiusUm, constrain) {
  if (method === "spatial") return radiusUm !== null ? +radiusUm : 1200;
  if (!constrain) return null;
  return radiusUm !== null ? +radiusUm : null;
}

function geneResponse(k, radiusUm, constrain) {
  const arr = (seed) => Array.from({ length: N_Q }, (_, i) => ((i * seed) % 17) / 17);
  const o = { gene: "ERBB2", truth: arr(3), radius_um: radiusUm, vmin_truth: 0, vmax_truth: 1 };
  ["bleep", "raw", "spatial"].forEach((m, mi) => {
    const eff = effectiveRadius(m, radiusUm, constrain);
    o["pred_" + m] = arr(5 + mi);
    // PCC is a deterministic function of the APPLIED radius, so a frozen PCC in
    // the UI can only mean the wrong radius reached the server.
    o["pcc_" + m] = eff === null ? 0.30 + mi * 0.01 : 0.30 + (eff / 10000);
    o["vmin_" + m] = 0; o["vmax_" + m] = 1;
    o["radius_applied_" + m] = eff;
  });
  return o;
}

// ---------------------------------------------------------------- fetch mock
const calls = [];
function makeFetch() {
  return async function (url) {
    calls.push(url);
    if (url.startsWith("/api/data")) return { json: async () => DATA };
    if (url.startsWith("/api/knn")) {
      const u = new URL("http://x" + url);
      const method = u.searchParams.get("method");
      const k = +u.searchParams.get("k");
      const rUm = u.searchParams.get("radius");
      if (rUm === null) {
        return { json: async () => ({ method, knn: knnFor(N_Q, N_REF, k, 1), pools: null }) };
      }
      const g = gate(+rUm / MPP);
      const knn = method === "spatial" ? g : g.map((row) => row.slice(0, k));
      const bySec = knn.map((row) => {
        const c = {};
        row.forEach((j) => {
          const s = DATA.reference.section_of_spot[j];
          c[s] = (c[s] || 0) + 1;
        });
        return c;
      });
      return { json: async () => ({ method, knn, pools: g.map((r) => r.length),
        by_section: bySec, radius_um: +rUm }) };
    }
    if (url.startsWith("/api/gene")) {
      const u = new URL("http://x" + url);
      const k = +u.searchParams.get("k");
      const rUm = u.searchParams.get("radius");
      const constrain = u.searchParams.get("constrain") === "1";
      return { json: async () => geneResponse(k, rUm, constrain) };
    }
    throw new Error("unexpected fetch " + url);
  };
}

// ---------------------------------------------------------------- boot
const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8")
  .replace('<script src="/static/app.js"></script>', "");
const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true });
const { window } = dom;
window.fetch = makeFetch();
global.window = window;
global.document = window.document;

const appjs = fs.readFileSync(path.join(__dirname, "app.js"), "utf8");
window.eval(appjs);

const tick = () => new Promise((r) => setTimeout(r, 30));
// The radius slider debounces its backend recompute by 160ms, so anything that
// asserts on post-recompute state has to wait past that, not just a few ticks.
const settle = () => new Promise((r) => setTimeout(r, 320));

(async function run() {
  await tick(); await tick(); await tick(); await tick();
  const d = window.document;

  console.log("\n[structure]");
  check("three method rows present", d.querySelectorAll(".panels").length === 3);
  check("query spots drawn", d.querySelectorAll("#querySvg circle").length === N_Q);
  check("truth spots drawn", d.querySelectorAll("#truthSvg circle").length === N_Q);
  const spatialRow = d.querySelector('.panels[data-method="spatial"]');
  check("spatial row has 2 empty UMAP placeholders",
    spatialRow.querySelectorAll(".panel.empty .ph").length === 2);
  check("spatial row has no UMAP circles",
    spatialRow.querySelectorAll(".embQuery circle, .embRef circle").length === 0);
  ["bleep", "raw"].forEach((m) => {
    const row = d.querySelector('.panels[data-method="' + m + '"]');
    check(m + " row has both UMAPs populated",
      row.querySelectorAll(".embQuery circle").length === N_Q &&
      row.querySelectorAll(".embRef circle").length === N_REF);
  });

  console.log("\n[reference panel: shared aligned frame]");
  ["bleep", "raw", "spatial"].forEach((m) => {
    const svg = d.querySelector('.panels[data-method="' + m + '"] .refSpatial');
    const vb = svg.getAttribute("viewBox").split(" ").map(Number);
    check(m + " refSpatial viewBox spans 2 frame-widths",
      Math.abs(vb[2] - COMMON_FRAME[2] * 2) < 1e-6, "got " + vb[2]);
    check(m + " refSpatial has all reference dots",
      svg.querySelectorAll("circle[data-ref]").length === N_REF);
    check(m + " has one ring per section column",
      svg.querySelectorAll("circle.radius-ring").length === 2);
  });

  // dots must keep the SAME scale across columns: E1 dot j and its position
  const refSvg = d.querySelector('.panels[data-method="bleep"] .refSpatial');
  const groups = refSvg.querySelectorAll("g");
  const t0 = groups[0].getAttribute("transform");
  const t1 = groups[1].getAttribute("transform");
  check("columns differ by translation only (no scale)",
    /^translate\(/.test(t0) && /^translate\(/.test(t1) && !/scale/.test(t0 + t1));

  console.log("\n[hover: unconstrained]");
  const qSpot = (i) => d.querySelector('#querySvg circle[data-i="' + i + '"]');
  qSpot(5).dispatchEvent(new window.Event("mouseenter"));
  await tick();
  check("query spot highlighted", qSpot(5).style.fill === "var(--query)");
  const neighborsBleep = d.querySelectorAll(
    '.panels[data-method="bleep"] .refSpatial circle[data-ref]');
  const litBleep = [...neighborsBleep].filter((c) => c.style.fill === "var(--neighbor)");
  check("bleep reference matches lit", litBleep.length > 0, litBleep.length + " lit");
  const ringsHidden = [...refSvg.querySelectorAll("circle.radius-ring")]
    .every((r) => r.getAttribute("visibility") === "hidden");
  check("bleep ring hidden when unconstrained", ringsHidden);
  const spatialRings = d.querySelectorAll('.panels[data-method="spatial"] circle.radius-ring');
  check("spatial ring visible even when toggle off",
    [...spatialRings].every((r) => r.getAttribute("visibility") === "visible"));
  const bleepBar = d.querySelector('.panels[data-method="bleep"] .poolbar').textContent;
  check("bleep counter says whole pool eligible", /whole reference pool/.test(bleepBar), bleepBar);

  console.log("\n[constrain toggle on]");
  const toggle = d.getElementById("constrainToggle");
  toggle.checked = true;
  toggle.dispatchEvent(new window.Event("change"));
  await tick(); await tick(); await tick();

  const ringsNow = [...refSvg.querySelectorAll("circle.radius-ring")];
  check("bleep rings now visible",
    ringsNow.every((r) => r.getAttribute("visibility") === "visible"));
  const expectedRpanel = (1200 / MPP) / HE_DS;
  check("ring radius matches R/mpp/downsample",
    ringsNow.every((r) => Math.abs(+r.getAttribute("r") - expectedRpanel) < 1e-6),
    "got " + ringsNow[0].getAttribute("r") + " want " + expectedRpanel);
  const p5 = DATA.query.aligned[5];
  check("ring centered on hovered spot's aligned position",
    ringsNow.every((r) => Math.abs(+r.getAttribute("cx") - p5[0]) < 1e-6 &&
                          Math.abs(+r.getAttribute("cy") - p5[1]) < 1e-6));

  const gated5 = gate(1200 / MPP)[5];
  const bar2 = d.querySelector('.panels[data-method="bleep"] .poolbar').textContent;
  check("counter reports pool size", bar2.includes(String(gated5.length)), bar2);
  check("counter reports per-section split", /E1 \d+/.test(bar2) && /E3 \d+/.test(bar2), bar2);
  check("counter reports top-k used", /used \(top-k\)/.test(bar2), bar2);

  const spatialBar = d.querySelector('.panels[data-method="spatial"] .poolbar').textContent;
  check("spatial counter says all averaged", /all averaged/.test(spatialBar), spatialBar);

  console.log("\n[radius slider grows/shrinks]");
  const slider = d.getElementById("radiusSlider");
  slider.value = "600";
  slider.dispatchEvent(new window.Event("input"));
  await tick();
  const rSmall = +refSvg.querySelector("circle.radius-ring").getAttribute("r");
  check("ring shrinks immediately on input", Math.abs(rSmall - (600 / MPP) / HE_DS) < 1e-6,
    "got " + rSmall);
  check("slider label shows um and multiple",
    /600 µm \(3\.0×\)/.test(d.getElementById("radiusVal").textContent),
    d.getElementById("radiusVal").textContent);

  await settle();
  const barSmall = d.querySelector('.panels[data-method="bleep"] .poolbar').textContent;
  const gatedSmall = gate(600 / MPP)[5];
  check("counter shrinks with radius", barSmall.includes(String(gatedSmall.length)),
    barSmall + " expected " + gatedSmall.length);
  check("smaller radius admits fewer spots", gatedSmall.length < gated5.length,
    gatedSmall.length + " vs " + gated5.length);

  slider.value = "2000";
  slider.dispatchEvent(new window.Event("input"));
  await settle();
  const barBig = d.querySelector('.panels[data-method="bleep"] .poolbar').textContent;
  const gatedBig = gate(2000 / MPP)[5];
  check("counter grows with radius", barBig.includes(String(gatedBig.length)),
    barBig + " expected " + gatedBig.length);

  console.log("\n[highlight clearing between hovers]");
  qSpot(12).dispatchEvent(new window.Event("mouseenter"));
  await tick();
  check("previous query spot cleared", qSpot(5).style.fill === "");
  check("new query spot lit", qSpot(12).style.fill === "var(--query)");
  const stale = [...d.querySelectorAll('.panels[data-method="spatial"] .refSpatial circle[data-ref]')]
    .filter((c) => c.style.fill === "var(--neighbor)");
  const expected12 = gate(2000 / MPP)[12];
  check("spatial lights exactly its in-radius spots", stale.length === expected12.length,
    stale.length + " vs " + expected12.length);

  console.log("\n[gene painting]");
  check("truth colorbar labelled", d.getElementById("truthGene").textContent === "ERBB2");
  ["Bleep", "Raw", "Spatial"].forEach((L) => {
    check(L + " PCC rendered in header", /\d\.\d\d/.test(d.getElementById("pcc" + L).textContent),
      d.getElementById("pcc" + L).textContent);
    check(L + " PCC rendered inline", /PCC \d\.\d\d/.test(d.getElementById("pcc" + L + "2").textContent));
  });
  const predFilled = [...d.querySelectorAll('.panels[data-method="spatial"] .predSvg circle')]
    .filter((c) => c.style.fill.startsWith("rgb"));
  check("spatial predictions painted", predFilled.length === N_Q, predFilled.length + "");

  console.log("\n[REGRESSION: spatial-only PCC must track the radius]");
  // The reported bug: with the constrain toggle OFF, dragging the radius left the
  // spatial-only PCC frozen, because loadGene withheld &radius= and the server
  // fell back to its default. Spatial-only is gated regardless of the toggle.
  const toggleR = d.getElementById("constrainToggle");
  const sliderR = d.getElementById("radiusSlider");

  async function pccAt(um, constrain) {
    toggleR.checked = constrain;
    toggleR.dispatchEvent(new window.Event("change"));
    await settle();
    sliderR.value = String(um);
    sliderR.dispatchEvent(new window.Event("input"));
    await settle();
    return {
      spatial: d.getElementById("pccSpatial").textContent,
      bleep: d.getElementById("pccBleep").textContent,
      raw: d.getElementById("pccRaw").textContent,
      spatialInline: d.getElementById("pccSpatial2").textContent,
    };
  }

  const offSmall = await pccAt(400, false);
  const offBig = await pccAt(1800, false);
  check("toggle OFF: spatial PCC changes with radius",
    offSmall.spatial !== offBig.spatial,
    "400um -> " + offSmall.spatial + " ; 1800um -> " + offBig.spatial);
  check("toggle OFF: bleep PCC does NOT change with radius (correct: unconstrained)",
    offSmall.bleep === offBig.bleep,
    offSmall.bleep + " vs " + offBig.bleep);
  check("toggle OFF: raw PCC does NOT change with radius (correct: unconstrained)",
    offSmall.raw === offBig.raw);
  check("toggle OFF: spatial inline shows an applied radius, not 'unconstrained'",
    /@ 1800 µm/.test(offBig.spatialInline), offBig.spatialInline);
  check("toggle OFF: bleep inline reads unconstrained",
    /unconstrained/.test(d.getElementById("pccBleep2").textContent),
    d.getElementById("pccBleep2").textContent);

  const onSmall = await pccAt(400, true);
  const onBig = await pccAt(1800, true);
  check("toggle ON: bleep PCC now tracks radius",
    onSmall.bleep !== onBig.bleep, onSmall.bleep + " vs " + onBig.bleep);
  check("toggle ON: raw PCC now tracks radius", onSmall.raw !== onBig.raw);
  check("toggle ON: spatial PCC still tracks radius",
    onSmall.spatial !== onBig.spatial);
  check("toggle ON: bleep inline shows applied radius",
    /@ 1800 µm/.test(d.getElementById("pccBleep2").textContent),
    d.getElementById("pccBleep2").textContent);

  // the PCC shown must match the radius the SERVER says it used
  check("displayed radius matches server's applied radius",
    /@ 1800 µm/.test(d.getElementById("pccSpatial2").textContent));

  console.log("\n[gene requests carry radius]");
  const geneCalls = calls.filter((c) => c.startsWith("/api/gene"));
  check("latest gene call includes radius", /radius=/.test(geneCalls[geneCalls.length - 1]),
    geneCalls[geneCalls.length - 1]);
  const spatialKnn = calls.filter((c) => /method=spatial/.test(c));
  check("spatial knn always sends radius", spatialKnn.every((c) => /radius=/.test(c)));
  check("every gene call sends radius AND constrain",
    calls.filter((c) => c.startsWith("/api/gene"))
      .every((c) => /radius=/.test(c) && /constrain=/.test(c)));
  check("every knn call sends radius AND constrain",
    calls.filter((c) => c.startsWith("/api/knn"))
      .every((c) => /radius=/.test(c) && /constrain=/.test(c)));

  console.log("\n" + (failed === 0 ? "ALL PASS" : "FAILURES") +
    ": " + passed + " passed, " + failed + " failed");
  process.exit(failed === 0 ? 0 : 1);
})();
