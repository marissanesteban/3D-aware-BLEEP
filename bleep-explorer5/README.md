# BLEEP Explorer

Interactive local webpage for exploring how spatial-transcriptomics prediction
methods pick their reference spots, and what happens when you force them to pick
*locally*.

Three methods run side by side on query section E2:

| Row | Retrieval | Reference pool | Notebook column |
|-----|-----------|----------------|-----------------|
| **BLEEP** | cosine in the learned CLIP projection space | E1 + E3 | Col 2 / Col 6 |
| **Simple kNN** | cosine in raw ResNet50 feature space | E1 + E3 | Col 5 / Col 7 |
| **Spatial-only** | none — averages *every* spot inside the radius | E1 + E3 | Col 8 |

Hover or click a query spot and watch, for every method at once:
- where that spot's embedding lives (BLEEP and kNN rows),
- which reference spots get retrieved,
- where those spots physically sit in the rigid-aligned reference sections,
- how many candidates the physical radius admits, live.

## Layout

```
 ┌────────────────────────────────────────────────────────────────┐
 │  ANCHORED: header controls + query section + ground truth      │
 ├──────────────┬───────────┬────────────────┬────────────────────┤
 │  BLEEP       │ predicted │ query / ref UMAP │ reference sections │  ┐
 ├──────────────┼───────────┼────────────────┼────────────────────┤  │ scrolls
 │  Simple kNN  │ predicted │ query / ref UMAP │ reference sections │  │
 ├──────────────┼───────────┼────────────────┼────────────────────┤  │
 │  Spatial-only│ predicted │  (empty)         │ reference sections │  ┘
 └──────────────┴───────────┴────────────────┴────────────────────┘
```

The header and query strip are **anchored** — ground truth stays on screen while
you scroll through the method rows. The spatial-only row's two UMAP panels are
deliberately blank: that method has no embedding space.

## Setup

```bash
cd bleep_explorer
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # needs scipy for cKDTree
```

`index.html` goes in `templates/`, `app.js` in `static/`.

## Configure paths

Edit the `CONFIG` block at the top of `app.py`:
- `model1_path` — your `best.pt` checkpoint
- `adata_dataroot`, `embeddings_dataroot`, `analysis_dir` — same as the notebooks
- `aligned_adata_dir` — **required** for the radius constraint. Point it at the
  `adata_aligned/` folder written by Step 4 of `checking-alignment.ipynb`. Those
  h5ad files carry transformed `pixel_x`/`pixel_y` in the E2 reference frame, so
  coordinates are directly comparable across E1/E2/E3.
- `he_dir` — use the **aligned** H&E folder (`HE_aligned_v2/`) so the underlay
  matches the aligned coords. E2 is the fixed frame, so it has no `_aligned`
  suffix; `he_aligned_suffix` handles the rest.

The app expects `common_genes.npy` in `analysis_dir` (saved by `BLEEP_run.ipynb`).

## Physical scale (microns)

The radius slider is in **microns**, which requires a µm-per-pixel factor.

By default this is **derived**: the legacy ST array used by the HER2 dataset has
200 µm center-to-center spot spacing, so

```
microns_per_pixel = 200 / median_intra_section_NN_distance_px
```

The derived value, its source, and the resulting spot spacing are printed at
startup and shown in the header, so you can sanity-check them. If you have the
real scale factor from the dataset metadata, set `microns_per_pixel` in CONFIG
and it will be used instead (`spot_pitch_um` is then ignored).

Defaults: slider spans 100–2000 µm, default R = 1200 µm ≈ 6× spot spacing, k = 10
— matching the `R = spot_spacing * 6`, `K = 10` used in the notebook.

## Controls

- **gene (top-20)** — ranked by the best per-gene PCC across all three methods.
- **H&E underlay** — histology beneath the spots in the spatial panels.
- **constrain by neighbors** — turns the physical radius gate on for the BLEEP
  and kNN rows. Off by default so you can compare against unconstrained
  retrieval. The spatial-only row is always gated, by construction.
- **k neighbors** — max neighbors kept after the gate. Recomputes matches,
  predictions, and PCC live for all three rows.
- **radius** — the physical radius in µm, labelled with its multiple of spot
  spacing. Drives the spatial-only row at all times, and the other two rows when
  the constraint toggle is on.

## The radius visualization

Reference sections are drawn in a **shared aligned coordinate frame** rather than
each normalized into its own box. Every section column uses an identical
world-units-per-panel-unit scale and differs only by a translation, so the dashed
radius circle is geometrically correct in all of them simultaneously.

When you hover a spot, each reference panel shows:
- the **dashed circle** at that spot's aligned position, growing and shrinking
  with the slider (it repaints immediately on drag, before the debounced
  backend recompute lands),
- **red** dots for reference spots actually retrieved,
- **grey-blue** dots for spots inside the radius that lost the top-k cut — the
  visible difference between the physical gate and the similarity rank,
- a **live counter**: `52 in radius · 10 used (top-k) · E1 31 · E3 21`.

For the spatial-only row the counter reads `… all averaged`, since every spot in
the circle contributes.

## How the PCCs are computed

**Nothing is loaded from `pred_*.npy`.** The saved notebook predictions are not
read by the app at all. Every prediction and PCC you see is recomputed on demand
from the embeddings and expression matrices held in memory, so it responds to the
`k` and radius controls.

Per request, for each method:

1. **Retrieve.** `compute_knn(method, k, R)` picks reference spots:
   - *BLEEP* — cosine similarity between the query image projection and the
     reference spot projections (`knn_indices`).
   - *Simple kNN* — the same, on raw ResNet50 features.
   - *Spatial-only* — every reference spot within R, no similarity at all
     (`spatial_only_indices`, i.e. Col 8).
   When a radius applies to BLEEP/kNN, `knn_indices_radius` runs the two-stage
   version: cKDTree radius gate, then cosine rank inside that pool, then top-k.
   This is a direct transcription of `predict_expression_physical()` from
   `BLEEP_run_polished.ipynb`.
2. **Predict.** Uniform mean of the retrieved spots' expression for that gene
   (`predict_from_knn`) — matching the notebook's uniform averaging.
3. **Score.** `np.corrcoef(truth, pred)[0, 1]` against E2 ground truth, guarded
   for zero variance.

Startup additionally computes per-gene PCC across all three methods to rank the
top-20 gene dropdown.

### Which radius applies to which method

`effective_radius()` is the single source of truth, used by **both** endpoints so
they can't disagree:

| constrain toggle | BLEEP | Simple kNN | Spatial-only |
|---|---|---|---|
| off | unconstrained | unconstrained | **follows the slider** |
| on | slider | slider | slider |

Spatial-only is gated *by construction* — without a radius it would average the
entire reference pool and stop being a local baseline — so it tracks the slider
whether or not the toggle is on. BLEEP and kNN ignore the radius when the toggle
is off, which is the intended unconstrained comparison; their PCC holding still
as you drag is correct behavior, not a bug.

Each predicted panel is annotated with the radius its PCC was actually computed
at (`PCC 0.42 @ 800 µm`, or `@ unconstrained`), echoed back from the server so the
displayed number and the applied radius can't silently diverge.

## Endpoints

- `GET /api/data` — full payload (spatial coords, aligned coords, UMAP, kNN,
  common frame, gene list, scale config)
- `GET /api/knn?method=&k=&radius=&constrain=` — recompute matches. `radius` is in
  microns and is always sent; `constrain` (0/1) reports the toggle. The server
  resolves per method via `effective_radius()`. Returns selected indices,
  pre-rank pool sizes, a per-section breakdown, and the radius applied.
- `GET /api/gene?gene=&k=&radius=&constrain=` — per-spot truth + all three
  predictions + all three PCCs + `radius_applied_<method>` for one gene
- `GET /api/he/<section>` — downsampled H&E JPEG

## Notes and caveats

- Retrieval mirrors `predict_expression_physical()` from `BLEEP_run.ipynb`:
  gate by radius first, then rank by cosine within the pool, then uniform-average.
- Spots with an empty pool at small radii predict 0 and the counter says so.
  Watch coverage as you shrink R — that's the same effect as the coverage panel
  in your radius sweep.
- `/api/knn` and `/api/gene` rebuild a cKDTree per request. Fine interactively;
  if it drags on larger reference pools, cache the tree in `STATE`.
- The frontend discards stale responses via a generation counter, so fast slider
  drags can't leave the counters showing an earlier radius's numbers.

## Tests

```bash
npm install jsdom
node test_frontend.js     # 59 assertions: structure, ring geometry, counters,
                          # toggle, slider, highlight clearing, gene painting,
                          # and the spatial-only PCC-tracks-radius regression
python3 test_geom.py      # backend gate vs. rendered ring agree exactly
```

The regression block asserts that spatial-only's PCC *changes* with the radius
while the toggle is off, and that BLEEP/kNN's PCC does *not* — the exact
asymmetry that hid the original bug, where the dots moved but the number didn't.

`test_geom.py` is the important one for correctness: it verifies that the set of
spots the cKDTree admits equals the set the drawn circle visually contains, so
the picture never lies about which spots are being used.

## Coming next

- **PCC-over-R sweep** — `/api/gene` already accepts a radius, so an endpoint
  returning PCC across a sweep of R could drive an animated quality curve, the
  interactive version of `radius_sweep.png`.
- **Distance-weighted averaging** — currently uniform, like the notebook.
