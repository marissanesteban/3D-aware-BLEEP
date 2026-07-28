"""
BLEEP Explorer — interactive backend
====================================
Three retrieval methods compared side by side on query section E2:

  1. BLEEP        — match in the learned CLIP projection space
  2. Simple kNN   — match in raw ResNet50 feature space
  3. Spatial-only — no embeddings at all; average every reference spot inside
                    the physical radius (Col 8 in BLEEP_run.ipynb)

Methods 1 and 2 can additionally be *gated* by a physical radius R (in microns)
using the rigid-aligned coordinates from checking-alignment.ipynb: candidates are
first restricted to reference spots within R, then ranked by cosine similarity
within that pool. Method 3 is radius-only by construction and is therefore always
gated.

Run:
    python app.py
Then open http://localhost:5000
"""

import os
import sys
import io
import numpy as np
import anndata as ad
import torch
from functools import lru_cache
from scipy.spatial import cKDTree
from flask import Flask, jsonify, request, Response, render_template

# ----------------------------------------------------------------------
# CONFIG — update these paths for your machine
# ----------------------------------------------------------------------
CONFIG = {
    # Model checkpoints
    "model1_path": "/Users/me2982/Documents/GitHub/3D-aware-BLEEP/bleep_her2/model1_best.pt",
    "model2_path": "/Users/me2982/Documents/GitHub/3D-aware-BLEEP/bleep_her2/model2_best.pt",

    # Data roots (same as your notebooks)
    "adata_dataroot":      "/Users/me2982/Documents/work/morpho/data/HER2/adata_normalized_stpath",
    "embeddings_dataroot": "/Users/me2982/Documents/work/morpho/data/HER2/resnet50_embeddings",
    "analysis_dir":        "/Users/me2982/Documents/work/morpho/data/HER2/analysis",

    # Rigid-aligned adata written by checking-alignment.ipynb (Step 4).
    # These h5ad files carry transformed pixel_x / pixel_y in the E2 frame, so
    # coordinates are directly comparable ACROSS sections. Required for the
    # radius constraint and the spatial-only row.
    "aligned_adata_dir": "/Users/me2982/Documents/work/morpho/data/HER2/adata_aligned",

    # H&E images for the underlay toggle. Use the ALIGNED images so the overlay
    # matches the aligned coordinates. E2 is the fixed reference (no _aligned suffix).
    "he_dir":         "/Users/me2982/Documents/work/morpho/data/HER2/images/HE_aligned_v2",
    "he_aligned_suffix": "_aligned",   # E1 -> E1_aligned.jpg ; query stays bare

    # BLEEP source (for config / modules imports)
    "bleep_src":  "/Users/me2982/Documents/work/morpho/BLEEP",
    "stpath_src": "/Users/me2982/Documents/GitHub/STPath",

    # Sections
    "query_section": "E2",
    "reference_sections": ["E1", "E3"],   # z-neighbors used as reference pool

    # Embedding / model dims
    "image_embedding_dim": 2048,
    "projection_dim": 256,

    # ---- Physical scale ------------------------------------------------
    # Microns per full-resolution H&E pixel. Leave as None to DERIVE it from
    # spot spacing: the legacy ST array used by the HER2 dataset has 200 um
    # center-to-center spot spacing, so
    #     microns_per_pixel = 200 / median_intra_section_NN_distance_px
    # Set an explicit value here if you have the real scale factor.
    "microns_per_pixel": None,
    "spot_pitch_um": 200.0,      # assumed ST array pitch, used only for derivation

    # Radius slider range, in microns
    "radius_min_um": 100.0,
    "radius_max_um": 2000.0,
    "radius_default_um": 1200.0,   # ~6x spot spacing, the value used in the notebook

    "default_k": 10,               # K=10 in the constrained notebook experiments
    "device": "cpu",
}

sys.path.insert(0, CONFIG["bleep_src"])
sys.path.insert(0, CONFIG["stpath_src"])

import config as CFG                                            # noqa: E402
from modules import ProjectionHead                              # noqa: E402
from stpath.hest_utils.file_utils import read_assets_from_h5    # noqa: E402

try:
    import umap
    HAVE_UMAP = True
except ImportError:
    HAVE_UMAP = False

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


# ----------------------------------------------------------------------
# Model definition (matches the notebook)
# ----------------------------------------------------------------------
class CLIPModel_HER2(torch.nn.Module):
    def __init__(self, image_embedding=2048, spot_embedding=5300, projection_dim=256):
        super().__init__()
        self.image_projection = ProjectionHead(embedding_dim=image_embedding, projection_dim=projection_dim)
        self.spot_projection  = ProjectionHead(embedding_dim=spot_embedding,  projection_dim=projection_dim)
        self.temperature = CFG.temperature

    def encode_image(self, image_features):
        self.eval()
        with torch.no_grad():
            return self.image_projection(torch.tensor(image_features, dtype=torch.float32)).cpu().numpy()

    def encode_spot(self, expression):
        self.eval()
        with torch.no_grad():
            return self.spot_projection(torch.tensor(expression, dtype=torch.float32)).cpu().numpy()


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_common_genes():
    return np.load(os.path.join(CONFIG["analysis_dir"], "common_genes.npy"),
                   allow_pickle=True).tolist()


def load_section(section_id, gene_list):
    """Embeddings, expression, raw coords, aligned coords, barcodes for one section.

    Barcode filtering mirrors load_embeddings_and_expression() in BLEEP_run.ipynb
    so every array stays row-aligned with the notebook's ordering.
    """
    data_dict, _ = read_assets_from_h5(
        os.path.join(CONFIG["embeddings_dataroot"], f"{section_id}.h5"))
    embeddings = data_dict["embeddings"]
    raw_coords = data_dict["coords"]
    barcodes   = data_dict["barcodes"].flatten().astype(str).tolist()

    adata = ad.read_h5ad(os.path.join(CONFIG["adata_dataroot"], f"{section_id}.h5ad"))
    valid = [b for b in barcodes if b in adata.obs_names]
    b2i = {b: i for i, b in enumerate(barcodes)}
    keep = [b2i[b] for b in valid]

    embeddings = embeddings[keep]
    raw_coords = raw_coords[keep]
    adata = adata[valid, :]

    expr = np.zeros((len(valid), len(gene_list)), dtype=np.float32)
    for j, g in enumerate(gene_list):
        if g in adata.var_names:
            expr[:, j] = adata[:, g].X.toarray().flatten()

    aligned = load_aligned_coords(section_id, valid, raw_coords)
    return embeddings, expr, raw_coords, aligned, valid


def load_aligned_coords(section_id, valid_barcodes, fallback):
    """Aligned pixel coords in the E2 reference frame, subset to valid_barcodes.

    Matches load_aligned_coords() in BLEEP_run.ipynb: reads pixel_x / pixel_y from
    the aligned h5ad and reindexes onto the barcode order already established by
    the embedding file.
    """
    d = CONFIG["aligned_adata_dir"]
    if d is None:
        return fallback
    path = os.path.join(d, f"{section_id}.h5ad")
    if not os.path.exists(path):
        print(f"  ! aligned adata missing for {section_id}, falling back to raw coords")
        return fallback
    aligned = ad.read_h5ad(path)
    missing = [b for b in valid_barcodes if b not in aligned.obs_names]
    if missing:
        print(f"  ! {len(missing)} barcodes absent from aligned {section_id}, using raw coords")
        return fallback
    sub = aligned[valid_barcodes, :]
    return sub.obs[["pixel_x", "pixel_y"]].values.astype(np.float64)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def normalize_rows(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def compute_umap(x, seed=42):
    if not HAVE_UMAP:
        raise RuntimeError("umap-learn not installed. Run: pip install umap-learn")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=seed)
    return reducer.fit_transform(x)


def rescale(coords, pad=0.05):
    """Normalize to [pad, 1-pad] for the abstract UMAP panels."""
    coords = np.asarray(coords, dtype=float)
    mn, mx = coords.min(axis=0), coords.max(axis=0)
    span = np.where((mx - mn) == 0, 1, mx - mn)
    return (coords - mn) / span * (1 - 2 * pad) + pad


# Spatial panels plot coords / HE_DOWNSAMPLE and the H&E is served at the same
# downsample, so spots and histology share one pixel frame.
HE_DOWNSAMPLE = 8


def he_path(section_id):
    if CONFIG["he_dir"] is None:
        return None
    suffix = CONFIG.get("he_aligned_suffix") or ""
    # The query section is the fixed reference frame, so its image is unsuffixed.
    candidates = [f"{section_id}.jpg"] if section_id == CONFIG["query_section"] \
        else [f"{section_id}{suffix}.jpg", f"{section_id}.jpg"]
    for name in candidates:
        p = os.path.join(CONFIG["he_dir"], name)
        if os.path.exists(p):
            return p
    return None


def he_dims(section_id):
    """(width, height) of the downsampled H&E image, or None."""
    path = he_path(section_id)
    if path is None or not HAVE_PIL:
        return None
    try:
        with Image.open(path) as im:
            w, h = im.size
        return [w / HE_DOWNSAMPLE, h / HE_DOWNSAMPLE]
    except Exception:
        return None


def knn_indices(query_emb, ref_emb, k):
    """Unconstrained top-k reference indices per query spot (cosine)."""
    q = normalize_rows(query_emb)
    r = normalize_rows(ref_emb)
    sims = q @ r.T
    k = min(k, sims.shape[1])
    return np.argsort(-sims, axis=1)[:, :k]


def knn_indices_radius(query_emb, ref_emb, q_coords, ref_coords, radius_px, k):
    """Two-stage retrieval: physical gate, then cosine rank inside the pool.

    Mirrors predict_expression_physical() in BLEEP_run.ipynb. Returns the selected
    indices per spot plus the pre-rank pool size, so the frontend can show how many
    candidates the radius admitted versus how many survived the top-k cut.
    """
    q_norm = normalize_rows(query_emb)
    r_norm = normalize_rows(ref_emb)
    tree = cKDTree(ref_coords)
    idx, pool_sizes = [], []
    for i in range(len(query_emb)):
        cands = tree.query_ball_point(q_coords[i], radius_px)
        pool_sizes.append(len(cands))
        if not cands:
            idx.append([])
            continue
        cands = np.asarray(cands)
        sims = r_norm[cands] @ q_norm[i]
        if len(cands) > k:
            cands = cands[np.argpartition(-sims, k)[:k]]
        idx.append(cands.tolist())
    return idx, pool_sizes


def spatial_only_indices(q_coords, ref_coords, radius_px):
    """Every reference spot inside R, no similarity ranking (Col 8)."""
    tree = cKDTree(ref_coords)
    idx = [list(tree.query_ball_point(q_coords[i], radius_px)) for i in range(len(q_coords))]
    return idx, [len(c) for c in idx]


def um_to_px(um):
    return float(um) / STATE["microns_per_pixel"]


def px_to_um(px):
    return float(px) * STATE["microns_per_pixel"]


def compute_knn(method, k, radius_um):
    """Dispatch to the right retrieval routine. Returns (indices, pool_sizes|None).

    radius_um must already have been resolved by effective_radius(); this function
    does not apply defaults, so a bug upstream surfaces instead of being masked.
    """
    if method == "spatial":
        if radius_um is None:
            raise ValueError("spatial-only requires a radius; effective_radius() should "
                             "have supplied one")
        return spatial_only_indices(STATE["q_coords"], STATE["ref_coords"],
                                    um_to_px(radius_um))

    if method == "bleep":
        q_emb, ref_emb = STATE["q_proj_bleep"], STATE["ref_proj_bleep"]
    else:
        q_emb, ref_emb = STATE["q_raw"], STATE["ref_raw"]

    if radius_um is None:
        return knn_indices(q_emb, ref_emb, k).tolist(), None

    return knn_indices_radius(q_emb, ref_emb, STATE["q_coords"], STATE["ref_coords"],
                              um_to_px(radius_um), k)


def predict_from_knn(knn_idx, ref_expr_col):
    return np.array([ref_expr_col[idx].mean() if len(idx) else 0.0 for idx in knn_idx])


def pcc(a, b):
    if a.std() > 1e-8 and b.std() > 1e-8:
        return float(np.corrcoef(a, b)[0, 1])
    return 0.0


METHODS = ["bleep", "raw", "spatial"]


# ----------------------------------------------------------------------
# Build the full payload once at startup
# ----------------------------------------------------------------------
STATE = {}
PAYLOAD = {}


def build_payload():
    print("Loading common genes...")
    genes = load_common_genes()
    n_genes = len(genes)

    print("Loading models...")
    model1 = CLIPModel_HER2(CONFIG["image_embedding_dim"], n_genes, CONFIG["projection_dim"])
    model1.load_state_dict(torch.load(CONFIG["model1_path"], map_location=CONFIG["device"]))

    print(f"Loading query section {CONFIG['query_section']}...")
    q_img, q_expr, q_raw_coords, q_coords, q_bc = load_section(CONFIG["query_section"], genes)

    print("Loading reference sections...")
    ref_img_l, ref_expr_l, ref_raw_l, ref_al_l, ref_sec_l, ref_bc_l = [], [], [], [], [], []
    for sid in CONFIG["reference_sections"]:
        emb, expr, raw_c, al_c, bc = load_section(sid, genes)
        ref_img_l.append(emb)
        ref_expr_l.append(expr)
        ref_raw_l.append(raw_c)
        ref_al_l.append(al_c)
        ref_sec_l += [sid] * len(bc)
        ref_bc_l += bc

    ref_img        = np.concatenate(ref_img_l, axis=0)
    ref_expr       = np.concatenate(ref_expr_l, axis=0)
    ref_raw_coords = np.concatenate(ref_raw_l, axis=0)
    ref_coords     = np.concatenate(ref_al_l, axis=0)

    # ---- Physical scale -------------------------------------------------
    tree_q = cKDTree(q_coords)
    nn = tree_q.query(q_coords, k=2)[0][:, 1]
    spot_spacing_px = float(np.median(nn))
    if CONFIG["microns_per_pixel"] is not None:
        mpp = float(CONFIG["microns_per_pixel"])
        source = "CONFIG"
    else:
        mpp = CONFIG["spot_pitch_um"] / spot_spacing_px
        source = f"derived from {CONFIG['spot_pitch_um']:.0f} um spot pitch"
    STATE["microns_per_pixel"] = mpp
    print(f"Median intra-section spot spacing: {spot_spacing_px:.1f} px")
    print(f"Scale: {mpp:.4f} um/px ({source})")
    print(f"  -> spot spacing = {spot_spacing_px * mpp:.0f} um, "
          f"default R = {CONFIG['radius_default_um']:.0f} um "
          f"= {CONFIG['radius_default_um'] / (spot_spacing_px * mpp):.1f}x spacing")

    cross_nn = float(np.median(cKDTree(ref_coords).query(q_coords, k=1)[0]))
    print(f"Cross-section NN (query -> reference): median {cross_nn:.0f} px "
          f"({cross_nn * mpp:.0f} um)")

    # ---- Embeddings -----------------------------------------------------
    print("Computing BLEEP embeddings...")
    q_proj_bleep   = model1.encode_image(q_img)
    ref_proj_bleep = model1.encode_spot(ref_expr)

    print("Using raw ResNet50 features for the kNN method...")
    q_raw, ref_raw = q_img, ref_img

    print("Computing UMAP for BLEEP space...")
    comb_b = np.concatenate([q_proj_bleep, ref_proj_bleep], axis=0)
    umap_b = compute_umap(normalize_rows(comb_b))
    q_umap_b, ref_umap_b = umap_b[:len(q_proj_bleep)], umap_b[len(q_proj_bleep):]

    print("Computing UMAP for raw kNN space...")
    comb_r = np.concatenate([q_raw, ref_raw], axis=0)
    umap_r = compute_umap(normalize_rows(comb_r))
    q_umap_r, ref_umap_r = umap_r[:len(q_raw)], umap_r[len(q_raw):]

    STATE.update({
        "q_proj_bleep": q_proj_bleep, "ref_proj_bleep": ref_proj_bleep,
        "q_raw": q_raw, "ref_raw": ref_raw,
        "q_coords": q_coords, "ref_coords": ref_coords,
        "q_raw_coords": q_raw_coords, "ref_raw_coords": ref_raw_coords,
        "ref_section": ref_sec_l,
        "genes": genes, "q_expr": q_expr, "ref_expr": ref_expr,
        "spot_spacing_px": spot_spacing_px,
    })

    # ---- Startup kNN + gene ranking ------------------------------------
    k = CONFIG["default_k"]
    R = CONFIG["radius_default_um"]
    print(f"Computing kNN (k={k}, unconstrained for bleep/raw, R={R:.0f}um for spatial)...")
    spatial_idx, spatial_pools = compute_knn("spatial", k, R)
    knn0 = {
        "bleep":   compute_knn("bleep", k, None)[0],
        "raw":     compute_knn("raw",   k, None)[0],
        "spatial": spatial_idx,
    }
    pools0 = {"bleep": None, "raw": None, "spatial": spatial_pools}

    print("Computing per-gene PCC and ranking top-20...")

    def predict_matrix(knn_idx):
        return np.stack([ref_expr[idx].mean(axis=0) if len(idx) else np.zeros(ref_expr.shape[1])
                         for idx in knn_idx])

    def pcc_per_gene(pred_mat):
        out = np.zeros(len(genes))
        for j in range(len(genes)):
            a, b = q_expr[:, j], pred_mat[:, j]
            if a.std() > 1e-8 and b.std() > 1e-8:
                out[j] = np.corrcoef(a, b)[0, 1]
        return np.nan_to_num(out)

    best = None
    for m in METHODS:
        pg = pcc_per_gene(predict_matrix(knn0[m]))
        best = pg if best is None else np.maximum(best, pg)

    top20_idx = np.argsort(-best)[:20]
    top20_genes = [genes[i] for i in top20_idx]
    print(f"Top-20 genes: {top20_genes}")

    # ---- Spatial payload -------------------------------------------------
    # Query panel: raw coords (matches the unaligned query H&E, which is the
    # reference frame anyway, so raw == aligned for E2).
    q_spatial = (q_raw_coords / HE_DOWNSAMPLE).tolist()
    q_dims = he_dims(CONFIG["query_section"])
    if q_dims is None:
        q_dims = [(q_raw_coords[:, 0].max() / HE_DOWNSAMPLE) * 1.05,
                  (q_raw_coords[:, 1].max() / HE_DOWNSAMPLE) * 1.05]

    # Reference panels: ALIGNED coords in the shared E2 frame, all sections on
    # one common extent so a radius circle drawn at a query position is
    # geometrically correct in every sub-panel.
    all_frame = np.concatenate([q_coords, ref_coords], axis=0) / HE_DOWNSAMPLE
    fx0, fy0 = all_frame.min(axis=0)
    fx1, fy1 = all_frame.max(axis=0)
    pad_x, pad_y = (fx1 - fx0) * 0.04, (fy1 - fy0) * 0.04
    common_frame = [float(fx0 - pad_x), float(fy0 - pad_y),
                    float(fx1 - fx0 + 2 * pad_x), float(fy1 - fy0 + 2 * pad_y)]

    ref_by_section = {}
    for sid in CONFIG["reference_sections"]:
        mask = [i for i, s in enumerate(ref_sec_l) if s == sid]
        ref_by_section[sid] = {
            "indices": mask,
            "coords": (ref_coords[mask] / HE_DOWNSAMPLE).tolist(),
        }

    payload = {
        "query": {
            "section": CONFIG["query_section"],
            "n_spots": len(q_bc),
            "spatial": q_spatial,
            "dims": q_dims,
            # aligned positions in the common reference frame, so the frontend
            # can place the radius circle without another round trip
            "aligned": (q_coords / HE_DOWNSAMPLE).tolist(),
            "umap_bleep": rescale(q_umap_b).tolist(),
            "umap_raw":   rescale(q_umap_r).tolist(),
        },
        "reference": {
            "sections": CONFIG["reference_sections"],
            "n_spots": len(ref_bc_l),
            "section_of_spot": ref_sec_l,
            "umap_bleep": rescale(ref_umap_b).tolist(),
            "umap_raw":   rescale(ref_umap_r).tolist(),
            "by_section": ref_by_section,
            "common_frame": common_frame,
        },
        "knn":   knn0,
        "pools": pools0,
        "config": {
            "default_k": k,
            "max_k": 200,
            "genes": top20_genes,
            "methods": {
                "bleep":   "BLEEP (learned projection space)",
                "raw":     "Simple kNN (raw ResNet50 features)",
                "spatial": "Spatial-only (radius average, no embeddings)",
            },
            "has_he": CONFIG["he_dir"] is not None and HAVE_PIL,
            "has_aligned_coords": CONFIG["aligned_adata_dir"] is not None,
            "microns_per_pixel": mpp,
            "microns_per_pixel_source": source,
            "he_downsample": HE_DOWNSAMPLE,
            "spot_spacing_px": spot_spacing_px,
            "spot_spacing_um": spot_spacing_px * mpp,
            "radius_min_um": CONFIG["radius_min_um"],
            "radius_max_um": CONFIG["radius_max_um"],
            "radius_default_um": CONFIG["radius_default_um"],
        },
    }
    print("Payload built.")
    return payload


# ----------------------------------------------------------------------
# Flask app
# ----------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__,
            template_folder=os.path.join(APP_DIR, "templates"),
            static_folder=os.path.join(APP_DIR, "static"))


def to_python(obj):
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def parse_radius(arg):
    """Return radius in microns, or None if absent."""
    if arg is None or arg == "" or arg == "off":
        return None
    return float(arg)


def parse_constrain(arg):
    """Whether the 'constrain by neighbors' toggle is on."""
    return str(arg).lower() in ("1", "true", "yes", "on")


def effective_radius(method, radius_um, constrain):
    """The radius that ACTUALLY applies to one method — the single source of truth.

    Both /api/knn and /api/gene route through this so they can never disagree
    about what a given method is doing. Two distinct rules:

      spatial : always gated, by construction (Col 8 has no similarity step, so
                without a radius it would average the entire reference pool and
                stop being a local baseline). It therefore follows the slider
                regardless of the toggle, falling back to the config default
                only if no radius was supplied at all.

      bleep / raw : gated only when the user asks for it. Returning None here
                means unconstrained global kNN, which is the intended
                comparison baseline.
    """
    if method == "spatial":
        return radius_um if radius_um is not None else CONFIG["radius_default_um"]
    if not constrain:
        return None
    return radius_um


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    return jsonify(to_python(PAYLOAD))


@app.route("/api/knn")
def api_knn():
    """Recompute matches for one method at a given k and optional radius (um).

    Returns the selected indices and, when gated, the pre-rank pool size per spot
    plus a per-section breakdown so the reference panel can show a live counter.
    """
    method = request.args.get("method", "bleep")
    k = int(request.args.get("k", CONFIG["default_k"]))
    radius_um = parse_radius(request.args.get("radius"))
    constrain = parse_constrain(request.args.get("constrain", "0"))

    radius_um = effective_radius(method, radius_um, constrain)

    idx, pools = compute_knn(method, k, radius_um)
    idx = [list(map(int, row)) for row in idx]

    out = {"method": method, "knn": idx, "pools": pools,
           "radius_um": radius_um,
           "radius_px": um_to_px(radius_um) if radius_um is not None else None}

    if pools is not None:
        secs = STATE["ref_section"]
        breakdown = []
        for row in idx:
            counts = {}
            for j in row:
                counts[secs[j]] = counts.get(secs[j], 0) + 1
            breakdown.append(counts)
        out["by_section"] = breakdown

    return jsonify(to_python(out))


@app.route("/api/gene")
def api_gene():
    """Truth + predictions + PCC for one gene, across all three methods."""
    gene = request.args.get("gene")
    genes = STATE["genes"]
    if gene not in genes:
        return jsonify({"error": f"gene {gene} not found"}), 404
    gi = genes.index(gene)

    k = int(request.args.get("k", CONFIG["default_k"]))
    radius_um = parse_radius(request.args.get("radius"))
    constrain = parse_constrain(request.args.get("constrain", "0"))

    q_expr   = STATE["q_expr"][:, gi]
    ref_expr = STATE["ref_expr"][:, gi]

    out = {"gene": gene, "truth": q_expr, "radius_um": radius_um}

    def prange(arr):
        return float(np.percentile(arr, 2)), float(np.percentile(arr, 98))

    vmin, vmax = prange(q_expr)
    out["vmin_truth"], out["vmax_truth"] = vmin, vmax

    for m in METHODS:
        r = effective_radius(m, radius_um, constrain)
        idx, _ = compute_knn(m, k, r)
        pred = predict_from_knn(idx, ref_expr)
        out[f"pred_{m}"] = pred
        out[f"pcc_{m}"] = pcc(q_expr, pred)
        out[f"vmin_{m}"], out[f"vmax_{m}"] = prange(pred)
        # Echo the radius actually used, so the UI can display the same number
        # the PCC was computed at and the two can't silently diverge again.
        out[f"radius_applied_{m}"] = r

    return jsonify(to_python(out))


@lru_cache(maxsize=8)
def _load_he_bytes(section_id, max_dim=1400):
    path = he_path(section_id)
    if path is None:
        return None
    img = Image.open(path).convert("RGB")
    scale = max(img.width, img.height) / max_dim
    if scale > 1:
        img = img.resize((int(img.width / scale), int(img.height / scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


@app.route("/api/he/<section_id>")
def api_he(section_id):
    if CONFIG["he_dir"] is None or not HAVE_PIL:
        return Response(status=404)
    data = _load_he_bytes(section_id)
    if data is None:
        return Response(status=404)
    return Response(data, mimetype="image/jpeg")


if __name__ == "__main__":
    if not HAVE_UMAP:
        print("WARNING: umap-learn not installed. Run: pip install umap-learn")
    PAYLOAD = build_payload()
    print("\nReady! Open http://localhost:5000\n")
    app.run(debug=False, port=5000)
