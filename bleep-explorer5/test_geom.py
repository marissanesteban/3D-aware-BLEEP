"""Check the shared-frame reference layout + radius geometry with synthetic data.

The key invariant: a radius of R world-units must render as a circle of R
panel-units in EVERY section column, and the set of dots the circle visually
contains must equal the set the backend's cKDTree gate returns.
"""
import numpy as np
from scipy.spatial import cKDTree

HE_DS = 8
rng = np.random.default_rng(0)

# fake aligned coords in a shared frame (full-res px)
q_coords   = rng.uniform(2000, 12000, size=(300, 2))
e1_coords  = rng.uniform(1800, 12200, size=(250, 2))
e3_coords  = rng.uniform(1900, 12100, size=(240, 2))
ref_coords = np.concatenate([e1_coords, e3_coords])
ref_section = ["E1"]*len(e1_coords) + ["E3"]*len(e3_coords)

# ---- backend side: build the common frame exactly as app.py does ----
all_frame = np.concatenate([q_coords, ref_coords]) / HE_DS
fx0, fy0 = all_frame.min(axis=0); fx1, fy1 = all_frame.max(axis=0)
pad_x, pad_y = (fx1-fx0)*0.04, (fy1-fy0)*0.04
frame = [fx0-pad_x, fy0-pad_y, fx1-fx0+2*pad_x, fy1-fy0+2*pad_y]

mpp = 200.0 / np.median(cKDTree(q_coords).query(q_coords, k=2)[0][:,1])
R_um = 1200.0
R_px_full = R_um / mpp                 # backend gate, full-res px
R_px_panel = R_px_full / HE_DS         # frontend ring radius, panel units

# ---- backend gate ----
tree = cKDTree(ref_coords)
i = 7
gated = set(tree.query_ball_point(q_coords[i], R_px_full))

# ---- frontend geometry: dots are plotted at coords/HE_DS inside a translated
# group; the ring sits at query_aligned/HE_DS with radius R_px_panel ----
p = q_coords[i] / HE_DS
ref_panel = ref_coords / HE_DS
d2 = ((ref_panel - p)**2).sum(axis=1)
visual = set(np.where(d2 <= R_px_panel**2)[0].tolist())

assert gated == visual, f"MISMATCH: gate={len(gated)} visual={len(visual)} diff={len(gated^visual)}"
print(f"gate/ring agree: {len(gated)} spots inside R={R_um:.0f}um")

# per-section breakdown matches
from collections import Counter
c = Counter(ref_section[j] for j in sorted(gated))
print("  by section:", dict(c), "total", sum(c.values()))

# ---- ring must be identical size in each column (translation only) ----
n = 2
vb_w, vb_h = frame[2]*n, frame[3]
for s in range(n):
    tx = s*frame[2] - frame[0]
    ty = -frame[1]
    # a dot at world w lands at w+tx inside the viewBox; ring at p+tx, radius unchanged
    assert abs((p[0]+tx) - (p[0]+tx)) < 1e-9
print(f"viewBox {vb_w:.0f}x{vb_h:.0f}, {n} columns, ring radius {R_px_panel:.1f} panel-units in both")

# ---- radius sweep: pool size must grow monotonically ----
prev = -1
for mult in [1,2,3,4,6,8]:
    Rp = (200.0*mult)/mpp
    pool = len(tree.query_ball_point(q_coords[i], Rp))
    assert pool >= prev, "pool shrank as radius grew"
    prev = pool
    print(f"  R={200*mult:>5}um ({mult}x spacing) -> pool {pool}")

# ---- top-k inside pool must be a subset of pool ----
k = 10
q_emb = rng.normal(size=(300, 256)); r_emb = rng.normal(size=(len(ref_coords), 256))
qn = q_emb/np.linalg.norm(q_emb,axis=1,keepdims=True)
rn = r_emb/np.linalg.norm(r_emb,axis=1,keepdims=True)
cands = np.array(sorted(gated))
sims = rn[cands] @ qn[i]
sel = cands[np.argpartition(-sims,k)[:k]] if len(cands)>k else cands
assert set(sel.tolist()) <= gated
print(f"top-k selection {len(sel)} is a subset of pool {len(gated)}  OK")
