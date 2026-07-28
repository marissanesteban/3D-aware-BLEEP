"""
Analysis & Evaluation Script
=============================
Compares gene expression predictions across methods on section E2:
  - STPath (zero-shot foundation model)
  - BLEEP cross-patient (trained without patient E, cross-patient ref pool)
  - BLEEP z-neighbors (trained without patient E, E1+E3 ref pool)
  - BLEEP z-neighbors model2 (trained WITH E1/E3, E1+E3 ref pool)
  - Simple kNN z-neighbors (no training, raw ResNet50 features, E1+E3 ref pool)

Produces:
  1. Summary comparison table (mean PCC across gene sets)
  2. Per-gene PCC bar chart (top 20 genes, all methods)
  3. Spatial expression maps for key genes (GT vs all methods)
  4. Scatter plots (GT vs predicted) for key genes
  5. CSV of all per-gene correlations

Run from within the BLEEP_run notebook AFTER all columns have been computed,
or standalone after saving prediction arrays.
"""

import os
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, "/Users/me2982/Documents/work/morpho/BLEEP")
sys.path.insert(0, "/Users/me2982/Documents/GitHub/STPath")

# ============================================================
# 0. CONFIGURATION — update these paths to match your setup
# ============================================================
adata_dataroot = '/Users/me2982/Documents/work/morpho/data/HER2/adata_normalized_stpath'
resnet_embeddings_dataroot = '/Users/me2982/Documents/work/morpho/data/HER2/resnet50_embeddings'
gigapath_embeddings_dataroot = '/Users/me2982/Documents/work/morpho/data/HER2/gigapath_embeddings'
stpath_predictions_dir = '/Users/me2982/Documents/work/morpho/data/HER2/predictions'
output_dir = '/Users/me2982/Documents/work/morpho/data/HER2/analysis'
os.makedirs(output_dir, exist_ok=True)

query_section = 'E2'
z_neighbor_sections = ['E1', 'E3']

her2_genes = [
    "IGKC", "TMSB10", "ERBB2", "IGLC2", "IGHG3", "IGHA1", "GAPDH", "ACTB", "PSMB3", "ACTG1",
    "MUCL1", "SERF2", "IGHM", "PFN1", "IGLC3", "MIEN1", "RACK1", "CISD3", "CALR", "KRT19",
    "TPT1", "APOE", "FTL", "PSAP", "SSR4", "PTPRF", "CTSD", "FTH1", "FN1", "BEST1",
    "FAU", "COL1A1", "P4HB", "UBA52", "HLA-B", "B2M", "EEF2", "CD74", "FASN", "MGP",
    "COL1A2", "PSMD3", "TFF3", "S100A6", "MYL6", "DDX5", "PHB", "CFL1", "CALML5", "SYNGR2",
    "CD63", "HLA-C", "STARD3", "PABPC1", "GNAS", "TAGLN2", "HLA-A", "PCGF2", "CRIP2", "GPX4",
    "GRB7", "SLC9A3R1", "KRT7", "NDUFB9", "OAZ1", "COL3A1", "AEBP1", "GNB2", "IGHG1", "HLA-E",
    "PTMS", "FLNA", "EIF4G1", "PRDX1", "SLC25A6", "GRINA", "AP000769.1", "LMNA", "CST3", "EDF1",
    "ATP5E", "EEF1D", "ATP6V0B", "TUBA1B", "MLLT6", "HLA-DRA", "IGHG4", "PPP1R1B", "TAGLN", "PPP1CA",
    "KRT18", "PLXNB2", "PRRC2A", "KRT81", "S100A11", "AES", "SDC1", "SPDEF", "S100A9", "BGN",
    "CD24", "MDK", "XBP1", "LAPTM5", "PLD3", "SCAND1", "ALDOA", "AZGP1", "CD81", "MMP14",
    "PPDPF", "SEC61A1", "MZT2B", "MIDN", "ATP1A1", "ADAM15", "LASP1", "VIM", "IFI27", "C3",
    "CLDN3", "TSPO", "APOC1", "SPINT2", "HNRNPA2B1", "PFDN5", "EIF4G2", "H2AFJ", "PRSS8", "SPARC",
    "ACTN4", "TRAF4", "TUBB", "S100A14", "SCD", "SH3BGRL3", "COL6A2", "ZYX", "CYBA", "BSG",
    "CTSB", "TAPBP", "MUC1", "TIMP1", "CHCHD2", "HSP90AB1", "CD99", "HSPB1", "COX6B1", "ENO1",
    "UBE2M", "MYL9", "VMP1", "GUK1", "H1FX", "COX7C", "CCT3", "C1QA", "ATG10", "SEPW1",
    "PERP", "UBC", "RALY", "COPE", "COX4I1", "COX6C", "LMAN2", "IDH2", "HSP90AA1", "LGALS1",
    "ORMDL3", "INTS1", "LAPTM4A", "LY6E", "COL18A1", "CLDN4", "MAPKAPK2", "NUPR1", "CIB1", "UQCRQ",
    "SSR2", "KDELR1", "ARHGDIA", "MMACHC", "LGALS3", "BST2", "A2M", "CHPF", "JUP", "POSTN",
    "HSPA8", "COPS9", "C12orf57", "MYH9", "GNAI2", "COMP", "ELOVL1", "CALM2", "STARD10", "PGAP3",
    "NBL1", "PEBP1", "NDUFB7", "ATP5B", "KIAA0100", "TCEB2", "COX5B", "SNRPB", "HSP90B1", "PSMB4",
    "UQCR11", "PIP4K2B", "PTBP1", "ATP5G2", "GRN", "JTB", "PTMA", "NUCKS1", "IGFBP2", "RABAC1",
    "LSM4", "LUM", "NDUFA3", "NACA", "FKBP2", "RRBP1", "ROMO1", "SLC2A4RG", "TXNIP", "ERGIC1",
    "VCP", "PCSK7", "LGALS3BP", "HM13", "H3F3B", "DHCR24", "PFKL", "EIF3B", "COX8A", "PCBP2",
    "C4orf48", "ISG15", "PNMT", "FNBP1L", "KDELR2", "UBL5", "MAP3K12", "RHOC", "PSMD8", "NDUFA11"
]


# ============================================================
# 1. LOAD GROUND TRUTH for E2
# ============================================================
print("Loading E2 ground truth...")
adata_E2 = ad.read_h5ad(os.path.join(adata_dataroot, f'{query_section}.h5ad'))

# get E2 spot coordinates (from resnet50 embeddings — flat path)
from stpath.hest_utils.file_utils import read_assets_from_h5
data_dict, _ = read_assets_from_h5(os.path.join(resnet_embeddings_dataroot, f'{query_section}.h5'))
emb_barcodes = data_dict["barcodes"].flatten().astype(str).tolist()
emb_coords = data_dict["coords"]

# align barcodes between embeddings and adata
valid_barcodes = [b for b in emb_barcodes if b in adata_E2.obs_names]
barcode_to_idx = {b: i for i, b in enumerate(emb_barcodes)}
keep_idx = [barcode_to_idx[b] for b in valid_barcodes]
plot_coords = emb_coords[keep_idx]

adata_E2 = adata_E2[valid_barcodes, :]
print(f"E2: {len(valid_barcodes)} spots loaded")

# determine which her2_genes are available in E2
eval_genes = [g for g in her2_genes if g in adata_E2.var_names]
print(f"Evaluation gene panel: {len(eval_genes)}/250 her2_genes present in E2")

# ground truth matrix
gt = np.zeros((len(valid_barcodes), len(eval_genes)))
for j, gene in enumerate(eval_genes):
    gt[:, j] = adata_E2[:, gene].X.toarray().flatten()


# ============================================================
# 2. LOAD STPATH PREDICTIONS
# ============================================================
print("\nLoading STPath predictions...")
stpath_pred_path = os.path.join(stpath_predictions_dir, f'{query_section}_her2_pred.h5ad')
if os.path.exists(stpath_pred_path):
    pred_stpath_adata = ad.read_h5ad(stpath_pred_path)
    pred_stpath = np.zeros((len(valid_barcodes), len(eval_genes)))
    for j, gene in enumerate(eval_genes):
        if gene in pred_stpath_adata.var_names:
            pred_stpath[:, j] = pred_stpath_adata[:, gene].X.flatten()[:len(valid_barcodes)]
    print(f"STPath predictions loaded: {pred_stpath.shape}")
else:
    print(f"WARNING: STPath prediction file not found at {stpath_pred_path}")
    pred_stpath = None


# ============================================================
# 3. LOAD/COMPUTE BLEEP AND KNN PREDICTIONS
#    These need the common_genes panel and the BLEEP model
#    If running standalone, load from saved arrays
#    If running inside BLEEP_run.ipynb, use existing variables
# ============================================================

# Check if prediction arrays are already in memory (from BLEEP_run.ipynb)
# If not, you'll need to save them from BLEEP_run.ipynb first:
#   np.save('pred_bleep_cross.npy', matched_spot_expression_pred)  # after Column 1
#   np.save('pred_bleep_z.npy', matched_spot_expression_pred)      # after Column 2
#   np.save('pred_bleep_z_m2.npy', matched_spot_expression_pred)   # after Column 4
#   np.save('pred_knn.npy', pred_simple)                            # after Column 5
#   np.save('common_genes.npy', np.array(common_genes))

print("\nLoading BLEEP/kNN predictions...")
try:
    # try loading from saved .npy files
    pred_bleep_cross = np.load(os.path.join(output_dir, 'pred_bleep_cross.npy'))
    pred_bleep_z = np.load(os.path.join(output_dir, 'pred_bleep_z.npy'))
    pred_bleep_all = np.load(os.path.join(output_dir, 'pred_bleep_all.npy'))
    pred_bleep_all_full = np.load(os.path.join(output_dir, 'pred_bleep_all_m2.npy'))
    pred_knn_full = np.load(os.path.join(output_dir, 'pred_knn.npy'))
    common_genes = np.load(os.path.join(output_dir, 'common_genes.npy'), allow_pickle=True).tolist()
    print("Loaded from saved .npy files")
except FileNotFoundError:
    print("WARNING: .npy files not found. Save predictions from BLEEP_run.ipynb.")
    raise

# Extract eval_genes columns from the common_genes-indexed prediction arrays
def extract_eval_genes(pred_full, common_genes, eval_genes):
    pred_eval = np.zeros((pred_full.shape[0], len(eval_genes)))
    for j, gene in enumerate(eval_genes):
        if gene in common_genes:
            idx = common_genes.index(gene)
            pred_eval[:, j] = pred_full[:, idx]
    return pred_eval

pred_bleep_cross = extract_eval_genes(pred_bleep_cross, common_genes, eval_genes)
pred_bleep_z = extract_eval_genes(pred_bleep_z, common_genes, eval_genes)
pred_bleep_all = extract_eval_genes(pred_bleep_all, common_genes, eval_genes)
pred_bleep_all_full = extract_eval_genes(pred_bleep_all_full, common_genes, eval_genes)
pred_knn_full = extract_eval_genes(pred_knn_full, common_genes, eval_genes)


# ============================================================
# 4. COMPUTE PER-GENE PCC FOR ALL METHODS
# ============================================================
print("\nComputing per-gene Pearson correlations...")

methods = {
    'STPath': pred_stpath,
    'BLEEP (train on cross patient) references cross-patient': pred_bleep_cross,
    'BLEEP (train on cross patient) references z-neighbors': pred_bleep_z,
    'BLEEP (train on cross patient) references all sections': pred_bleep_all,
    'BLEEP (train on all patients) references all sections': pred_bleep_all_full,
    'Simple kNN': pred_knn_full
}

# remove any methods that failed to load
methods = {k: v for k, v in methods.items() if v is not None}

results_rows = []
for method_name, pred in methods.items():
    for j, gene in enumerate(eval_genes):
        gt_col = gt[:, j]
        pred_col = pred[:, j]
        if gt_col.std() > 0 and pred_col.std() > 0:
            r, _ = pearsonr(gt_col, pred_col)
        else:
            r = 0.0
        results_rows.append({
            'gene': gene,
            'method': method_name,
            'pcc': r
        })

results_df = pd.DataFrame(results_rows)
results_pivot = results_df.pivot(index='gene', columns='method', values='pcc').reindex(eval_genes)

# add mean PCC column
results_pivot['mean'] = results_pivot.mean(axis=1)
results_pivot = results_pivot.sort_values('mean', ascending=False)

# save full results
results_pivot.to_csv(os.path.join(output_dir, 'per_gene_pcc_all_methods.csv'))
print(f"Saved per-gene PCC table: {results_pivot.shape}")


# ============================================================
# 5. SUMMARY TABLE
# ============================================================
print("\n" + "="*70)
print("SUMMARY: Mean PCC across 250 HER2 marker genes")
print("="*70)
summary = results_df.groupby('method')['pcc'].agg(['mean', 'median', 'std']).round(4)
summary['n_genes_above_0.3'] = results_df.groupby('method').apply(
    lambda x: (x['pcc'] > 0.3).sum())
print(summary.to_string())
print()


# ============================================================
# 6. TOP 20 GENES BAR CHART
# ============================================================
print("Generating bar chart...")
method_order = [m for m in ['STPath', 'BLEEP cross-patient', 'BLEEP z-neighbors', 
                            'BLEEP z-neighbors (m2)', 'Simple kNN'] if m in methods]
colors = {
    'STPath': '#4C72B0',
    'BLEEP cross-patient': '#DD8452',
    'BLEEP z-neighbors': '#55A868',
    'BLEEP z-neighbors (m2)': '#937860',
    'Simple kNN': '#C44E52'
}

top20_genes = results_pivot.head(20).index.tolist()
top20_df = results_pivot.loc[top20_genes, method_order]

fig, ax = plt.subplots(figsize=(18, 6))
x = np.arange(len(top20_genes))
n_methods = len(method_order)
width = 0.8 / n_methods

for j, method in enumerate(method_order):
    ax.bar(x + j * width, top20_df[method], width,
           label=method, color=colors[method], alpha=0.85)

ax.set_xticks(x + width * (n_methods - 1) / 2)
ax.set_xticklabels(top20_genes, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('Pearson Correlation', fontsize=11)
ax.set_title('Top 20 Best-Predicted HER2 Marker Genes (by mean PCC across methods)', fontsize=12)
ax.legend(fontsize=9, loc='upper right')
ax.axhline(0, color='black', linewidth=0.5)
ax.set_ylim(-0.15, 0.85)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'top20_genes_pcc.png'), dpi=200, bbox_inches='tight')
plt.show()
print("Saved: top20_genes_pcc.png")

# print top 20 table
print("\nTop 20 genes:")
print(top20_df.round(3).to_string())


# ============================================================
# 7. SPATIAL EXPRESSION MAPS
# ============================================================
print("\nGenerating spatial expression maps...")

def plot_spatial(ax, coords, values, title, cmap='RdYlBu_r', vmin=None, vmax=None):
    sc = ax.scatter(coords[:, 0], coords[:, 1],
                    c=values, cmap=cmap, s=8, alpha=0.9,
                    vmin=vmin, vmax=vmax, edgecolors='none')
    ax.set_title(title, fontsize=9, pad=4)
    ax.axis('off')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    return sc

# key genes to visualize — prioritize biologically meaningful + well-predicted
key_genes_candidates = ['ERBB2', 'IGHM', 'IGKC', 'IGHA1', 'S100A8', 'S100A14',
                         'APOC1', 'ISG15', 'DBI', 'COL1A1', 'COL3A1', 'HLA-DRA',
                         'CD74', 'FASN', 'KRT7', 'PNMT', 'SSR4', 'VIM']
key_genes = [g for g in key_genes_candidates if g in eval_genes]

for gene in key_genes:
    gene_idx = eval_genes.index(gene)
    gt_vals = gt[:, gene_idx]

    # skip genes with near-zero variance in GT
    if gt_vals.std() < 0.01:
        continue

    vmin, vmax = np.percentile(gt_vals, 2), np.percentile(gt_vals, 98)

    n_methods = len(methods) + 1  # +1 for GT
    fig, axes = plt.subplots(1, n_methods, figsize=(3.5 * n_methods, 3.5))

    # ground truth
    sc0 = plot_spatial(axes[0], plot_coords, gt_vals,
                       f'Ground Truth', vmin=vmin, vmax=vmax)

    # each method
    for k, (method_name, pred) in enumerate(methods.items()):
        pred_vals = pred[:, gene_idx]
        pcc_val = results_pivot.loc[gene, method_name] if gene in results_pivot.index else 0
        plot_spatial(axes[k + 1], plot_coords, pred_vals,
                     f'{method_name}\nPCC={pcc_val:.3f}', vmin=vmin, vmax=vmax)

    plt.colorbar(sc0, ax=axes.tolist(), shrink=0.5, label='log1p expression', pad=0.02)
    fig.suptitle(f'{gene}', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'spatial_{gene}.png'), dpi=200, bbox_inches='tight')
    plt.show()
    print(f"  {gene}: GT range [{gt_vals.min():.2f}, {gt_vals.max():.2f}], "
          f"best method: {results_pivot.loc[gene, method_order].idxmax()} "
          f"({results_pivot.loc[gene, method_order].max():.3f})")


# ============================================================
# 8. SCATTER PLOTS: GT vs PREDICTED for top 6 genes
# ============================================================
print("\nGenerating scatter plots...")
top6_genes = results_pivot.head(6).index.tolist()

for gene in top6_genes:
    gene_idx = eval_genes.index(gene)
    gt_vals = gt[:, gene_idx]

    fig, axes = plt.subplots(1, len(methods), figsize=(4 * len(methods), 4))
    if len(methods) == 1:
        axes = [axes]

    for k, (method_name, pred) in enumerate(methods.items()):
        pred_vals = pred[:, gene_idx]
        pcc_val = results_pivot.loc[gene, method_name] if gene in results_pivot.index else 0

        axes[k].scatter(gt_vals, pred_vals, s=5, alpha=0.4, color=colors.get(method_name, '#333'))
        axes[k].set_xlabel('Ground Truth', fontsize=9)
        axes[k].set_ylabel('Predicted', fontsize=9)
        axes[k].set_title(f'{method_name}\nPCC={pcc_val:.3f}', fontsize=9)

        # add identity line
        lims = [min(gt_vals.min(), pred_vals.min()), max(gt_vals.max(), pred_vals.max())]
        axes[k].plot(lims, lims, 'k--', alpha=0.3, linewidth=1)

    fig.suptitle(f'{gene}: Ground Truth vs Predicted', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'scatter_{gene}.png'), dpi=200, bbox_inches='tight')
    plt.show()


# ============================================================
# 9. COMPARISON HEATMAP: per-gene PCC across methods
# ============================================================
print("\nGenerating heatmap...")
fig, ax = plt.subplots(figsize=(8, max(6, len(top20_genes) * 0.35)))
heatmap_data = results_pivot.loc[top20_genes, method_order]
im = ax.imshow(heatmap_data.values, cmap='RdYlGn', aspect='auto', vmin=-0.1, vmax=0.7)

ax.set_xticks(range(len(method_order)))
ax.set_xticklabels(method_order, rotation=30, ha='right', fontsize=9)
ax.set_yticks(range(len(top20_genes)))
ax.set_yticklabels(top20_genes, fontsize=9)

# annotate cells with PCC values
for i in range(len(top20_genes)):
    for j in range(len(method_order)):
        val = heatmap_data.values[i, j]
        color = 'white' if val > 0.4 or val < -0.05 else 'black'
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7, color=color)

plt.colorbar(im, ax=ax, label='PCC', shrink=0.8)
ax.set_title('Per-Gene PCC: Top 20 Genes × Methods', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'heatmap_top20.png'), dpi=200, bbox_inches='tight')
plt.show()
print("Saved: heatmap_top20.png")


# ============================================================
# 10. FINAL SUMMARY PRINT
# ============================================================
print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)
print(f"\nEvaluation: {len(eval_genes)} HER2 marker genes on section {query_section}")
print(f"Spots: {len(valid_barcodes)}")
print()
for method in method_order:
    method_pccs = results_df[results_df['method'] == method]['pcc']
    print(f"  {method:30s}  mean={method_pccs.mean():.4f}  "
          f"median={method_pccs.median():.4f}  "
          f"n>0.3={int((method_pccs > 0.3).sum()):3d}  "
          f"n>0.5={int((method_pccs > 0.5).sum()):3d}")

print(f"\nAll outputs saved to: {output_dir}/")
print("Files: per_gene_pcc_all_methods.csv, top20_genes_pcc.png, spatial_*.png, scatter_*.png, heatmap_top20.png")
