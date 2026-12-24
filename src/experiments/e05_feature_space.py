"""E05 — Geometry of the eight-marker space by source (PCA + UMAP), SHAP by source,
and decision-path analysis.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import umap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from common import FIG, MARKER_NAMES, OUT, RANDOM_SEED, SOURCE_LABELS, load_corpus, save
from models import FIXED_XGB, base_model

GROUPS = {
    "Human (PeerRead)": ["peerread_iclr_2017", "peerread_acl_2017", "peerread_conll_2016"],
    "AI neutral (GPT-4o)": ["genreview_ai_neutral"],
    "AI adversarial (Claude Sonnet 4.6)": ["adversarial_bedrock_claude"],
    "AI adversarial (GPT 5.4)": ["adversarial_gpt"],
}
COLORS = {"Human (PeerRead)": "#4C72B0", "AI neutral (GPT-4o)": "#DD8452",
          "AI adversarial (Claude Sonnet 4.6)": "#55A868", "AI adversarial (GPT 5.4)": "#C44E52"}


def main():
    df = load_corpus()
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    df["grp"] = df.source.map({s: g for g, ss in GROUPS.items() for s in ss})
    err = ((oof.XGBoost_r0 >= .5).astype(int) != df.label).values
    Z = StandardScaler().fit_transform(df[MARKER_NAMES].values)

    pca = PCA(n_components=8, random_state=RANDOM_SEED).fit(Z)
    P = pca.transform(Z)[:, :2]
    U = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=RANDOM_SEED).fit_transform(Z)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, E, title in [(axes[0], P, f"(a) PCA (PC1 {pca.explained_variance_ratio_[0]:.0%}, PC2 {pca.explained_variance_ratio_[1]:.0%} of variance)"),
                         (axes[1], U, "(b) UMAP")]:
        for gname in GROUPS:
            m = (df.grp == gname).values
            ax.scatter(E[m, 0], E[m, 1], s=5, alpha=0.45, c=COLORS[gname], label=f"{gname} (n={m.sum()})")
        ax.scatter(E[err, 0], E[err, 1], s=40, facecolors="none", edgecolors="black", linewidths=1.0,
                   label=f"Misclassified (n={err.sum()})")
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2"); axes[1].set_xlabel("UMAP-1"); axes[1].set_ylabel("UMAP-2")
    axes[1].legend(fontsize=7, markerscale=2.5, loc="best")
    fig.tight_layout(); fig.savefig(FIG / "feature_space_pca_umap.png", dpi=300); plt.close(fig)

    loadings = pd.DataFrame(pca.components_[:2].T, index=MARKER_NAMES, columns=["PC1", "PC2"])
    centroids = df.groupby("grp")[MARKER_NAMES].mean()
    # distance of each AI group's centroid to the human centroid, per marker sign
    direction = (centroids - centroids.loc["Human (PeerRead)"]).drop("Human (PeerRead)")

    # SHAP by source (model trained on all data; explanatory, not evaluative)
    m = base_model("XGBoost", df.label.values).set_params(**FIXED_XGB).fit(df[MARKER_NAMES].values, df.label.values)
    sv = shap.TreeExplainer(m).shap_values(df[MARKER_NAMES].values)
    shap_by = pd.DataFrame(sv, columns=MARKER_NAMES).groupby(df.grp.values).mean()
    absshap_by = pd.DataFrame(np.abs(sv), columns=MARKER_NAMES).groupby(df.grp.values).mean()

    # per-source mean |SHAP| heatmap
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(shap_by.loc[list(GROUPS)].values, cmap="coolwarm", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(8)); ax.set_xticklabels(MARKER_NAMES, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(list(GROUPS), fontsize=8)
    for i, gname in enumerate(GROUPS):
        for j, mk in enumerate(MARKER_NAMES):
            ax.text(j, i, f"{shap_by.loc[gname, mk]:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Mean SHAP value (log-odds)")
    ax.set_title("Mean signed SHAP contribution of each marker, by source")
    fig.tight_layout(); fig.savefig(FIG / "shap_by_source.png", dpi=300); plt.close(fig)

    save("e05_feature_space", {
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "pca_loadings_pc1_pc2": loadings.to_dict(),
        "marker_means_by_group": centroids.to_dict(orient="index"),
        "difference_from_human_mean": direction.to_dict(orient="index"),
        "mean_signed_shap_by_group": shap_by.to_dict(orient="index"),
        "mean_abs_shap_by_group": absshap_by.to_dict(orient="index"),
        "n_misclassified_oof_r0": int(err.sum()),
        "misclassified_by_source": df[err].source.value_counts().to_dict(),
    })


if __name__ == "__main__":
    main()
