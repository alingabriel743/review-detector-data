"""Regenerate the submitted manuscript's data-dependent figures and tables on the
de-duplicated corpus, using the original plotting code (_orig_paper_figures.py) for
consistent style. Models = classifiers tuned on the manuscript-grouped hold-out training
part (selected params from E01). Also writes Tables 5, 6, 9 (CSV/markdown)."""
import json
import numpy as np
import pandas as pd

from common import FIG, MARKER_NAMES, OUT, load_corpus
import _orig_paper_figures as F
from models import base_model

F.FIG_DIR = FIG / "paper"; F.FIG_DIR.mkdir(exist_ok=True)
F.OUTPUTS_DIR = FIG / "paper"          # no saved JSON there -> functions compute live

df = load_corpus()
tr = np.load(OUT / "holdout_train_idx.npy"); te = np.load(OUT / "holdout_test_idx.npy")
X, y = df[MARKER_NAMES].values, df.label.values
e1 = json.load(open(OUT / "e01_main_cv.json"))
models = {}
for name in F.MODEL_NAMES:
    m = base_model(name, y[tr]).set_params(**e1["holdout"]["results"][name]["params"])
    Xtr = pd.DataFrame(X[tr], columns=MARKER_NAMES) if name == "LightGBM" else X[tr]
    models[name] = m.fit(Xtr, y[tr])
X_test, y_test = X[te], y[te]

for fn in ["fig_dataset_composition", "fig_marker_distributions", "fig_marker_boxplot", "fig_correlation_heatmap", "fig_radar_chart"]:
    getattr(F, fn)(df)
F.fig_roc_curves(models, X_test, y_test)
F.fig_pr_curves(models, X_test, y_test)
F.fig_confusion_matrices(models, X_test, y_test)
F.fig_model_comparison(models, X_test, y_test)
F.fig_shap_importance(models, X_test)
F.fig_shap_beeswarm(models, X_test)
F.fig_feature_importance_comparison(models)

# Table 5: marker stats by class; Table 6: means by source; Table 9: XGBoost gain importance
t5 = df.groupby("label")[MARKER_NAMES].agg(["mean", "std"]).T.unstack()
from scipy import stats
rows = []
for m in MARKER_NAMES:
    h, a = df[df.label == 0][m], df[df.label == 1][m]
    u = stats.mannwhitneyu(h, a)
    d = (a.mean() - h.mean()) / np.sqrt((a.var() + h.var()) / 2)
    rows.append({"marker": m, "human_mean": h.mean(), "human_sd": h.std(), "ai_mean": a.mean(), "ai_sd": a.std(),
                 "delta": a.mean() - h.mean(), "cohens_d": d, "mannwhitney_p": u.pvalue})
t5 = pd.DataFrame(rows); t5.to_csv(OUT / "table5_marker_stats_by_class.csv", index=False)
t6 = df.groupby("source")[MARKER_NAMES].mean().T; t6.to_csv(OUT / "table6_marker_means_by_source.csv")
g = models["XGBoost"].get_booster().get_score(importance_type="gain")
gain = pd.Series({MARKER_NAMES[int(k[1:])]: v for k, v in g.items()}); gain = (gain / gain.sum()).sort_values(ascending=False)
gain.to_csv(OUT / "table9_xgb_gain_importance.csv")
lens = df.groupby("label").n_words.describe()
lens.to_csv(OUT / "table2_word_stats.csv")
print(t5.round(3).to_string()); print(t6.round(3).to_string()); print(gain.round(3).to_string()); print(lens)
