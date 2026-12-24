"""E16b — marker XGBoost (nested-tuned) on the identical split used for DistilBERT in E16."""
import numpy as np
from common import MARKER_NAMES, RANDOM_SEED, grouped_folds, load_corpus, metrics, save
from e03_generator_holdout import SCENARIOS
from models import tuned
df = load_corpus(); y = df.label.values; X = df[MARKER_NAMES].values; g = df.group.values
human = df[df.label == 0]; a, b = grouped_folds(human, 5, RANDOM_SEED)[0]
h_tr, h_te = human.index[a].values, human.index[b].values
res = {}
for name, held in SCENARIOS.items():
    hg = set(df[df.source.isin(held)].group)
    ai_tr = df.index[(df.label == 1) & ~df.source.isin(held) & ~df.group.isin(hg)].values
    ai_te = df.index[df.source.isin(held)].values
    tr = np.concatenate([h_tr, ai_tr]); te = np.concatenate([h_te, ai_te])
    m, _ = tuned("XGBoost", X[tr], y[tr], g[tr]); p = m.predict_proba(X[te])[:, 1]; mm = metrics(y[te], p)
    res[name] = {"recall_held_out": float((p[len(h_te):] >= .5).mean()), "fpr": mm["fpr"], "auc_roc": mm["auc_roc"]}
    print(name, res[name], flush=True)
save("e16b_markers_same_split", res)
