"""Figure for the corrected semantic evidence retrieval evaluation (E09)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FIG, OUT

e = json.load(open(OUT / "e09_retrieval.json"))
ch = e["corrected_holdout"]; lk = e["leakage_check_full_index"]
plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ks = [1, 5, 10]
for lab, c in [("human", "#4C72B0"), ("ai", "#DD8452")]:
    ax[0].plot(ks, [100 * ch[lab][f"p@{k}"] for k in ks], "o-", c=c, label=f"{'Human' if lab=='human' else 'AI-generated'} queries (n={ch[lab]['n']})")
ax[0].set_xticks(ks); ax[0].set_xlabel("K"); ax[0].set_ylabel("Precision@K (%)"); ax[0].set_ylim(60, 100)
ax[0].set_title("(a) Same-class share among top-K"); ax[0].legend(fontsize=8)
names = ["Top-1", "P@5", "Hit@5", "MRR×100"]
vals_h = [ch["human"]["p@1"], ch["human"]["p@5"], ch["human"]["hit@5"], ch["human"]["rr"]]
vals_a = [ch["ai"]["p@1"], ch["ai"]["p@5"], ch["ai"]["hit@5"], ch["ai"]["rr"]]
x = range(len(names)); w = 0.38
ax[1].bar([i - w / 2 for i in x], [100 * v for v in vals_h], w, label="Human", color="#4C72B0")
ax[1].bar([i + w / 2 for i in x], [100 * v for v in vals_a], w, label="AI-generated", color="#DD8452")
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(names); ax[1].set_ylim(60, 100); ax[1].set_ylabel("%")
ax[1].set_title("(b) Retrieval metrics by query class"); ax[1].legend(fontsize=8)
cmp = [("Full index,\nself excluded", lk["exclude_self_only"]["p@1"]),
       ("Full index,\nsame manuscript\nexcluded", lk["exclude_same_manuscript"]["p@1"]),
       ("Grouped:\ntraining index,\nhold-out queries", ch["macro"]["p@1"])]
ax[2].bar(range(3), [100 * v for _, v in cmp], color=["#bbbbbb", "#8c8c8c", "#55A868"])
for i, (_, v) in enumerate(cmp):
    ax[2].text(i, 100 * v + 0.6, f"{100 * v:.1f}%", ha="center", fontsize=9)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels([n for n, _ in cmp], fontsize=8); ax[2].set_ylim(60, 100)
ax[2].set_ylabel("Class-balanced top-1 agreement (%)"); ax[2].set_title("(c) Effect of manuscript-level leakage")
fig.tight_layout(); fig.savefig(FIG / "retrieval_eval.png", dpi=300)
print("ok")
