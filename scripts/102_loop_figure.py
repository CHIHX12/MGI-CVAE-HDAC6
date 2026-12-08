import os
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); d = pd.read_csv(f"{P}/results/hard_example_loop_step8.csv"); x = (d.iteration * 8).values
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for col, lab, c in [("test_R2", "loop test set (shrinking)", "#d1495b"), ("train_R2", "train", "#1f6feb"), ("holdout_R2", "untouched hold-out (10%)", "#2a9d8f"), ("ext_R2", "external BindingDB", "gray")]: ax[0].plot(x, d[col].values, label=lab, c=c)
ax[0].axhline(0.985, ls=":", c="k"); ax[0].set_xlabel("test compounds moved into training"); ax[0].set_ylabel("R²"); ax[0].set_ylim(-2.2, 1.05); ax[0].legend(fontsize=8); ax[0].set_title("Worst-test-compound-to-train loop")
r = d.iloc[-1]; ax[1].bar(["loop test\n(reported)", "untouched\nhold-out", "external"], [r.test_R2, r.holdout_R2, max(r.ext_R2, -1)], color=["#d1495b", "#2a9d8f", "gray"]); ax[1].set_title(f"When loop-test R²={r.test_R2:.3f} (train {r.train_R2:.3f})", fontsize=10); ax[1].set_ylabel("R² (external clipped at −1; actual %.2f)" % r.ext_R2)
plt.tight_layout(); plt.savefig(f"{P}/response/Fig_loop_artifact.png", dpi=1200); plt.savefig(f"{P}/response/Fig_loop_artifact.pdf")
