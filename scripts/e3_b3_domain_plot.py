
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load existing detector results
df = pd.read_csv("results/tables/detector_comparison.csv")

# Keep B3 SelfCheck and grey-box results for the main domains
domains = ["dialogue", "qa", "summarization"]

b3 = df[
    (df["block"] == "B3") &
    (df["subset"].isin(domains))
].copy()

# Prepare domain-wise AUROC data
pivot = b3.pivot(
    index="detector",
    columns="subset",
    values="auroc"
)

pivot = pivot.reindex(columns=domains)
pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]

# Plot
fig, ax = plt.subplots(figsize=(12, 8))

y = np.arange(len(pivot))
bar_height = 0.24

for i, domain in enumerate(domains):
    ax.barh(
        y + (i - 1) * bar_height,
        pivot[domain],
        height=bar_height,
        label=domain.capitalize()
    )

ax.set_yticks(y)
ax.set_yticklabels(pivot.index)
ax.set_xlabel("AUROC")
ax.set_title("B3: SelfCheck and Grey-box Detector Performance by Domain")
ax.set_xlim(0, 1)
ax.axvline(0.5, linestyle="--", linewidth=1, label="Chance level")
ax.legend()
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()

os.makedirs("results/figures", exist_ok=True)
plt.savefig(
    "results/figures/e3_b3_domain_auroc.png",
    dpi=300,
    bbox_inches="tight"
)

print("E3 B3 domain-wise plot saved successfully!")
print(pivot.round(3))

plt.show()
