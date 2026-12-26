from pathlib import Path
import pandas as pd, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

out = Path("results")
d = pd.read_csv(out / "pages.csv")
b = pd.read_csv(out / "boxes.csv")
t = pd.read_csv(out / "samples.csv")
assert d.groupby("unit").split.nunique().max() == 1 and d.valid.sum() == b.valid.sum()
d["review"] = d.n > 150
d.to_csv(out / "pages.csv", index=False, encoding="utf-8-sig")
d[d.review].sort_values("n", ascending=False).to_csv(out / "review.csv", index=False)
a = b.merge(
    d[["file", "width", "height", "split"]],
    on="file",
    suffixes=("", "_img"),
    validate="many_to_one",
)
for key, dim in zip(["x", "y", "width", "height"], ["width", "height"] * 2):
    a[key] = a[key] / a[dim + "_img"]
assert (a.x + a.width <= 1.000001).all() and (a.y + a.height <= 1.000001).all()
a[["file", "id", "x", "y", "width", "height", "split"]].to_csv(
    out / "relative.csv", index=False, float_format="%.8f"
)
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)


def finish(n):
    plt.tight_layout()
    plt.savefig(out / n, dpi=180)
    plt.close()


fig, ax = plt.subplots(figsize=(9, 3.55))
c = pd.cut(d.n, [0, 30, 60, 90, 120, 150, 630]).value_counts(sort=False)
print(c)
bars = ax.bar(
    ["1–30", "31–60", "61–90", "91–120", "121–150", "151–630"],
    c,
    color=["#295472"] * 5 + ["#ac5229"],
)
ax.bar_label(bars, padding=3)
ax.set_ylim(0, c.max() * 1.19)
ax.set_xlabel("Число областей на странице")
ax.set_ylabel("Страниц")
finish("distribution.png")
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
for ax, r in zip(axes, [d.iloc[0], d.iloc[50]]):
    for v in b[b.file == r.file].itertuples():
        ax.add_patch(
            Rectangle((v.x, v.y), v.width, v.height, ec="#21485e", fc="#d8e7ed", lw=0.8)
        )
    ax.set(
        xlim=(0, r.width),
        ylim=(r.height, 0),
        aspect="equal",
        title=f"{r.width} × {r.height} пикс.   •   {r.n} областей",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
finish("layout.png")
