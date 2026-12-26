"""Train on Foximaz handwriting crops. No YAT-19 transcriptions are assumed."""

from predict import ROOT, estimate, features
import io, json, hashlib, urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

cfg = json.loads((ROOT / "config.json").read_text())
path = ROOT / "hand.parquet"
if not path.exists():
    urllib.request.urlretrieve(cfg["source"], path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
rows = pq.read_table(path).to_pylist()
X, y, labels, seen, indices = [], [], [], set(), []
for i, row in enumerate(rows):
    text = (row["text"] or "").strip()
    raw = row["image"]["bytes"]
    digest = hashlib.sha256(raw).digest()
    if not text or digest in seen:
        continue
    seen.add(digest)
    with Image.open(io.BytesIO(raw)) as im:
        X.append(features(im, cfg))
    labels.append(text.casefold())
    y.append(len(text))
    indices.append(i)

X, y, labels = map(np.array, (X, y, labels))


def split(ids, fraction):
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=fraction, random_state=cfg["seed"]
    )
    a, b = next(splitter.split(ids, groups=labels[ids]))
    return ids[a], ids[b]


rest, test = split(np.arange(len(y)), cfg["test_fraction"])
train, val = split(rest, cfg["validation_fraction_of_rest"])
assert len(set(labels[train]) & set(labels[val])) == 0
assert not set(labels[test]) & set(labels[rest])
print(len(rows), len(y), len(train), len(val), len(test))
out = ROOT / "results"
out.mkdir(exist_ok=True)
metrics = []


def record(name, part, ids, pred):
    err = np.abs(pred - y[ids])
    metrics.append(
        [
            name,
            part,
            len(ids),
            err.mean(),
            np.sqrt(np.mean(err**2)),
            100 * np.mean(err <= 2),
        ]
    )
    return err.mean()


for part, ids in [("val", val), ("test", test)]:
    record("median", part, ids, np.full(len(ids), round(np.median(y[train]))))
for k in [1, 6]:
    x = X[:, :k]
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    candidates = []
    for alpha in cfg["alphas"]:
        reg = Ridge(alpha=alpha).fit(z[train], y[train])
        m = dict(
            height=cfg["height"],
            threshold=cfg["threshold"],
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=reg.coef_.tolist(),
            offset=float(reg.intercept_),
        )
        score = record(f"ridge{k}_{alpha}", "val", val, estimate(x[val], m))
        candidates.append((score, alpha, m))
    _, alpha, model = min(candidates)
    pred = estimate(x[test], model)
    record(f"ridge{k}_{alpha}", "test", test, pred)

(ROOT / "weights.json").write_text(json.dumps(model, indent=2))
df = pd.DataFrame(
    metrics, columns=["method", "split", "n", "MAE", "RMSE", "within2_pct"]
)
print(df.round(3))
df.to_csv(out / "metrics.csv", index=False, float_format="%.5f")
res = pd.DataFrame(
    dict(
        row=np.array(indices)[test],
        actual=y[test],
        predicted=pred,
        error=abs(pred - y[test]),
    )
)
ex = res.sort_values(["error", "row"]).iloc[[0, len(test) // 2, -2, -1]]
print(ex, "median", np.median(y[train]))
ex.to_csv(out / "examples.csv", index=False)
for i in ex.row:
    (ROOT / f"example_{i}.png").write_bytes(rows[i]["image"]["bytes"])
