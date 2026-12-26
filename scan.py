from pathlib import Path
import io, zipfile, json, pandas as pd, numpy as np, fitz, pyarrow.parquet as pq, os
from PIL import Image, ImageStat


def partial(head, tail, size):
    # Virtual range reader for the head and central directory of a remote ZIP.
    class R(io.RawIOBase):
        pos = 0

        def seek(self, n, w=0):
            self.pos = [0, self.pos, size][w] + n
            return self.pos

        def tell(self):
            return self.pos

        def seekable(self):
            return True

        def read(self, n=-1):
            a = self.pos
            b = size if n < 0 else min(size, a + n)
            if a >= size - len(t):
                out = t[a - size + len(t) : b - size + len(t)]
            elif b <= len(h):
                out = h[a:b]
            else:
                raise IOError("outside the downloaded intervals")
            self.pos = b
            return out

    h = Path(head).read_bytes()
    t = Path(tail).read_bytes()
    return zipfile.ZipFile(R())


z = partial("startzip", "tailzip", 8693880983)
s = partial("schoolhead", "schooltail", 2877174569)
out = Path("results")
out.mkdir(exist_ok=True)


def save(a, name):
    df = pd.DataFrame(a)
    df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    return df


an = zipfile.ZipFile("anno.zip")
meta = pd.read_csv("yat.csv").set_index("filename", verify_integrity=True)
imgs = {Path(i.filename).name: i for i in z.filelist if not i.is_dir()}
rows = []
lines = []
samples = []


def measure(im, src, name):
    im.load()
    gray = im.convert("L")
    ss = ImageStat.Stat(gray)
    samples.append(
        dict(
            source=src,
            file=name,
            width=im.width,
            height=im.height,
            mode=im.mode,
            mean=round(ss.mean[0], 2),
            std=round(ss.stddev[0], 2),
        )
    )


for fn in an.namelist():
    if fn.endswith("/"):
        continue
    j = json.loads(an.read(fn))
    im = j["images"][0]
    f = im["file_name"]
    a = imgs[f]
    w, h = im["width"], im["height"]
    assert Path(fn).stem == Path(f).stem
    checked = a.header_offset + a.compress_size + 512 < 40000000
    if checked:
        pic = Image.open(io.BytesIO(z.read(a)))
        measure(pic, "YAT", f)
        assert pic.size == (w, h)
    valid = 0
    for b in j["annotations"]:
        x, y, bw, bh = b["bbox"]
        ok = (
            b["category_id"] == 1
            and b["image_id"] == im["id"]
            and bw > 0
            and bh > 0
            and min(x, y) >= 0
            and x + bw <= w
            and y + bh <= h
        )
        valid += ok
        lines.append(
            [
                f,
                b["id"],
                x,
                y,
                bw,
                bh,
                b.get("score"),
                int(bool(str(b.get("text") or "").strip())),
                ok,
            ]
        )
    rows.append(
        dict(
            file=f,
            width=w,
            height=h,
            bytes=a.file_size,
            unit=str(meta.loc[f, "archive_url"]).split("/")[-1],
            n=len(j["annotations"]),
            valid=valid,
            decoded=checked,
        )
    )
df = pd.DataFrame(rows)
assert set(df.file) == set(imgs) and df.file.is_unique
l = pd.DataFrame(
    lines, columns="file id x y width height score text_present valid".split()
)
save(l, "boxes")
df["split"] = "excluded"
groups = (
    df[df.valid > 0].groupby("unit").size().sort_index().sample(frac=1, random_state=42)
)
for u, v in (
    (groups.index[: int(len(groups) * 0.8)], "train"),
    (groups.index[int(len(groups) * 0.8) : int(len(groups) * 0.9)], "val"),
    (groups.index[int(len(groups) * 0.9) :], "test"),
):
    df.loc[df.unit.isin(u) & (df.valid > 0), "split"] = v
save(df, "pages")
print(
    df.describe(),
    df.decoded.sum(),
    df.groupby("split").agg({"unit": "nunique", "file": "size", "valid": "sum"}),
    l.text_present.sum(),
    l.score.describe(),
    (l.score < 0.5).sum(),
    flush=True,
)
for a in s.filelist:
    if a.header_offset + a.compress_size + 512 > 30000000:
        break
    if a.filename.startswith("images/") and a.filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):
        measure(Image.open(io.BytesIO(s.read(a))), "School", Path(a.filename).name)
for i in [2, 3, 4]:
    doc = fitz.open(f"b{i}.pdf")
    print(i, len(doc), len(Path(f"b{i}.txt").read_text(encoding="utf-8-sig")))
    for k in range(min(10, len(doc))):
        pix = doc[k].get_pixmap(dpi=96, colorspace=fitz.csGRAY)
        measure(
            Image.frombytes("L", (pix.width, pix.height), pix.samples),
            "Books",
            f"b{i}-{k+1}",
        )
texts = []
for i, r in enumerate(pq.read_table("hand.parquet").to_pylist()):
    measure(Image.open(io.BytesIO(r["image"]["bytes"])), "Hand", i)
    texts.append(r["text"].strip())
print(len(set(texts)), texts.count(""), np.median(list(map(len, texts))))
t = save(samples, "samples")
print(
    t.groupby("source")
    .agg(
        {
            "file": "size",
            "width": ["min", "median", "max"],
            "height": ["min", "median", "max"],
            "std": "median",
            "mean": "median",
        }
    )
    .to_string()
)
print(t.groupby(["source", "mode"]).size())
# Materialize the matched examples for offline experiments.
dest = Path("examples")
dest.mkdir(exist_ok=True)
for f in df[df.decoded].file:
    (dest / f).write_bytes(z.read(imgs[f]))
    key = Path(f).stem + ".json"
    (dest / key).write_bytes(an.read("jsons 0/" + key))
