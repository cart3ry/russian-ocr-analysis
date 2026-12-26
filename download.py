from pathlib import Path
import urllib.request as ur, shutil


def get(name, url, segment=None):
    if Path(name).is_file():
        return
    print(name, flush=True)
    req = ur.Request(url, headers={"Range": "bytes=" + segment} if segment else {})
    with ur.urlopen(req, timeout=180) as r, open(name + ".tmp", "wb") as f:
        if segment and r.status != 206:
            raise IOError("Range not supported")
        shutil.copyfileobj(r, f)
    Path(name + ".tmp").replace(name)


get(
    "anno.zip",
    "https://huggingface.co/datasets/konstantinkozhin/YAT-19/resolve/main/jsons/jsons%200.zip",
)
get(
    "b2.pdf",
    "https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr/resolve/main/books-pdf-plaintext/pdf/afanasjev-chuzhbinskij_a_s.peterburgskie_igroki.pdf",
)
get(
    "b3.pdf",
    "https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr/resolve/main/books-pdf-plaintext/pdf/afanasjev-chuzhbinskij_a_s.sosedka.pdf",
)
get(
    "b4.pdf",
    "https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr/resolve/main/books-pdf-plaintext/pdf/ahsharumov_n_d.mandarin.pdf",
)
get(
    "b2.txt",
    "https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr/resolve/main/books-pdf-plaintext/txt/afanasjev-chuzhbinskij_a_s.peterburgskie_igroki.txt",
)
get(
    "b3.txt",
    "https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr/resolve/main/books-pdf-plaintext/txt/afanasjev-chuzhbinskij_a_s.sosedka.txt",
)
get(
    "b4.txt",
    "https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr/resolve/main/books-pdf-plaintext/txt/ahsharumov_n_d.mandarin.txt",
)
base = "https://huggingface.co/datasets/"
yat = base + "konstantinkozhin/YAT-19/resolve/main/"
get("yat.csv", yat + "metadata.csv")
get("startzip", yat + "Images/images%200.zip", "0-39999999")
get("tailzip", yat + "Images/images%200.zip", "8692880983-8693880982")
school = base + "ai-forever/school_notebooks_RU/resolve/main/images.zip"
get("schoolhead", school, "0-29999999")
get("schooltail", school, "2876174569-2877174568")
get(
    "hand.parquet",
    base + "Foximaz/russian_ocr_small/resolve/main/handwriting/test-00000.parquet",
)
