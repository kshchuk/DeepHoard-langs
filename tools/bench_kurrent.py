#!/usr/bin/env python3
"""A public benchmark for --lang de: keyword search on the held-out Kurrent lines of the Swiss Federal Council minutes.

Data: "Handwritten Text Recognition Test Set: Minutes of the Swiss Federal Council (1848-1903)", T. Hodel et al.,
CC BY 4.0, doi:10.5281/zenodo.4746342 (images.tar.gz + page.zip: 2,751 line images with ground-truth PAGE XML).
It is the held-out benchmark of the Kraken reader dh-unibe/kraken-german-xix-v1 (documents not in its training).

The test set holds single lines from about 2,600 different pages, so pages are put together here: the lines, in a fixed
shuffled order, are stacked 20 to a synthetic page (white margins, exact line boxes). Queries are 40 capitalised words
of the ground truth (German capitalises every noun, so not only names), sampled from the words of 6+ letters on 3 to
12 synthetic pages. A pair (page, word) is positive when the ground truth of that page has the word (or the word with
an ending of up to three letters), negative when the page does not have it at all; pages where it is only part of a
longer word (a compound) are left out. That is a keyword search, not a surname search, but it measures the same
thing: does the reader find the word on the page and does the recogniser confirm it.

    python tools/bench_kurrent.py prepare --src <unpacked dir> --out bench/kurrent
    python -m deephoard.search --lang de --queries bench/kurrent/queries.txt --pages bench/kurrent/pages \\
        --boxes bench/kurrent/boxes.jsonl --name federal --key federal --out bench/kurrent/run --no-profile
    python tools/bench_kurrent.py score --bench bench/kurrent --run bench/kurrent/run [--weights data/weights_de.json]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

NS = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def read_line(xml: Path):
    root = ET.parse(xml).getroot()
    page = root.find("p:Page", NS)
    tl = page.find(".//p:TextLine", NS)
    pts = [tuple(int(float(v)) for v in xy.split(",")) for xy in tl.find("p:Coords", NS).get("points").split()]
    text = "".join(tl.find("p:TextEquiv/p:Unicode", NS).itertext()).strip()
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return page.get("imageFilename"), (min(xs), min(ys), max(xs), max(ys)), text


def prepare(a):
    from PIL import Image
    xmls = sorted(x for x in a.src.rglob("*.xml") if not x.name.startswith("._"))  # no macOS resource forks
    imgs = {p.name: p for p in a.src.rglob("*.jpg") if not p.name.startswith("._")}
    lines = []
    for x in xmls:
        name, bb, text = read_line(x)
        if name in imgs and text:
            lines.append((name, bb, text))
    random.Random(a.seed).shuffle(lines)
    out = a.out
    (out / "pages").mkdir(parents=True, exist_ok=True)
    gt, boxes = {}, []
    for k in range(0, len(lines), a.per_page):
        chunk = lines[k:k + a.per_page]
        crops = []
        for name, (x0, y0, x1, y1), text in chunk:
            im = Image.open(imgs[name]).convert("L")
            crops.append((im.crop((max(0, x0 - 6), max(0, y0 - 6), min(im.width, x1 + 6), min(im.height, y1 + 6))), text))
        W = max(c.width for c, _ in crops) + 80
        H = sum(c.height + 24 for c, _ in crops) + 80
        page = Image.new("L", (W, H), 255)
        y, bbs = 40, []
        for c, _ in crops:
            page.paste(c, (40, y))
            bbs.append({"bbox": [46, y + 6, 40 + c.width - 6, y + c.height - 6]})
            y += c.height + 24
        pid = f"p{k // a.per_page:04d}"
        page.save(out / "pages" / f"{pid}_F.png")
        boxes.append({"image": f"{pid}_F.png", "lines": bbs})
        gt[pid] = [t for _, t in crops]
    with (out / "boxes.jsonl").open("w", encoding="utf-8") as fh:
        for r in boxes:
            fh.write(json.dumps(r) + "\n")
    df = Counter()
    for pid, ts in gt.items():
        df.update({w for t in ts for w in WORD.findall(t) if len(w) >= 6 and w[0].isupper()})
    queries = sorted(w for w, n in df.items() if 3 <= n <= 12)
    if a.max_queries and len(queries) > a.max_queries:
        queries = sorted(random.Random(a.seed).sample(queries, a.max_queries))
    (out / "queries.txt").write_text("\n".join(queries) + "\n", encoding="utf-8")
    def label(q, ts):
        """True: the word itself or with an ending of up to 3 letters; None (left out): only inside a longer word,
        e.g. a compound, which the search finds too; False: nowhere on the page."""
        q = q.lower()
        ws = {w.lower() for t in ts for w in WORD.findall(t)}
        if any(w.startswith(q) and len(w) - len(q) <= 3 for w in ws):
            return True
        return None if any(q in w for w in ws) else False
    pairs = [{"page": pid, "query": q, "pos": label(q, ts)} for pid, ts in gt.items() for q in queries]
    (out / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    (out / "gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=0), encoding="utf-8")
    npos = sum(p["pos"] is True for p in pairs)
    nout = sum(p["pos"] is None for p in pairs)
    print(f"{len(lines)} lines -> {len(gt)} pages; {len(queries)} queries; {len(pairs) - nout} pairs, {npos} positive "
          f"({nout} left out: the word only inside a longer one) -> {out}")


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    r, rank_sum = 0, 0.0
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def score(a):
    pairs = json.loads((a.bench / "pairs.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deephoard.langs import LANGS
    lang = LANGS[getattr(a, "lang", "de")]
    got = defaultdict(dict)
    for f in a.run.glob("*.jsonl"):
        if f.name.endswith(".listB.jsonl"):
            continue
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            got[f.stem][r["frame"]] = r["score"]
    queries = {p["query"] for p in pairs}
    from deephoard.search import safe_name
    vals = []
    for p in pairs:
        if p["pos"] is None:
            continue
        s = got.get(safe_name(p["query"]), {}).get(p["page"])
        vals.append((-1e9 if s is None else s, p["pos"]))
    pos = [v for v, y in vals if y]
    neg = sorted((v for v, y in vals if not y), reverse=True)
    out = {"pairs": len(vals), "positive": len(pos), "queries": len(queries), "auc": round(auc(pos, neg), 4)}
    w = json.loads(Path(a.weights or lang.weights).read_text(encoding="utf-8"))
    for name in ("threshold_5pct", "threshold_2pct"):
        t = float(w[name])
        out[f"recall_at_shipped_{name[10:]}"] = round(100 * sum(v >= t for v in pos) / len(pos), 1)
        out[f"false_alarms_at_shipped_{name[10:]}"] = round(100 * sum(v >= t for v in neg) / len(neg), 2)
    for fa in (0.02, 0.05):
        t = neg[max(0, int(fa * len(neg)) - 1)]
        out[f"own_threshold_{int(fa * 100)}pct"] = round(t, 4)
        out[f"recall_at_own_{int(fa * 100)}pct"] = round(100 * sum(v >= t for v in pos) / len(pos), 1)
    print(json.dumps(out, indent=1))
    (a.run / "bench_score.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", type=Path, required=True, help="folder with the unpacked page.zip and images.tar.gz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-page", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-queries", type=int, default=40, help="a random sample of the eligible words (0 = all)")
    s = sub.add_parser("score")
    s.add_argument("--bench", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--weights", type=Path, default=None)
    s.add_argument("--lang", default="de", help="whose weights hold the shipped thresholds (de; frk for bench_fraktur)")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else score(a)


if __name__ == "__main__":
    main()
