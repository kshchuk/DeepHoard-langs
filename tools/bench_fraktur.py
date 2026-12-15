#!/usr/bin/env python3
"""A public benchmark for --lang frk: keyword search on 19th-century German Fraktur print.

Data: GT4HistOCR (U. Springmann, C. Reul, S. Dipper, J. Baiter, 2018; CC BY 4.0 on Zenodo, CC BY-SA 4.0 in its
README; doi:10.5281/zenodo.1344132), subcorpus dta19: printed lines of first editions from the Deutsches
Textarchiv, as line images (*.nrm.png) with diplomatic transcriptions (*.gt.txt). Only the seven works whose authors the
verifier (Folio Fraktur Line) held out of its training are used: Wackenroder 1797, Jean Paul 1804, Clauren 1827,
Menzel 1828, Börne 1832, Lenau 1832, Storm 1852. The Kraken reader was trained on Austrian newspapers, not on DTA.

As in bench_kurrent.py, a fixed random sample of lines is stacked 20 to a synthetic page with exact line boxes.
Queries are capitalised words of 6+ letters (names and nouns: German capitalises every noun) found on 3 to 12
pages, a fixed random sample, written as a user types them (long s as s, the r rotunda as r, a / o / u with a
superscript e as ä / ö / ü, the Fraktur J before a consonant as I); the transcriptions are compared the same way. Positive: the page has the word (or the word with
an ending of up to three letters); left out: the word only inside a longer one; negative otherwise.

The dta19 archive is 3 GB inside the 4 GB GT4HistOCR.tar; only the seven works are needed, so stream it:

    curl -L -r 1024-3082499556 "https://zenodo.org/records/1344132/files/GT4HistOCR.tar?download=1" | bzip2 -dc \\
        | tar -xf - --include '*1797-wackenroder_herzensergiessungen*' --include '*1804-paul_flegeljahre01*' \\
          --include '*1827-clauren_liebe*' --include '*1828-menzel_literatur01*' --include '*1832-boerne_paris01*' \\
          --include '*1832-lenau_gedichte*' --include '*1852-storm_gedichte*'
    python tools/bench_fraktur.py prepare --src <that folder> --out bench/fraktur
    python -m deephoard.search --lang frk --queries bench/fraktur/queries.txt --pages bench/fraktur/pages \\
        --boxes bench/fraktur/boxes.jsonl --name dta --key dta --out bench/fraktur/run --no-profile
    python tools/bench_kurrent.py score --lang frk --bench bench/fraktur --run bench/fraktur/run
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
WORKS = ("1797-wackenroder_herzensergiessungen", "1804-paul_flegeljahre01", "1827-clauren_liebe",
         "1828-menzel_literatur01", "1832-boerne_paris01", "1832-lenau_gedichte", "1852-storm_gedichte")


def plain(s: str) -> str:
    """As typed today: ſ -> s, ꝛ -> r, a / o / u with a superscript e -> ä / ö / ü, other combining marks dropped,
    the Fraktur J before a consonant -> I (Jtalien -> Italien)."""
    s = unicodedata.normalize("NFD", s.replace("ſ", "s").replace("ꝛ", "r"))
    s = re.sub("([aouAOU])\u0364", lambda m: m.group(1) + "\u0308", s)
    s = unicodedata.normalize("NFC", "".join(c for c in s if not unicodedata.combining(c) or c == "\u0308"))
    return re.sub(r"\bJ(?=[^aeiouäöüy\W])", "I", s)


def prepare(a):
    from PIL import Image
    lines = []
    for png in sorted(a.src.rglob("*.png")):
        if png.name.startswith("._") or not any(w in str(png) for w in WORKS):
            continue
        gt = png.with_name(png.name.split(".")[0] + ".gt.txt")  # 00001.nrm.png -> 00001.gt.txt
        if gt.exists():
            text = gt.read_text(encoding="utf-8").strip()
            if text:
                lines.append((png, text))
    random.Random(a.seed).shuffle(lines)
    lines = lines[:a.max_lines]
    out = a.out
    (out / "pages").mkdir(parents=True, exist_ok=True)
    gt, boxes = {}, []
    for k in range(0, len(lines), a.per_page):
        chunk = lines[k:k + a.per_page]
        crops = [(Image.open(p).convert("L"), t) for p, t in chunk]
        W = max(c.width for c, _ in crops) + 80
        H = sum(c.height + 24 for c, _ in crops) + 80
        page = Image.new("L", (W, H), 255)
        y, bbs = 40, []
        for c, _ in crops:
            page.paste(c, (40, y))
            bbs.append({"bbox": [40, y, 40 + c.width, y + c.height]})
            y += c.height + 24
        pid = f"p{k // a.per_page:04d}"
        page.save(out / "pages" / f"{pid}_F.png")
        boxes.append({"image": f"{pid}_F.png", "lines": bbs})
        gt[pid] = [t for _, t in crops]
    with (out / "boxes.jsonl").open("w", encoding="utf-8") as fh:
        for r in boxes:
            fh.write(json.dumps(r) + "\n")
    words = {pid: {w for t in ts for w in WORD.findall(plain(t))} for pid, ts in gt.items()}
    df = Counter()
    for ws in words.values():
        df.update({w for w in ws if len(w) >= 6 and w[0].isupper()})
    queries = sorted(w for w, n in df.items() if 3 <= n <= 12)
    if a.max_queries and len(queries) > a.max_queries:
        queries = sorted(random.Random(a.seed).sample(queries, a.max_queries))
    (out / "queries.txt").write_text("\n".join(queries) + "\n", encoding="utf-8")

    def label(q, ws):
        q = q.lower()
        ws = {w.lower() for w in ws}
        if any(w.startswith(q) and len(w) - len(q) <= 3 for w in ws):
            return True
        return None if any(q in w for w in ws) else False
    pairs = [{"page": pid, "query": q, "pos": label(q, words[pid])} for pid in gt for q in queries]
    (out / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    (out / "gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=0), encoding="utf-8")
    npos = sum(p["pos"] is True for p in pairs)
    nout = sum(p["pos"] is None for p in pairs)
    print(f"{len(lines)} lines -> {len(gt)} pages; {len(queries)} queries; {len(pairs) - nout} pairs, {npos} positive "
          f"({nout} left out: the word only inside a longer one) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", type=Path, required=True, help="folder with the extracted dta19 works")
    p.add_argument("--out", type=Path, default=Path("bench/fraktur"))
    p.add_argument("--per-page", type=int, default=20)
    p.add_argument("--max-lines", type=int, default=2800, help="a fixed random sample of the lines")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-queries", type=int, default=40, help="a random sample of the eligible words (0 = all)")
    a = ap.parse_args()
    prepare(a)


if __name__ == "__main__":
    main()
