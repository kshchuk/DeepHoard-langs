"""A CTC line reader as the large recogniser (--lang frk: German Fraktur print).

No public TrOCR reads Fraktur, so the verifier for frk is Folio Fraktur Line (foliokestrel/folio-fraktur-line,
weights CC BY-SA 4.0, code Apache-2.0): a small CNN + BiLSTM CTC reader trained on the DTA19 lines of GT4HistOCR,
0.74 % CER on held-out authors. It is independent of the Kraken reader that locates the surname.

It keeps the Engine interface that search.FastSearch uses (tok, tw, th, encode, score). score() is the best-path
CTC log-probability of the surname anywhere in the crop (free start and end, the same keyword Viterbi as the keyword
pass, with the language's letter folding): near 0 when the reader sees the word, far below 0 when it does not. The
text before the surname (the TrOCR prefix) is not used.

The model class below follows reader.py of that repository (Apache-2.0) so that its safetensors weights load."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from . import v3core as V
from .ctc import NEG, viterbi_lines

HEIGHT, MARGIN, STRIDE = 40, 8, 4


class LineReader(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        blocks, ch = [], 1
        for feat, pool in [(32, (2, 2)), (64, (2, 2)), (96, (2, 1)), (128, (2, 1))]:
            blocks += [nn.Conv2d(ch, feat, 3, padding=1, bias=False), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
                       nn.MaxPool2d(pool)]
            ch = feat
        blocks += [nn.Conv2d(ch, 160, (2, 1)), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*blocks)
        self.sequence = nn.LSTM(160, 160, num_layers=2, dropout=.15, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(320, classes)

    def forward(self, line: torch.Tensor) -> torch.Tensor:  # 1 x 1 x 40 x W -> T x classes (log-probabilities)
        steps = line.shape[-1] // STRIDE
        x = self.features(nn.functional.pad(line, (0, 32))).squeeze(2).transpose(1, 2)[:, :steps, :]
        y, _ = self.sequence(x)
        return self.classifier(y)[0].log_softmax(-1)


def pixels(im: Image.Image) -> torch.Tensor:
    gray = ImageOps.autocontrast(im.convert("L"), cutoff=0.5)
    w = max(4, min(4096, round(gray.width * HEIGHT / max(1, gray.height))))
    ink = (255.0 - np.asarray(gray.resize((w, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32)) / 255.0
    return torch.from_numpy(np.pad(ink, ((0, 0), (MARGIN, MARGIN))))[None, None]


class CtcVerifier:
    tw, th = 1, 1  # engine.crop pads a crop only when it is narrower than tw / th: lines keep their shape

    def __init__(self, model_path: Path):
        model_path = Path(model_path)
        if not (model_path / "model.safetensors").exists():
            raise SystemExit(f"Fraktur verifier not found: {model_path} (run tools/get_lang_models.py frk)")
        from safetensors.torch import load_file
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        if cfg.get("format") != "folio-fraktur-line-v1" or cfg.get("height") != HEIGHT:
            raise SystemExit(f"unknown verifier format in {model_path / 'config.json'}")
        alphabet = cfg["alphabet"]
        self.c2i = {c: i + 1 for i, c in enumerate(alphabet)}  # 0 = blank
        self.C = len(alphabet) + 1
        self.net = LineReader(self.C)
        self.net.load_state_dict(load_file(str(model_path / "model.safetensors")))
        self.net.eval()
        self.tok = lambda text: SimpleNamespace(input_ids=list(text))  # search trims long prefixes by this length
        self.t_enc = self.t_dec = 0.0
        self.n_enc = self.n_dec = 0

    @torch.no_grad()
    def encode(self, ims: list[Image.Image]) -> list[torch.Tensor]:
        t0 = time.time()
        out = [self.net(pixels(im)) for im in ims]
        self.t_enc += time.time() - t0
        self.n_enc += len(ims)
        return out

    @torch.no_grad()
    def score(self, enc: list[torch.Tensor], items: list[tuple[int, str, int, int]]) -> list[float]:
        """items: (crop index into enc, text ending with the surname, c0, c1) -> best-path log p of text[c0:c1]."""
        t0 = time.time()
        res = [NEG] * len(items)
        by_line = defaultdict(list)
        for k, (li, text, c0, c1) in enumerate(items):
            e = V.ext_of(text[c0:c1], self.c2i)
            if e:
                by_line[li].append((k, e))
        for li, ks in by_line.items():
            best, _, _ = viterbi_lines(enc[li][None], [e for _, e in ks], self.C, torch.device("cpu"))
            for (k, _), v in zip(ks, best[0].tolist()):
                res[k] = float(v)
        self.t_dec += time.time() - t0
        self.n_dec += len(items)
        return res
