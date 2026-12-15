#!/usr/bin/env python3
"""Download the models of the languages other than Russian (--lang pl / de / frk) and build their recognisers.

    python tools/get_lang_models.py pl de frk         # run with the python of the main environment

For each language:
  * the Kraken reader (the small CTC model that locates a surname), into <models>/kraken/;
  * a TrOCR recogniser (the large model that verifies it): a public base model plus a LoRA adapter fine-tuned on
    Galician documents, merged into one model folder <models>/verifier-<lang> (W += B @ A * alpha / r; no peft needed).

    pl  reader     McCATMuS_nfd_nofix_V1 (A. Chagué, CC BY 4.0, doi:10.5281/zenodo.13788177): Latin-script
                   handwriting, print and typescript, 16th - 21st century
        recogniser meldynamics/polish-metrical-htr-experimental (Apache-2.0)
                   + slawa188/trocr-polish-latin-cursive-galicia-lora (Apache-2.0)
    de  reader     dh-unibe/kraken-german-xix-v1 (University of Bern, MIT): German Kurrent, 19th century
        recogniser dh-unibe/trocr-kurrent (University of Bern, MIT) + slawa188/trocr-kurrent-galicia-lora (MIT)
    frk reader     austriannewspapers (UB Mannheim, CC BY-SA 4.0, doi:10.5281/zenodo.7933402): German Fraktur
                   print of the 19th century, trained on Austrian newspapers
        recogniser foliokestrel/folio-fraktur-line (weights CC BY-SA 4.0): a small CTC line reader trained on the
                   DTA19 lines of GT4HistOCR, used as is (no TrOCR reads Fraktur; deephoard/ctc_verifier.py)

Every file is pinned to a revision and checked against its SHA-256. About 2.5 GB for pl, 1.4 GB for de and 22 MB for frk are
downloaded; the recogniser folders take as much again. The downloaded base models are kept in the Hugging Face cache
(delete them there after the merge if space is short).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deephoard import config  # noqa: E402

KRAKEN = {
    "pl": {"url": "https://zenodo.org/records/13788177/files/McCATMuS_nfd_nofix_V1.mlmodel?download=1",
           "file": "McCATMuS_nfd_nofix_V1.mlmodel",
           "sha256": "dfb911ba25fd11f93efc1b0c340957162981ecfdaac0ee1e26793d491f770244"},
    "de": {"repo": "dh-unibe/kraken-german-xix-v1", "revision": "d407877b67e2ea79e4e69e53bcbebcbb75718135",
           "file": "kraken-german-xix-v1.mlmodel",
           "sha256": "7af3d4a0eb1a778c3b8c7f9bab86ed656a2eb235470f972193918db35fa2ece6"},
    "frk": {"url": "https://zenodo.org/records/7933402/files/austriannewspapers.mlmodel?download=1",
            "file": "austriannewspapers.mlmodel",
            "sha256": "376a3aa7af40161913bfbf25a799943ca1497cb9360f2cc18e6f3ea0e7feb069"},
}
VERIFIER = {
    "pl": {"base": ("meldynamics/polish-metrical-htr-experimental", "3472a1eec9041143aff8218ba6950ea6d2d2a3f2",
                    "34b651452fc0f015b6b03a2faee50fb1b6d2c6595e5c542066fc3c7d6dd8ac01"),
           "lora": ("slawa188/trocr-polish-latin-cursive-galicia-lora", "dc29be3ee5e30ed5903011e171959f1d5801f3fb",
                    "acd4f81541b3ae52a0e7ae88452daddfec939333efde64cd115fbe42dac1e0be")},
    "de": {"base": ("dh-unibe/trocr-kurrent", "2882072ac68f7aa09353a71092ebd5510f4b82cd",
                    "7752d0843f90ff1933663eabd3182ac0b8f18f5e09edd23de0a3d96e76f42ddf"),
           "lora": ("slawa188/trocr-kurrent-galicia-lora", "333b1b475a24e955053e34f81e498130b2324596",
                    "98e9fd5d1ec009e5cdf253fcbe91906fb6c806135cc5d752e0eb03f3c43e88f5")},
}
CTC_VERIFIER = {  # a CTC line reader used as is: file -> SHA-256
    "frk": ("foliokestrel/folio-fraktur-line", "c149237ad9a4d31adef5878f3d76e9dbaaa02aba",
            {"model.safetensors": "e028929997020047c592aaa64c0b01808ee6e2288bb3627bcb77077ff67c23c4",
             "config.json": "c621aeac838fe89e16d4d25c6e801a4afc4080ff352e188f59536ddeb8be8224",
             "LICENSE": "28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5",
             "NOTICE.md": "015ac76f7d59752b53e32e9ba6689f3593a6b9de17393c47158d0289c4ed46f8"}),
}
BASE_FILES = ["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
              "processor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
              "vocab.json", "merges.txt", "sentencepiece.bpe.model"]
LORA_FILES = ["adapter_config.json", "adapter_model.safetensors", "processor_config.json", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(p: Path, want: str):
    got = sha256(p)
    if got != want:
        p.unlink(missing_ok=True)
        sys.exit(f"{p.name}: SHA-256 {got} is not the pinned {want}; the file was deleted, nothing else changed")


def snapshot(repo: str, revision: str, files: list[str], weights_sha: str) -> Path:
    from huggingface_hub import HfApi, hf_hub_download
    have = {s.rfilename for s in HfApi().model_info(repo, revision=revision).siblings}
    path = None
    for f in files:
        if f in have:
            path = Path(hf_hub_download(repo, f, revision=revision)).parent
    weights = path / ("model.safetensors" if (path / "model.safetensors").exists() else "adapter_model.safetensors")
    check(weights.resolve(), weights_sha)
    return path


def get_kraken(lang: str):
    k = KRAKEN[lang]
    dst = config.MODELS / "kraken" / k["file"]
    if dst.exists() and sha256(dst) == k["sha256"]:
        print(f"[{lang}] reader {dst.name}: already there")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if "url" in k:
        print(f"[{lang}] reader {dst.name} from Zenodo")
        req = urllib.request.Request(k["url"], headers={"User-Agent": "DeepHoard (get_lang_models.py)"})
        with urllib.request.urlopen(req) as r, dst.open("wb") as fh:
            shutil.copyfileobj(r, fh)
    else:
        from huggingface_hub import hf_hub_download
        print(f"[{lang}] reader {dst.name} from {k['repo']}")
        shutil.copy(hf_hub_download(k["repo"], k["file"], revision=k["revision"]), dst)
    check(dst, k["sha256"])


def merge(base: Path, lora: Path, out: Path):
    """W += B @ A * alpha / r (alpha / sqrt(r) for rsLoRA) on the base's weights; the adapter's tokenizer and image
    processor files win over the base's."""
    import torch
    from safetensors.torch import load_file
    from transformers import VisionEncoderDecoderModel
    cfg = json.loads((lora / "adapter_config.json").read_text(encoding="utf-8"))
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    model = VisionEncoderDecoderModel.from_pretrained(str(base), torch_dtype=torch.float32)
    sd = load_file(str(lora / "adapter_model.safetensors"))
    mods = dict(model.named_modules())
    params = dict(model.named_parameters())
    n = 0
    for k in sorted(sd):
        name = k.removeprefix("base_model.model.")
        if ".lora_A." in name:
            W = mods[name.split(".lora_A.")[0]].weight
            B = sd[k.replace(".lora_A.", ".lora_B.")].float()
            with torch.no_grad():
                W += (B @ sd[k].float()).reshape(W.shape) * scale
            n += 1
        elif ".lora_B." not in name:
            name = name.replace(".modules_to_save.default", "")
            if name not in params:
                sys.exit(f"adapter tensor {k} has no place in {base.name}")
            with torch.no_grad():
                params[name].copy_(sd[k].to(params[name].dtype))
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    for src in (base, lora):
        for f in src.iterdir():
            if f.suffix in (".json", ".txt", ".model") and f.name not in ("config.json", "adapter_config.json"):
                shutil.copy(f.resolve(), out / f.name)
    (out / "merged_from.json").write_text(json.dumps({"base": str(base), "lora": str(lora), "pairs": n, "scale": scale},
                                                     indent=1), encoding="utf-8")
    print(f"merged {n} LoRA pairs (r={r}, alpha={alpha}) -> {out}")


def get_ctc_verifier(lang: str):
    repo, revision, files = CTC_VERIFIER[lang]
    out = config.MODELS / f"verifier-{lang}"
    if all((out / f).exists() and sha256(out / f) == s for f, s in files.items()):
        print(f"[{lang}] recogniser {out}: already there")
        return
    from huggingface_hub import hf_hub_download
    print(f"[{lang}] recogniser: {repo}")
    out.mkdir(parents=True, exist_ok=True)
    for f, s in files.items():
        shutil.copy(hf_hub_download(repo, f, revision=revision), out / f)
        check(out / f, s)


def get_verifier(lang: str):
    if lang in CTC_VERIFIER:
        return get_ctc_verifier(lang)
    v = VERIFIER[lang]
    out = config.MODELS / f"verifier-{lang}"
    if (out / "merged_from.json").exists() and (out / "model.safetensors").exists():
        print(f"[{lang}] recogniser {out}: already there")
        return
    print(f"[{lang}] recogniser: {v['base'][0]} + {v['lora'][0]}")
    base = snapshot(v["base"][0], v["base"][1], BASE_FILES, v["base"][2])
    lora = snapshot(v["lora"][0], v["lora"][1], LORA_FILES, v["lora"][2])
    merge(base, lora, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("langs", nargs="+", choices=sorted(KRAKEN))
    a = ap.parse_args()
    for lang in a.langs:
        get_kraken(lang)
        get_verifier(lang)
    print("done. The Kraken environment: python -m venv .venv-kraken && .venv-kraken/bin/pip install -r requirements-kraken.txt")


if __name__ == "__main__":
    main()
