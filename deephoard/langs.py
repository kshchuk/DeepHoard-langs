"""Languages of the search: which reader locates a surname, which recogniser verifies it, how letters fold in the
keyword pass and which case forms a surname takes.

    ru  Russian church cursive (the default; everything else in DeepHoard was built and measured on it):
        reader achimrabus/crnn-ctc-russian, recogniser e10, data/weights_v3.json
    pl  Polish and Latin cursive of the 19th - 20th century (Galician civil and church records):
        reader = a Kraken CTC model (McCATMuS, Latin-script cursive), recogniser = a Polish TrOCR,
        data/weights_pl.json
    de  German Kurrent of the 19th - 20th century:
        reader = a Kraken CTC model (kraken-german-xix), recogniser = a Kurrent TrOCR, data/weights_de.json
    frk German Fraktur print of the 19th - 20th century (newspapers, gazettes, address books, printed forms):
        reader = a Kraken CTC model (Austrian Newspapers), recogniser = a second, independent CTC line reader
        (Folio Fraktur Line, deephoard/ctc_verifier.py: no public TrOCR reads Fraktur), data/weights_frk.json

A Kraken reader runs in its own environment (.venv-kraken, requirements-kraken.txt) before the search, like the
RF-DETR line detector, and leaves its per-line posteriors on disk (deephoard/kraken_post.py). The search then works
on those posteriors exactly as on the CRNN's. Models: python tools/get_lang_models.py pl de frk.

One search process searches one language: activate(code) is called once by search.main and sets the letter folding
of the keyword pass and the word normalisation of profiles and traps.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config

# ---------------------------------------------------------------- letter folding of the keyword pass
# key: a letter of a surname form; value: every class of the reader that may stand for it (case included)

FOLD_RU = {"е": "еѣЕѢ", "ѣ": "еѣЕѢ", "и": "иіїИІЇ", "і": "иіїИІЇ", "ф": "фѳФѲ"}


def _group(*sets: str) -> dict[str, str]:
    out = {}
    for s in sets:
        alts = s + s.upper()
        for ch in s:
            out[ch] = alts
    return out


# Polish diacritics on their base letters (the McCATMuS reader is NFD: its combining marks are dropped, so "ń" reads
# as "n"); y / i and i / j are written and read interchangeably in Galician spellings of Ukrainian names.
FOLD_PL = _group("aą", "cć", "eę", "lł", "nń", "oó", "sś", "zźż", "yij")
# German: umlauts, long s and sharp s, i / j / y (one letter in Kurrent), u with its breve mark read as plain u; and
# the Polish letters of Galician names written in German records
FOLD_DE = _group("aäą", "cć", "eę", "lł", "nń", "oöó", "uüŭ", "sſßś", "zźż", "ijy")


# ---------------------------------------------------------------- case forms

def _pl_forms(t: str) -> list[str]:
    """Polish case forms of a surname (the query is the masculine nominative or the family form). After k / g a
    following y or e is written i / ie (Kowalczuki, Kowalczukiem); the locative of -k / -g / -ch names is -u."""
    out = {t}
    if re.search(r"(ski|cki|dzki)$", t):
        st = t[:-1]
        out |= {st + s for s in ("i", "iego", "iemu", "im", "a", "iej", "ą", "ich", "imi")}
        out.add(t[:-3] + ("scy" if t.endswith("ski") else "ccy"))
        return sorted(out)
    if re.search(r"(ska|cka|dzka)$", t):
        return sorted(out | set(_pl_forms(t[:-1] + "i")))
    if t[-1] in "oa":  # Szewczenko, Kościuszko, Kobza: declined like feminine nouns in -a (and -owi / -em as men)
        st = t[:-1]
        kg = st[-1:] in ("k", "g")
        out |= {st + s for s in ("a", "ę", "ą", "owi", "ów", "owie", "om", "ach", "ami")}
        out |= {st + ("i" if kg else "y"), st + ("iem" if kg else "em")}
        # The dative / locative -ce / -dze (Kościuszko -> Kościuszce) is left out: metrical records hardly use it,
        # and the short changed stem brought many false finds in the tests.
        return sorted(out)
    if t[-1] in "eiuyąęó":
        return sorted(out)
    kg = t[-1] in "kg" or t.endswith("ch")
    out |= {t + s for s in ("a", "owi", "u", "owie", "ów", "om", "ami", "ach",
                            "owa", "owej", "ową", "ówna", "ówny", "ównej", "ówną", "owna", "owny")}
    out.add(t + ("iem" if t[-1] in "kg" else "em"))
    if not kg and t[-1] in "bfmnpsw":  # Szuldys -> Szuldysie, Wołoszyn -> Wołoszynie
        out.add(t + "ie")
    return sorted(out)


def _de_forms(t: str) -> list[str]:
    """German forms: the name as written, the genitive (-s; -ens after s, x, z), the old feminine -in."""
    out = {t}
    out.add(t + ("ens" if t[-1] in "sxzß" else "s"))
    if t[-1] not in "aeiouäöü":
        out.add(t + "in")
    return sorted(out)


def _de_variants(t: str) -> list[str]:
    """German renderings of a Polish spelling: cz -> tsch, sz -> sch, szcz -> schtsch, w -> w, y -> i."""
    v = {t}
    for a, b in (("szcz", "schtsch"), ("cz", "tsch"), ("sz", "sch"), ("ż", "sch"), ("rz", "rsch")):
        v |= {x.replace(a, b) for x in v}
    v |= {x.replace("y", "i") for x in v}
    return sorted(v - {t})


# ---------------------------------------------------------------- the language table

@dataclass
class Lang:
    code: str
    title: str
    reader: str                                   # "crnn" or "kraken"
    fold: dict[str, str]
    letters: str                                  # regex class of the letters a surname may have
    forms: Callable[[str], list[str]] | None = None
    variants: Callable[[str], list[str]] = field(default=lambda t: [])
    kraken_model: Path | None = None
    verifier: Path | None = None
    verifier_kind: str = "trocr"                  # "trocr" (engine.Engine) or "ctc" (ctc_verifier.CtcVerifier)
    weights: Path | None = None
    bind: bool = False                            # FamilySearch record binding (Russian films only)

    def nrm(self, w: str) -> str:
        """Lower case, letters of the language only (NFC)."""
        w = unicodedata.normalize("NFC", w).lower()
        w = re.sub(f"[^{self.letters}]", "", w)
        return w[:-1] if self.code == "ru" and w.endswith("ъ") else w


LANGS = {
    "ru": Lang("ru", "Russian church cursive", "crnn", FOLD_RU, "а-яёѣіїѳѵ", bind=True),
    "pl": Lang("pl", "Polish and Latin cursive", "kraken", FOLD_PL, "a-ząćęłńóśźżäöüéáíúůčšřž",
               forms=_pl_forms, kraken_model=config.KRAKEN_PL, verifier=config.VERIFIER_PL, weights=config.WEIGHTS_PL),
    "de": Lang("de", "German Kurrent", "kraken", FOLD_DE, "a-zäöüßſąćęłńóśźżŭ",
               forms=_de_forms, variants=_de_variants, kraken_model=config.KRAKEN_DE, verifier=config.VERIFIER_DE,
               weights=config.WEIGHTS_DE),
    "frk": Lang("frk", "German Fraktur print", "kraken", FOLD_DE, "a-zäöüßſąćęłńóśźżŭ",
                forms=_de_forms, variants=_de_variants, kraken_model=config.KRAKEN_FRK, verifier=config.VERIFIER_FRK,
                verifier_kind="ctc", weights=config.WEIGHTS_FRK),
}
LANGS["ru"].verifier = config.E10
LANGS["ru"].weights = config.WEIGHTS

ACTIVE: Lang = LANGS["ru"]


def activate(code: str) -> Lang:
    """Make `code` the language of this process: letter folding of the keyword pass, word normalisation."""
    global ACTIVE
    if code not in LANGS:
        raise SystemExit(f"unknown language {code!r}: one of {', '.join(LANGS)}")
    ACTIVE = LANGS[code]
    return ACTIVE
