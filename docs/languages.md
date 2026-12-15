**English** | [Українська](languages.uk.md) · [developer docs](developers.md) · [back to the README](../README.en.md)

# Polish, Latin and German Kurrent records (`--lang pl` / `--lang de`)

DeepHoard was built for Russian church cursive. Many families in Galicia, Bukovina and the rest of Austria-Hungary
are written down in Polish, Latin or German instead: parish books, notary contracts, land-court files, written in
Latin-script cursive or in German Kurrent. `--lang` searches those records with the same pipeline and two other
models:

| `--lang` | Script | Small reader (locates the surname) | Large recogniser (verifies it) |
|---|---|---|---|
| `ru` (default) | Russian church cursive | `achimrabus/crnn-ctc-russian` | e10 |
| `pl` | Polish and Latin cursive, 19th-20th century | Kraken [McCATMuS](https://doi.org/10.5281/zenodo.13788177) (Latin-script writing of the 16th-21st century) | [polish-metrical-htr-experimental](https://huggingface.co/meldynamics/polish-metrical-htr-experimental) + LoRA [trocr-polish-latin-cursive-galicia-lora](https://huggingface.co/slawa188/trocr-polish-latin-cursive-galicia-lora) |
| `de` | German Kurrent, 19th-20th century | Kraken [kraken-german-xix-v1](https://huggingface.co/dh-unibe/kraken-german-xix-v1) | [trocr-kurrent](https://huggingface.co/dh-unibe/trocr-kurrent) + LoRA [trocr-kurrent-galicia-lora](https://huggingface.co/slawa188/trocr-kurrent-galicia-lora) |

The search works only from the command line for now; the program's window searches Russian books.

## How it differs from the Russian search

- **The small reader is a Kraken model.** Kraken pins its own torch and numpy, so it runs in a third environment
  (`.venv-kraken`), like the RF-DETR line detector runs in its own. The search starts it first
  (`deephoard/kraken_post.py`): it reads every line once and leaves the per-frame posteriors on disk
  (`<out>/kraken_post/<model>/<book>/`, resumable). The keyword pass then runs on them exactly as on the CRNN's.
- **Letters fold differently** (`deephoard/langs.py`): Polish ą ć ę ł ń ó ś ź ż onto their base letters, i / j / y onto
  one another (Galician spellings of Ukrainian names swap them); German ä ö ü, ſ / ß / s, i / j / y.
- **Case forms are Polish or German.** Polish: Kowalczuk, Kowalczuka, Kowalczukowi, Kowalczukiem, Kowalczuków (as in "z
  Kowalczuków", née), the wife's Kowalczukowa / Kowalczukowej / Kowalczukową, the daughter's Kowalczukówna; adjectival
  -ski / -cki and names in -a / -o decline as such. German: the genitive -s and the old feminine -in. A German query
  also tries the German renderings of a Polish spelling (cz -> tsch, sz -> sch, y -> i: Szewczyk -> Schewtschyk, Szewczik).
  More spellings go into a profile (`profiles/<query>.json`, `variants`), as for Russian.
- **No record binding.** The v4 binding uses the FamilySearch index of Russian films; for `pl` / `de` the search is
  the v3 one (keyword pass, hyphen-split words, verification, logistic page score).
- **Thresholds of their own** (`data/weights_pl.json`, `data/weights_de.json`): the logistic weights are those of
  `weights_v3.json`; the thresholds are set where 5 % and 2 % of the negative pairs of each test fire.

## Setup

From the repository folder, after the usual install (`./start.sh --install`):

```
python3.11 -m venv .venv-kraken
.venv-kraken/bin/pip install -r requirements-kraken.txt
.venv-htr/bin/python tools/get_lang_models.py pl de
```

`get_lang_models.py` downloads the Kraken readers into `models/kraken/`, downloads each base recogniser with its LoRA
adapter and merges them into `models/verifier-pl/` and `models/verifier-de/` (no `peft` needed). Every file is
pinned to a revision and checked by SHA-256. About 2.5 GB are downloaded for `pl` and 1.4 GB for `de`.
Every path can be changed by an environment variable (`DEEPHOARD_KRAKEN_PL`, `DEEPHOARD_VERIFIER_DE`, ... see
`deephoard/config.py`).

## Search

```
.venv-htr/bin/python -X utf8 -m deephoard.search --lang pl --q Kowalczuk --q Szewczyk --pages <scans> --segmenter rfdetr --name contracts
.venv-htr/bin/python -X utf8 -m deephoard.search --lang de --queries names.txt --pages <panels> --boxes <boxes.jsonl> --name probate
```

Type the surname in the spelling of the records (Latin letters; Polish letters may be typed or left out). The
output is the same as for Russian: `<surname>.html` with the line crops, `<surname>.jsonl`, `summary.txt`.

## Results

**Polish and Latin cursive** (`pl`): a private archive of Galician family documents, 1860s-1940s (notary
contracts, court decisions, land-book extracts, certificates; handwritten and typewritten), 255 sheets,
19 surnames, 338 positive (sheet, surname) pairs from the citations of a genealogy database and 2,019 negative
pairs. Line boxes from the archive's own Kraken segmentation.

| Method | AUC | Recall at the Russian 2 % / 5 % thresholds | Recall at 2 % / 5 % false alarms |
|---|---|---|---|
| `ru` as it is (Russian reader and e10) | 0.54 | 0 / 0 | 3.8 / 6.8 |
| `pl` (no profiles) | 0.895 | 25.4 / 47.3 | 66.3 / 71.6 |

On this archive the Russian thresholds are too strict (0.2 % / 0.9 % false alarms), so `--lang pl` uses the
thresholds of the last column (`data/weights_pl.json`).

Spelling variants in a profile are searched too, and each brings false finds of its own. With the archive's
profiles (11 variants for 8 of the 19 surnames) the AUC falls to 0.879; at the thresholds above the recall at 5 %
grows by 0.9 points, while the false alarms grow from 5 % to 7 %. Add a variant only when the records really write
the name that way.

The negatives are noisy: a surname not cited on a sheet is sometimes written there all the same (on reading the
crops, 39 of the 42 uncited finds above the threshold were real mentions), so the false-alarm rates are pessimistic.

**German Kurrent** (`de`): the public held-out test set of the Swiss Federal Council minutes, 1848-1903 (Hodel et al.,
CC BY 4.0, [doi:10.5281/zenodo.4746342](https://doi.org/10.5281/zenodo.4746342)), 2,751 lines stacked 20 to a page
into 138 pages, 40 sampled capitalised words as queries (German capitalises nouns, so this is a keyword search of
names and nouns), 5,473 (page, word) pairs, 208 of them true (pages where the word is only part of a
compound are left out). Reproduce with `tools/bench_kurrent.py` (the steps are in its header).

| Method | AUC | Recall at the Russian 2 % / 5 % thresholds | Recall at 2 % / 5 % false alarms |
|---|---|---|---|
| `de` | 0.984 | 88.0 / 93.3 | 91.8 / 95.7 |

`--lang de` uses the thresholds of the last column (`data/weights_de.json`). On 9 German-language sheets of the
Galician archive above (typewritten forms of the 1940s, an 1865 Kurrent document, a 1917 letter, Polish forms filled
in by hand; 72 pairs, 15 true) the AUC is 0.88; at these 5 % thresholds 6 of the 15 are found and none of the
57 false.

Speed on an Apple M4 (MPS; the Kraken reader on the CPU), measured while other jobs shared the machine: 7 to 13 s
per sheet for 19 surnames (`pl`), 5.8 s per page of 20 lines for 40 words (`de`). The Kraken reader adds about
1 s per page, once: its output is kept.

## Limits

- Measured on one private archive and one public test set. The Polish LoRA adapter was fine-tuned on 388 lines of
  that same archive, some of them possibly from the test sheets: the Polish numbers are optimistic for an archive the
  models have never seen.
- The German test is a keyword search over single lines of one hand-written series, not a surname search over whole
  pages of parish books.
- Kraken's frames sit less exactly on the letters than the CRNN's: the red box on a crop can be a letter or two off.
