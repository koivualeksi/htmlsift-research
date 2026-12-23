# vendors/neutral — neutral multilingual block benchmark

Balanced multilingual main-content corpus across all six page types (`article`,
`listing`, `product`, `service`, `thread`, `other`) and multiple scripts. Used both as
an independent training/distillation board and an eval board.

## Tiers

- **Gold** (`pages/` + `html/`, `2,035` pages for `0.4.0`: `1,488` train / `275` val / `272` test,
  hard `0/1` labels, neutral guideline, pinned revision
  `230fb1caf76c9c937827425d20d14b8c87dd4cbe`; expanded to `3,399` done pages at revision
  `6a2ab7805e97154da83d2ca0d022fe48079a9d79` for `0.5.0`).
- **Distill** (`distill/` on HF, `15,089` raw / `14,152` net extra pages after excluding
  `neutral` overlap, `base` teacher soft probs, train-only via `extra: neutral-distill`,
  updated in-place as `base` improves).

## Source

| | |
|---|---|
| dataset | `koivualeksi/htmlsift-annotations` (Hugging Face, private) |
| revision | `230fb1caf76c9c937827425d20d14b8c87dd4cbe` |
| pages | 2,035 (1,488 train / 275 val / 272 test across 6 page types and multilingual scripts) |
| labels | per block, 1 = main, neutral guideline |
| licence | labels ours; third-party page HTML is never vendored or redistributed here |

Third-party page HTML is used only for internal training and evaluation and is never
vendored or redistributed in this repository. The dataset is private on Hugging Face
(`koivualeksi/htmlsift-annotations`), so this adapter reproduces only with read access to
it. Nothing acquired or derived is committed.

## What prepare downloads

`pages/<id>.json` and `html/<id>.html.gz` for all 2,035 pages into `data/raw/`. The tree
is pinned by `MANIFEST_SHA256` (sorted `sha256  relpath` lines over both directories):
`487ff234e954d460fd700710ea141a9149f392d37f0907116d865c7ba80c4352`.

## Blocks, distill & scoring

`adapter/blocks.py` re-renders each page on `htmlsift`'s inference path and keeps a
page only if the render equals the blocks it was labelled on (never realigns). Must
run on Linux with `libxml2` 2.14.6 (recorded in each page).

    python vendors/neutral/adapter/prepare.py
    python vendors/neutral/adapter/blocks.py --feats ABC
    python -m vendors.neutral.adapter.distill
    python vendors/neutral/adapter/benchmark.py --probs test.jsonl
