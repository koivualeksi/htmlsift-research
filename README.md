# htmlsift-research

The research and reproduction harness behind [`htmlsift`](https://github.com/koivualeksi/htmlsift):
training, cross-board evaluation, speed benchmarks, ONNX export, and the reproduction gate for a
contextual web main-content extractor.

htmlsift takes a raw HTML string and returns the main content (nav, ads, cookie banners, and
footers stripped) by labelling rendered *lines*, not DOM elements. In `0.5.0`, both shipped
models train on a benchmark-neutral multilingual web corpus so every public benchmark below is
evaluated zero-shot:

- **`mini`** (`0.5.0`): a 64k pruned BPE + rank-64 `int4-asym` memory-mapped embedding table +
  DOM `StructNet` + fp16 Lockstep BiGRU head in pure NumPy (**4.71 MB**, bundled in the wheel from
  `0.6.0`, ~80 MB RSS after load, no PyTorch or `onnxruntime` dependency), built for CPU use.
- **`base`** (`0.4.0`, unchanged): a 10-layer 311M multilingual encoder + 33 structural features +
  BiGRU head (~1.0 GB fp32 checkpoint), built for GPU use; removed from the `htmlsift` package in
  `0.6.0` and kept in this repo as the distillation teacher for `mini`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tiers-dark.svg">
  <img alt="The two shipped 0.4.0 tiers: mini and base, with size, speed, and zero-shot scores" src="docs/assets/tiers.svg">
</picture>

To *use* `mini`, `pip install htmlsift` (weights are bundled in the wheel from `0.6.0`; `base`
remains in this repo as the GPU distillation teacher); this repo is
where models are trained, benchmarked, exported, and checked. Jump to
[Reproduction](#reproduction) to run the harness from a clean clone.

[wmb]: https://github.com/opendatalab/WebMainBench

## Results (0.5.0)

Both `0.5.0 mini` (`86db114`) and `base` (`0.4.0`, unchanged at `954f6d0`) are trained without
seeing [WebMainBench][wmb] (WMB), WCXB, or DAnIEL. Every public-board score below is zero-shot
through the shipped `htmlsift` package at default settings (threshold `0.5`), measured on Linux
with lxml 6 (libxml2 2.14, the parser the models were trained on). Read each table down a column,
never across a row: each benchmark defines its own metric and annotation policy.

### Zero-shot benchmarks

| benchmark | `htmlsift base` (GPU) | `htmlsift mini` (0.5.0, CPU) | `trafilatura` (board) | `trafilatura 2.4.0` | best CPU heuristic | best GPU LLM |
|---|---:|---:|---:|---:|---|---|
| **WMB 7,809** (ROUGE-5) | **0.8650** | **0.8542** | 0.6402 | 0.7234 | `trafilatura 2.4.0` 0.7234 | `Dripper 0.6B` 0.8779 |
| **WMB 545** (fine-grained) | **0.6544** | **0.6577** | 0.4013 | 0.4821 | `magic-html` 0.4996 | `MinerU-HTML 0.6B` 0.8256 |
| **WCXB Dev** (word-F1, 1,497) | **0.8549** | **0.8625** | 0.791 | 0.8221 | `rs-trafilatura` 0.859 | `MinerU-HTML 0.6B` 0.827 |
| **WCXB Test** (word-F1, 511) | **0.8736** | **0.8903** | 0.833 | 0.8643 | `rs-trafilatura` 0.893 | — |
| **DAnIEL** (ROUGE-L, 5 langs) | **0.8615** | **0.8951** | 0.8255 | 0.8268 | `readability` 0.8904 | — |

`trafilatura` (board) shows each benchmark's published baseline (WMB paper / WCXB leaderboard / `2.2.0` on DAnIEL); `trafilatura 2.4.0` is freshly evaluated with default settings on Linux (`lxml 6.2.1`, same `HTML2TextWrapper` scorer as `htmlsift` on WMB 7,809 and `USE_LLM=true` on WMB 545).

The strongest CPU heuristic changes on every board (`trafilatura 2.4.0`, `magic-html`, `rs-trafilatura`, `readability`)
because each hard-codes one extraction policy. Zero-shot on CPU, `0.5.0 mini` beats `trafilatura 2.4.0`
on every board, clears every CPU heuristic on WebMainBench by 13 to 23 points (sitting within 2.4
points of the 0.6B GPU model Dripper, while `base` closes that gap to 1.3 points), clears
`rs-trafilatura` on WCXB Dev (`0.8625` vs `0.859`, and within 0.3 points on Test) while ahead of
`MinerU-HTML 0.6B` and `ReaderLM-v2 1.5B`, and clears `readability` on DAnIEL (`0.8951` vs `0.8904`).

<details>
<summary><b>WebMainBench breakdown (full 7,809 and 545 fine-grained)</b></summary>

Full 7,809-page ROUGE-5 (`output="html"` converted with a fresh `HTML2TextWrapper`), broken down
by page difficulty:

| extractor | hardware | All (7,809) | Simple (2,353) | Mid (3,127) | Hard (2,329) |
|---|---|---:|---:|---:|---:|
| `Dripper 0.6B` | GPU | 0.8779 | — | — | — |
| **`htmlsift base`** | **GPU** | **0.8650** | — | — | — |
| **`htmlsift mini` (0.5.0)** | **CPU** | **0.8542** | **0.8962** | **0.8554** | **0.8102** |
| `trafilatura 2.4.0` | CPU | 0.7234 | — | — | — |
| `magic-html` | CPU | 0.7138 | — | — | 0.6434 |
| `readability` | CPU | 0.6543 | — | — | — |
| `trafilatura` (WMB paper) | CPU | 0.6402 | — | — | — |
| `resiliparse` | CPU | 0.6290 | — | — | — |

On Hard pages, `0.5.0 mini` is +16.7 points above `magic-html`.

On the 545-page fine-grained benchmark (`output="markdown"`, `USE_LLM=true`, 545/545 pages), which
scores text, code, math formulas, and tables separately:

| extractor | hardware | Overall | `text_edit` | `code_edit` | `formula_edit` | `table_edit` | `table_TEDS` |
|---|---|---:|---:|---:|---:|---:|---:|
| `MinerU-HTML 0.6B` | GPU | 0.8256 | — | — | — | — | — |
| **`htmlsift mini` (0.5.0)** | **CPU** | **0.6577** | **0.7828** | **0.8256** | **0.7035** | **0.3651** | **0.6115** |
| **`htmlsift base`** | **GPU** | **0.6544** | **0.7748** | **0.7941** | **0.6921** | **0.3849** | **0.6261** |
| `magic-html` | CPU | 0.4996 | — | — | — | — | — |
| `trafilatura 2.4.0` (md) | CPU | 0.4821 | 0.8145 | 0.4134 | 0.6904 | 0.1804 | 0.3121 |
| `trafilatura` (md, 2.0.0) | CPU | 0.4013 | — | — | — | — | — |
| `resiliparse` | CPU | 0.2898 | — | — | — | — | — |

</details>

<details>
<summary><b>WCXB breakdown (Dev and Test, 7 page types)</b></summary>

Scored with the official `evaluate.py --per-type` script (unfiltered, `output="text"`), alongside
the public WCXB leaderboard baselines:

| extractor | Dev F1 (1,497) | Test F1 (511) |
|---|---:|---:|
| **`htmlsift mini` (0.5.0)** | **0.8625** | **0.8903** |
| `rs-trafilatura` | 0.859 | 0.893 |
| **`htmlsift base`** | **0.8549** | **0.8736** |
| `MinerU-HTML 0.6B` (GPU) | 0.827 | — |
| `trafilatura 2.4.0` | 0.8221 | 0.8643 |
| `trafilatura` (leaderboard) | 0.791 | 0.833 |
| `dom-smoothie` | 0.762 | 0.808 |
| `ReaderLM-v2 1.5B` (GPU) | 0.741 | — |
| `readability` | 0.675 | 0.726 |

Per-type F1 across the 7 WCXB page types:

| model / split | Article | Documentation | Service | Forum | Listing | Product | Collection |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` Dev (1,497) | 0.934 | 0.937 | 0.861 | 0.767 | **0.725** | 0.633 | 0.666 |
| `base` Test (511) | 0.929 | 0.962 | 0.807 | 0.806 | 0.775 | 0.809 | 0.732 |
| `mini` (0.5.0) Dev (1,497) | **0.944** | 0.922 | **0.862** | **0.788** | 0.701 | **0.647** | **0.693** |
| `mini` (0.5.0) Test (511) | **0.951** | 0.934 | 0.816 | **0.859** | **0.786** | 0.802 | **0.743** |

Precision / recall: `0.8303 / 0.9342` (`base`) and `0.8570 / 0.9147` (`0.5.0 mini`) on Dev;
`0.8466 / 0.9472` (`base`) and `0.8909 / 0.9294` (`0.5.0 mini`) on Test. (Note: our local
`bench/accuracy/heuristics.py` runs in `results/heuristics-wcxb*.md` use different pinned
extractor versions than the public WCXB leaderboard.)

</details>

<details>
<summary><b>DAnIEL multilingual breakdown (5 languages, 1,689 articles)</b></summary>

1,689 news articles across Greek, Polish, Russian, English, and Chinese (`output="text"`, macro
ROUGE-L F1 over the 5 languages; heuristics run under `bench/accuracy/heuristics.py`):

| extractor | macro F1 | `el` (273) | `pl` (274) | `ru` (266) | `en` (475) | `zh` (401) |
|---|---:|---:|---:|---:|---:|---:|
| **`htmlsift mini` (0.5.0)** | **0.8951** | 0.9299 | **0.8799** | 0.8357 | 0.8965 | 0.9335 |
| `readability` | 0.8904 | **0.9545** | 0.8401 | **0.8412** | **0.9217** | 0.8946 |
| **`htmlsift base`** | **0.8615** | 0.8722 | 0.8106 | 0.7783 | 0.9083 | **0.9382** |
| `trafilatura 2.4.0` | 0.8268 | 0.8607 | 0.8065 | 0.7342 | 0.8864 | 0.8460 |
| `trafilatura 2.2.0` | 0.8255 | 0.8812 | 0.8050 | 0.7275 | 0.8859 | 0.8277 |
| `resiliparse` | 0.7094 | 0.7383 | 0.7162 | 0.5556 | 0.7898 | 0.7469 |

Precision / recall: `0.8838 / 0.9465` (`0.5.0 mini`) and `0.8097 / 0.9697` (`base`). `0.5.0 mini`
clears `readability` overall (`0.8951` vs `0.8904`), `trafilatura 2.4.0` (+6.8 pts), and
`resiliparse` (+18.6 pts) zero-shot across Latin, Greek, Cyrillic, and Chinese scripts.

</details>

### Pretraining pipeline yield (FineWeb & NeMo Curator)

Benchmark F1 measures extraction in isolation. Across **30,000 fresh pages** from 20
`CC-MAIN-2026-43` Common Crawl WARCs (1,500 pages/WARC), `htmlsift mini` (`0.5.0`,
`output="text", dedup=True, drop_title=True`) was tested in unmodified **NVIDIA NeMo Curator
1.4.0** (4-way, 6 vCPU Ray) and **Hugging Face `datatrove`** (FineWeb & FineWeb-2, 6 workers)
pipelines (`koivualeksi/htmlsift-pipelines`). All token counts below are **8,192-capped** per
1,000 input pages; `*` marks 95% WARC-clustered bootstrap CIs (5,000 replicates) that exclude 0.

#### NVIDIA NeMo Curator 1.4.0 (4-way, English, 6 vCPU Ray)

| metric (GPT-2 tokens / 1k pages) | `htmlsift mini` (0.5.0) | `trafilatura` | `resiliparse` | `justext` |
|---|---:|---:|---:|---:|
| Extraction wall time (30k pages) | **173.1 s** | 232.8 s (1.35× slower) | **29.2 s** (5.9× faster) | 81.7 s (2.1× faster) |
| Kept docs | **188.9** | 182.1 (+3.7%\*) | 186.5 (+1.3%) | 178.3 (+5.9%\*) |
| Retained tokens | 135,677 | 124,554 (+8.9%\*) | 137,323 (-1.2%) | **152,350** (-10.9%\*) |
| **`dclm` tokens** | **56,284** | 50,293 (**+11.9%\***) | 48,304 (**+16.5%\***) | 54,665 (+3.0%) |
| **`edu3` tokens** | 11,729 | 10,864 (+8.0%) | **12,067** (-2.8%) | 11,560 (+1.5%) |
| **`dclm+edu3` tokens** | **9,278** | 8,853 (+4.8%) | 8,475 (+9.5%) | 8,700 (+6.6%) |

`htmlsift mini` also had the highest English heuristic-filter survival (`65.2%` vs `51.4%`
`trafilatura`, `55.5%` `resiliparse`), and on Curator's non-English split yielded **+8.1%\***
more retained tokens and **+5.5%\*** more `medu3` tokens (`+6.3%` `hq_plus`, `+15.9%` `mdclm`) than
`trafilatura`.

#### Hugging Face `datatrove` (FineWeb & FineWeb-2, vs. `trafilatura`)

Extraction averaged **33.95 ms/doc** for `htmlsift mini` (`0.5.0`) vs **54.16 ms/doc** for
`Trafilatura(favour_precision=True)` (**1.60× faster**, 6 workers):

| split & stage | `htmlsift` docs/1k | `traf.` docs/1k | Δ tokens (8k-capped, 95% CI) |
|---|---:|---:|---|
| **FineWeb EN** — `deduped` (pool) | 141.7 | 143.1 | **+16.0%** [+12.3%, +19.9%] |
| **FineWeb EN** — `deduped` (1s timeout) | 141.6 | 143.0 | **+16.2%** [+12.4%, +20.1%] |
| **FineWeb EN** — `dclm` | 39.1 | 40.0 | **+10.0%** [+5.4%, +15.2%] |
| **FineWeb EN** — `edu3` | 8.7 | 9.1 | +3.1% [-6.7%, +13.6%] |
| **FineWeb-2 Non-EN** — `fw2_final` (pool) | 228.1 | 230.9 | **+15.0%** [+13.4%, +16.7%] |
| **FineWeb-2 Non-EN** — `hq_plus` | 20.3 | 22.8 | +4.9% [-4.4%, +15.6%] |
| **FineWeb-2 Non-EN** — `medu3` | 14.5 | 15.0 | +1.5% [-2.4%, +5.5%] |
| **FineWeb-2 Non-EN** — `mdclm` (sparse) | 3.0 | 2.8 | **+52.8%** [+26.3%, +90.3%] |

### On CPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cpu_speed_accuracy-dark.svg">
  <img alt="htmlsift mini vs heuristic extractors: zero-shot WMB 7,809 ROUGE-5 and ms/page on one CPU core" src="docs/assets/cpu_speed_accuracy.svg">
</picture>

Timing is measured on one CPU thread in a pinned 1 vCPU / 2 GiB Docker container (AMD Ryzen 5 3600,
`OMP/OPENBLAS/MKL=1`, WMB `test545`), extraction only; accuracy below is zero-shot ROUGE-5 on full
WMB 7,809 (`results/speed-wmb-1vcpu-050.md`). On time, `0.5.0 mini` sits at the heuristic tier
(**23.7 ms** median / **42.1 pages/s**, faster than `trafilatura`'s `26.0 ms`, about level with
`readability`'s `22.3 ms`, and ~18× slower than `resiliparse`'s `1.3 ms`). The win is zero-shot
accuracy at the heuristic speed tier, not raw speed (see [Scope & honesty](#scope--honesty)).

<details>
<summary><b>Per-method CPU speed, memory, and WMB 7,809 F1</b></summary>

| method | median ms | pages/s | WMB 7,809 ROUGE-5 | RAM after load (worst page) |
|---|---:|---:|---:|---|
| **`htmlsift mini` (0.5.0, NumPy)** | **23.7** | **42.1** | **0.8542** | **80 MB (235 MB)** |
| `htmlsift mini` (0.4.1, ONNX) | 18.9 | 52.8 | 0.8461 | 193 MB (437 MB) |
| `trafilatura` (2.2.0 / board) | 26.0 | 38.4 | 0.6402 | 50 MB (278 MB) |
| `readability` (0.9) | 22.3 | 44.8 | 0.6543 | 34 MB (134 MB) |
| `resiliparse` (1.0.9) | 1.3 | 742.4 | 0.6290 | 27 MB (88 MB) |

In `0.5.0`, `mini` replaces the 262k-vocab `r128 int8` ONNX runtime with a 64k pruned BPE
tokenizer, `r64 int4-asym` memory-mapped `.npy` table (~2.1 MB shared across worker processes on
Linux), and pure-NumPy fp16 `StructNet` + Lockstep BiGRU head — cutting download size 9×
(`42.6 -> 4.71 MB`) and RSS 1.9–2.4× (`193 -> 80 MB` loaded, `437 -> 235 MB` worst page) while
dropping `onnxruntime` altogether (`results/speed-wmb-1vcpu-050.md`).

</details>

### On GPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/gpu_speed_accuracy_lite-dark.svg">
  <img alt="htmlsift base 0.4.0 vs MinerU-HTML v1.1: GPU throughput and WMB 7,809 ROUGE-5" src="docs/assets/gpu_speed_accuracy_lite.svg">
</picture>

On `NVIDIA RTX PRO 4500 Blackwell` over WMB test545 (`base` with band attention, batch <= 64,
B x T <= 8,192), `0.4.0 base` sustains **17.8 pages/s** full-pipeline (**29.8 pages/s**
model-only; batch-1 p50 **12.5 ms**, p90 **53.0 ms**; `results/throughput-wmb-base-040.md`). For
context, `MinerU-HTML v1.1` sustains `1.16 pages/s` on an RTX 4090 (~15x full-pipeline gap across
cards), while `0.4.0 base` scores `0.8650` zero-shot on WMB 7,809 (within 1.3 points of
`Dripper 0.6B`'s `0.8779`). In our same-card RTX 4090 architecture sweep (WMB-trained `311m-10`,
see [What we tried](#what-we-tried)), band attention lifted full-pipeline throughput from `18.4`
to `24.6 pages/s` with bit-identical outputs (`results/throughput-wmb.md`,
`results/dripper-wmb.md`).

<details>
<summary><b>GPU latency and throughput table</b></summary>

| system | GPU | sustained pg/s (full) | model-only pg/s | batch-1 p50 | batch-1 p90 | WMB 7,809 ROUGE-5 |
|---|---|---:|---:|---:|---:|---:|
| **`htmlsift base` (0.4.0, band)** | RTX PRO 4500 Blackwell | **17.8** | **29.8** | 12.5 ms (model) | 53.0 ms (model) | **0.8650** (zero-shot) |
| `MinerU-HTML v1.1` / `Dripper 0.6B` | RTX 4090 | 1.16 | — | 844 ms (whole call) | 3,343 ms (whole call) | 0.8779 |

Batch-1 latency is model-only for `htmlsift` and whole-call for `MinerU-HTML`, so the latency
columns are shown side by side and not ratioed. A few long pages over the 8,192-token window set
the sustained throughput rate.

</details>

## How it works

The design in four parts:
- What the model classifies
- What signals are used
- Why the encoder can be shallow
- Why so few labelled pages are enough

### Label lines, not elements

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/concept-dark.svg">
  <img alt="htmlsift labels rendered lines, not DOM elements" src="docs/assets/concept.svg">
</picture>

Most extractors decide keep-or-drop on HTML *elements*. htmlsift first renders the page to
markdown *lines*, then decides keep-or-drop on each line. That yields far fewer predictions per
page, at the trade-off that a line-level oracle ceiling cannot reach 100% whenever element-level
gold splits inline elements on the same line (0.991 on WMB test545, 0.977 on WMB val732).

So the model's whole job is one keep-or-drop call per line. Doing that well is where the three
signals come in.

### Three signals, one pass

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/signals-dark.svg">
  <img alt="The three signals, and which model tier carries each" src="docs/assets/signals.svg">
</picture>

Deciding whether a line is boilerplate needs three signals:

- **Where it sits**: its DOM tag, nesting depth, and whether it is inside a link (33 structural
  features).
- **What it says**: a multilingual embedding of the line's tokens.
- **The whole-page context**: repeated boilerplate only stands out against the rest of the page,
  so every line is judged against all the others by a BiGRU.

Heuristic extractors carry the first one and a half of these. An LLM carries all three but pays to
generate the page token by token. htmlsift carries all three in one pass and outputs a keep/drop
probability per line without a decoder.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img alt="One pass over the page: base vs mini" src="docs/assets/architecture.svg">
</picture>

Both `0.4.0` tiers share the lxml render, the 33 structural features, the per-line mean pooling,
and the BiGRU head. They differ only in the text embedding stage: `mini` looks up tokens in a
frozen rank-128 int8 embedding table with no internal attention (fast on CPU), while `base` runs
the first 10 layers of the Granite R2 311M multilingual encoder (built for GPU).

### Cut the encoder in half

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/layer-cut-dark.svg">
  <img alt="Frozen embedding quality peaks near layer 12 and falls by layer 22" src="docs/assets/layer-cut.svg">
</picture>

On the WMB layer screen, frozen embedding quality peaks near layer 12 and *falls* toward layer 22,
so depth is not free. Structural features lift the frozen readout by 1 to 2 points (val 0.891
with, 0.884 without, at the peak) and are neutral on WMB once the encoder fine-tunes (`base` keeps
the 33 structural features in `0.4.0` for multi-type robustness across the neutral corpus).
Fine-tuning flattens layers 10 through 22 on WMB val, so `base` takes the shallowest depth on the
plateau: **10 of 22 layers**. (Details on depth and int8 QAT ablations are in
[`docs/CLAIMS.md`](docs/CLAIMS.md).)

### Learns the policy fast

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/data-efficiency-dark.svg">
  <img alt="Accuracy vs training-set size, three model arms" src="docs/assets/data-efficiency.svg">
</picture>

Most of the accuracy arrives in the first few hundred labelled pages, so retraining on your own
labels is cheap. On WMB, `311m-10` trained on 125 pages already clears the select-all floor by 20
points (0.835 vs 0.634, best-epoch val732), and 500 pages come within 3.3 points of the full
6,548-page train split (0.869 vs 0.902).

## "Main content" is a policy, not a fact

The policy a model learns is only as good as the labels it trained on, and public benchmarks
disagree on what "main content" even is.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-divergence-dark.svg">
  <img alt="The same page type, labelled by two benchmarks in opposite directions" src="docs/assets/benchmark-divergence.svg">
</picture>

WMB and WCXB do not just contain different pages. They encode different *labelling policies*.
Train the same `311m-10` encoder on each and score both on WCXB test511: the gap concentrates on
**collection** pages (e-commerce category pages), 0.53 for the WMB-trained model against 0.88 for
the WCXB-trained one (+34.9 word-F1). On forums and documentation the two agree within a point.

<table>
<tr valign="top">
<td width="60%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/annotation-example-dark.svg"><img width="100%" src="docs/assets/annotation-example.svg" alt="One page type, opposite calls: keep the grid or drop it"></picture></td>
<td width="40%">

The pages show it plainly. On a product-grid page, WCXB keeps the intro blurb and the whole grid; WMB keeps the heading and drops the grid (on <code>apeainthepod.com/&hellip;/tees-and-tanks</code>, 2 of 809 blocks are main content). Where the policies point at the same thing (arxiv abstracts, nytimes article bodies) they agree.

</td>
</tr>
</table>

That policy split is why `0.4.0` trains on a benchmark-neutral web corpus rather than fitting to
WMB or WCXB, why cross-board numbers are read down a column rather than across a row, and why
retraining on a small batch of your own labels shifts the model to your policy when a public
benchmark does not match it (see [Retraining on your own data](#retraining-on-your-own-data)).
Full treatment in [`docs/annotation-divergence.md`](docs/annotation-divergence.md) and
[`docs/divergence-examples.md`](docs/divergence-examples.md); the full WMB-vs-WCXB cross-board
research matrix is in [`results/generalization.md`](results/generalization.md).

For the controlled `n = 1,497` 3-way policy ablation across WMB, Neutral, and WCXB — including
how benchmark policies invert Datatrove (FineWeb / FineWeb-2) and NVIDIA NeMo Curator 1.4.0
yields via `<h1>` classifier coupling and line-level stopword filtering — see
[Main Content Is a Policy: Why HTML Benchmarks and Pre-Training Pipelines Disagree](https://koivualeksi.github.io/blog/main-content-is-a-policy/)
(reproduced for the two public arms by [`experiments/policy-wmb-1497.yaml`](experiments/policy-wmb-1497.yaml)
and [`experiments/policy-wcxb.yaml`](experiments/policy-wcxb.yaml)).

## What we tried

Summary of the architecture, objective, quantization, and `0.4.0` training/export levers evaluated
in this repo (roughly 900+ seed-expanded runs across the frozen screen, mini objective sweeps,
encoder depth/QAT ablations, cross-board runs, and `0.4.0` neutral/distillation runs). Unless a
row states otherwise, WMB ablation figures are val732 best-epoch (3 seeds where a spread is shown,
else a single screen seed).

| lever | what we compared | result | verdict |
|---|---|---|---|
| backbone size | `311m` vs `97m` encoder (WMB research arms) | WMB test545 0.9311 vs 0.9215 | `311m` ships as `base`; `97m` stays an unpublished research arm |
| frozen screen | probe every layer frozen, pick the readout depth | `311m` peaks ~L12 (0.891 with feats, 0.884 without), falls to 0.863 / 0.845 at L22; `97m` peaks L5 (0.881 / 0.875), 0.841 / 0.797 at L12 | signal peaks mid-stack, so cut there |
| cut the encoder | keep 10/22 (`311m`), 6/12 (`97m`) vs full | WMB test545 0.9311 vs 0.9348 (`311m`); 0.9215 vs 0.9224 (`97m`) | flat within seed noise; halve the layers |
| head type | BiGRU vs linear vs transformer vs XGBoost | finetuned `97m-6`: 0.8903 / 0.8745 / 0.8791; frozen: BiGRU > XGB > linear > transformer | BiGRU |
| BiGRU size | hidden 256 vs 128 | 0.8546 vs 0.8531; head 2.8x faster, ~12% faster end-to-end (CPU) | flat accuracy; 256 ships |
| structural features (`ABC`) | none vs 33 DOM depth/link/tag feats | frozen +1.5 to +3 pt (`311m` L12 XGB 0.855 -> 0.870); finetuned on WMB +0.35 | essential for `mini`; kept in `0.4.0 base` for multi-type generalization |
| QAT W8A8 | quant-aware int8 encoder vs fp32 (`97m-6`) | +0.01 epoch-mean / -0.23 best-epoch | accuracy-neutral size lever; CPU speed remains slower than `mini` |
| PTQ-dynamic | post-training int8, no retrain (`97m-6`) | -0.38 pt val and test (3 seeds) | dropped: loses accuracy with no real speedup |
| emb-int8 | int8 encoder embedding table (`97m-6`) | -0.02 val / +0.01 test | accuracy-neutral size lever |
| width cap | truncate long blocks before windowing | `97m-6` none 0.890 vs cap64 0.896 (1 seed) | speed/width lever, not accuracy |
| band attention | chunked band attention, bit-identical weights | RTX 4090 18.4 -> 24.6 pg/s (`311m-10`) | speed lever, bit-identical output; ships in `base` |
| data efficiency | train on 125 -> 6,548 WMB pages (`311m-10`) | 125 pages reach 0.835 vs 0.902 full | policy learns from a few hundred pages |
| embedding table (`mini`) | drop the encoder: frozen token table + BiGRU + feats | WMB 7,809 zero-shot 0.8461 vs 0.8650 `base` (`0.4.0`) | ~1.9 pt under `base` at the CPU speed tier |
| training objective (`mini`) | EMA 0.999 + neighbour smoothing + page-level soft-F1 vs BCE alone | WMB val 0.8739 vs 0.8613 (9 vs 3 seeds) | +1.3 pt val (`docs/objective.md`); used in `0.4.0` |
| rank-128 table (`mini`) | weighted SVD factor of the trained table arm to rank 128, no retraining | WMB test -0.08 pt for 5.8x smaller table (202.4 -> 34.6 MB) | ships in `mini` |
| neutral multi-type corpus (`0.4.0`) | train on a benchmark-neutral 6-type multilingual corpus instead of WMB | zero-shot WMB 7,809 `0.8650`/`0.8461`, WCXB Test `0.8736`/`0.8680`, FineWeb +21.9% tokens | eliminates single-benchmark policy overfitting; ships in `0.4.0` |
| teacher distillation (`0.4.0`) | train `mini` on gold + single `base` teacher soft probs (`extra: neutral-distill`) | lifts CPU `mini` within ~0.2 to 1.9 pts of GPU `base` on ROUGE/word-F1 boards (2.2 pts on WMB 545) | ships in `0.4.0 mini` |
| mmap `.npy` table + split head (`0.4.0`) | replace single ONNX table/head with mmap `.npy` int8 arrays + split stateful fwd/bwd graphs | resident RAM drops to ~200 MB loaded (~275 MB steady; ~35 MB mmap shared across workers) | ships in `0.4.0 mini` |

## Datasets

Three public benchmarks are built from their published sources for scoring and public-board
research studies. The `0.4.0` release models train on a fourth, private benchmark-neutral corpus
(`vendors/neutral/`) so that every public board stays strictly zero-shot.

| dataset | scoring | size | used for |
|---|---|---|---|
| **WMB** (WebMainBench) | ROUGE-5 F1 vs `convert_main_content` (and 545 fine-grained) | 7,825 (7,809 full + 545 test, 529 overlap; research split 6,548 train / 732 val / 545 test) | zero-shot eval for `0.4.0`; training/eval for public-board architecture ablations |
| **WCXB** | word-level F1, official `evaluate.py` | 2,008 (1,497 dev / 511 test, 7 page types) | zero-shot eval for `0.4.0`; policy-divergence studies |
| **DAnIEL** | macro ROUGE-L over 5 languages | 1,689 news articles (`el`, `pl`, `ru`, `en`, `zh`) | zero-shot multilingual eval |
| **neutral** (private) | block-level F1 across 6 page types | 2,035 gold + ~14.2k train-only distilled pages | `0.4.0` release training (not needed to reproduce public-board studies or zero-shot eval) |

### WMB data checks

WMB comes as a 7,809-page corpus plus a 545-page test board that share 529 pages (7,825 labelled
in total). For WMB-trained research runs, the 529 shared pages stay out of training and the
remaining 7,280 split by domain into 6,548 train and 732 val. Rebuilding the WMB data from source
checks itself at each step:

- all 7,809 corpus pages render to `convert_main_content` byte-for-byte
- all 7,825 pages get exact DOM-provenance labels, with no fallback matcher
- the domain split shares no domain between train and test
- the DOM oracle ceiling asserts 0.9914 on test545 and 0.9772 on val732

## Reproduction

Public-board research sweeps and zero-shot evaluations of the shipped `0.4.0` bundles run from a
clean clone on one local GPU (or CPU-only for data prep, scoring, and `mini` benchmarks).

### Install

The extras stack. Install the one for what you are doing:

| to | install |
|---|---|
| prepare data and score, no GPU | `pip install -e ".[repro]"` |
| train a model, or run `base` for predictions | `pip install -e ".[repro,train]"` |
| CPU speed and heuristic comparisons, ONNX export | `pip install -e ".[repro,bench]"` |

`[repro]` is the base: the renderer, the `html2text` scorer, and each board's metric, with no
PyTorch. `[train]` adds the torch stack. On a recent GPU, install the matching torch build from
the PyTorch `cu128` index first so pip treats it as satisfied.

The remaining extras are optional: `[runpod]` launches sweeps on RunPod, `[bench-gpu]` adds
`mineru-html` for the GPU comparison (runs in its own isolated container/pod), and `[test]` runs
the pytest gate suite.

### Prepare the data

Every public board rebuilds from its published source, so you never need a local copy. Each script
downloads, renders, labels, and checks invariants at each step (needs `[repro]`):

```bash
python vendors/wmb/adapter/prepare.py       # data/wmb.jsonl, splits.json, blocks.jsonl (~1.3 GB download)
python vendors/wcxb/adapter/prepare.py
python vendors/daniel/adapter/prepare.py
```

### Train

Training needs `[repro,train]`. An experiment is a YAML spec in `experiments/` that lists only
what differs from its recipe defaults; one command runs it:

```bash
python -m trainers.train experiments/wmb-base.yaml           # WMB 311m-10 research arm, 3 seeds
python -m trainers.train experiments/wmb-mini-pf-confirm.yaml  # WMB mini objective arm
python -m trainers.train experiments/wmb-lite.yaml --smoke   # 20 pages, 1 epoch, seed 0
```

The `0.4.0` release weights are trained with the same runner on the private `neutral` board
(`experiments/neutral-base.yaml` for `base`, and `experiments/neutral-mini-distill.yaml` for
`mini` using single-teacher distillation via `tools/distill_label.py`).

A spec has a recipe (`finetune` for encoder models, `table` for encoder-free `mini`), a board
(`wmb`, `wcxb`, `wcxb-<type>`, `daniel`, `daniel-en`, `neutral`), `seeds` (default 3), and config
keys fixed at the top level or crossed under `sweep:`:

```yaml
name: wmb-depth-97m        # must equal the file name
recipe: finetune
board: wmb
model: 97m
sweep:
  layers: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
```

| key | what it does | default | recipe |
|---|---|---|---|
| `model` | encoder backbone: `311m` (22 layers) or `97m` (12) | `311m` | both |
| `layers` | encoder layers kept | `10` | finetune |
| `head` | `bigru`, `linear`, `transformer` | `bigru` | both |
| `feats` | structural feature groups (`ABC`) or null | null / `ABC` | both |
| `cap` | per-block token width cap; 0 is off | `0` | finetune |
| `emb` | table variant: `fp32` or `int8` | `fp32` | table |
| `epochs`, `steps`, `hidden` | training budget (`steps` overrides `epochs`), head width | `4`, null, `256` | both |
| `init` | warm-start keeper checkpoint path | null | both |
| `batch_size` | head-training batch size (pages) | `8` | table |
| `head_lr` | head learning rate (`finetune` / `table`) | null / `2e-3` | both |
| `enc_lr`, `grad_accum` | encoder learning rate, gradient accumulation | null, `1` | finetune |
| `pos_weight`, `smooth_weight`, `page_f1`, `ema`, `ema_warmup` | objective weighting, neighbour smoothing, soft-F1, EMA | null, `0.0`, `0.0`, `0.0`, false | both |
| `extra`, `extra_weight` | train-only distillation extra (`neutral-distill`) and loss weight | null, `1.0` | table |
| `train_limit` | data-efficiency ladder: train on N val-matched pages | null | both (WMB / WCXB / daniel-en) |
| `holdout` | DAnIEL language held out of training | null | finetune (DAnIEL) |
| `qat_w8a8`, `quant_eval` | quantization-aware W8A8 encoder / post-hoc int8 eval | false, false | finetune |
| `export_test`, `keep` | score test fold, save checkpoint into run folder | true, false / true | both |

Every non-smoke run writes a folder (`run.yaml`, `curves.jsonl`, `log.txt`) and pushes it as one
commit to a private Hugging Face dataset you own (`$HF_RESULTS_DATASET`). Nothing is hardcoded and
no repo is created for you, so create one first; `--smoke` stays local under `data/runs/smoke/`.

For `mini`, `table` trains only the BiGRU head over pooled frozen backbone embeddings. The trained
table arm is factored to rank 128 (`python -m vendors.wmb.adapter.lowrank <arm> --rank 128`), and
`python tools/release.py mini` exports the memory-mapped `.npy` int8 table plus split stateful
forward/backward ONNX head graphs and gates bit-for-bit parity (0 flips at threshold `0.5`) before
publishing.

**The frozen screen.** No fine-tuning: encode once per layer and train only the head. This is the
layer screen behind [Cut the encoder in half](#cut-the-encoder-in-half). Its trainer is archived
at tag `ablations-v1`:

```bash
git checkout ablations-v1
python trainers/frozen.py --benchmark wmb --models 311m --layers all --heads bigru --feats ABC --seeds 1
```

### Score

Score a saved research keeper across all three boards (needs `[repro,train]`):

```bash
python bench/accuracy/predict.py --model wmb-311m-10
```

Score a shipped `mini` bundle against heuristics on WCXB or DAnIEL (`[repro,bench]`):

```bash
python bench/accuracy/heuristics.py --board wcxb --bundle data/bundles/mini
python bench/accuracy/heuristics.py --board daniel --bundle data/bundles/mini
```

For board ceilings and select-all floors, each board has a torch-free scorer (`[repro]`):

```bash
python vendors/wmb/adapter/eval.py --fold test              # DOM oracle ceiling (0.9914)
python vendors/wmb/adapter/eval.py --fold test --selectall  # select-all floor (0.7147)
python -X utf8 vendors/wcxb/adapter/evaluate.py --split test --oracle
```

### Speed, and on a pod

The CPU speed-vs-accuracy sheet against third-party extractors needs `[repro,bench]`. Build the
pinned container from `deploy/docker/Dockerfile` with a bundle from `tools/release.py mini`:

```bash
python bench/speed/cpu_compare.py --bundle data/bundles/mini --fold test --threads 1 --memory
sh deploy/docker/cpu_speed.sh      # pinned 2 vCPU / 4 GB and 1 vCPU / 2 GB runs
```

GPU throughput runs via `bench/speed/gpu_throughput.py --bundle data/bundles/base --device cuda --band` (or `--model 311m-10`).

Nothing here requires a rented machine, though sweeps can run on RunPod via
`deploy/pod/launch.py --spec experiments/<name>.yaml`. It uploads a code snapshot to your private
`$HF_RESULTS_DATASET`, provisions a stateless pod, rebuilds each board from its published source,
pushes run folders and logs back, and terminates itself (`--queue HOURS` waits for GPU capacity).
`tools/pod_logs.py` fetches logs, and `tools/render_tables.py` renders run folders into
`results/*.md`. Full run order, pinned versions, and smoke commands are in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Retraining on your own data

Because the labelling policy is learned rather than baked into rules, htmlsift retrains on your
own labels cheaply (see [Learns the policy fast](#learns-the-policy-fast)). Point a `Benchmark` at
your pages and run a `finetune` or `table` spec.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/daniel-en-ladder-dark.svg">
  <img alt="Cross-lingual policy transfer: 0.4.0 htmlsift mini adapted on English DAnIEL pages and evaluated on 1,214 unseen Greek, Polish, Russian, and Chinese pages" src="docs/assets/daniel-en-ladder.svg">
</picture>

As a clean test of policy adaptation without language or site leakage, warm-starting `0.4.0`
`mini` strictly on **English** DAnIEL pages (`experiments/daniel-en-ladder-neutral-mini.yaml`,
board `daniel-en`, 3 seeds, int8; full table in [`results/daniel-en-ladder.md`](results/daniel-en-ladder.md))
lifts 4-language macro ROUGE-L across all **1,214 unseen Greek, Polish, Russian, and Chinese pages**
from `0.8539` to **`0.8867 ± 0.0026`** at 25 English pages (clearing `readability`'s `0.8826`),
**`0.8999 ± 0.0003`** at 100 pages, and **`0.9157 ± 0.0012`** at 400 pages (beating `readability`
on every unseen language simultaneously).

The one input you supply is per-line labels, built one of two ways depending on your gold format:

- **Element-level annotations** (your gold marks main-content DOM elements): reuse WMB's
  DOM-provenance labeller in `vendors/wmb/adapter/blocks.py`. It renders the page once and marks a
  line as main when one of its source elements is in your annotated set. Exact, no matcher.
- **Clean main-content text** (your gold is extracted text, with no DOM): reuse the WCXB and
  DAnIEL path in `vendors/shared/labeling.py`. It aligns your reference text to the rendered
  blocks and hill-climbs to the word-F1 fixpoint.

Per-board metric, split, and labelling contracts live in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Documentation

- [`docs/PROTOCOL.md`](docs/PROTOCOL.md): metric, splits, rendering, and labelling per board.
- [`docs/CLAIMS.md`](docs/CLAIMS.md): WMB/WCXB/DAnIEL sweep ledger, ceilings, floors, and regeneration commands.
- [`docs/REPRODUCE.md`](docs/REPRODUCE.md): corpus acquisition, environment, and run order.
- [`docs/LIMITS.md`](docs/LIMITS.md): scope limits, caveats, and retractions.
- [`docs/annotation-divergence.md`](docs/annotation-divergence.md): where WMB and WCXB labelling policies disagree.
- [`docs/divergence-examples.md`](docs/divergence-examples.md): concrete page-level divergence examples.
- [`docs/objective.md`](docs/objective.md): the mini's objective changes and what each did.
- [`docs/mini-error-groups.md`](docs/mini-error-groups.md): where the mini still fails, on WMB val.

## Scope & honesty

The load-bearing caveats (full sweep caveats and retractions in [`docs/LIMITS.md`](docs/LIMITS.md)):

- **CPU speed is the heuristic tier, not a raw speed claim.** On one host, in one container,
  `trafilatura` takes ~1.3x `mini`'s median time and `resiliparse` ~0.1x; another CPU moves the
  ratios, and pages over 32k tokens favour `trafilatura`. The win is zero-shot accuracy at the
  heuristic speed tier.
- **Full-set WMB applies only to zero-shot models.** `0.4.0` trains outside WMB (`neutral`), so
  full-set WMB 7,809 is strictly zero-shot. Public WMB-trained research arms train on 6,548 of
  7,809 and report test545 only (never full-set WMB).
- **GPU comparisons note card differences.** `0.4.0 base` (`17.8 pg/s` full-pipeline, `29.8 pg/s`
  model-only) was timed on `NVIDIA RTX PRO 4500 Blackwell`, whereas `MinerU-HTML v1.1`
  (`1.16 pg/s`) was timed on RTX 4090. Never cite the batch-1 median-latency ratio as throughput
  (whale pages over 8,192 tokens set sustained throughput), and never ratio model-only latency
  against a whole-call baseline.
- **Complex tables remain a GPU LLM strength.** On WMB 545 fine-grained, `MinerU-HTML 0.6B`
  (`0.8256` overall) still leads on complex HTML tables (`table_edit` / `table_TEDS`) at ~15x
  lower throughput.
- **311m encoder depth is not decision-grade on WMB test.** `311m-22` beats `311m-10` by 0.37 on
  test545, inside seed noise, so no depth claim is made either way; `97m` is flat from 6 to 12.
- **WCXB has 139 dev/test duplicates**, used as-is; WMB's raw HTML carries the annotators'
  selection marker (`mark-selected`), stripped from our input by `sanitize.py` but visible to a
  competitor fed the raw page.

## License

GPL-3.0-or-later. This repo imports `html2text` as the scorer (WMB's metric is defined against its
output), which is acceptable here because this is a reproduction harness, not a distributed
library. That is why the published `htmlsift` package renders with `lxml` instead and ships under
Apache-2.0.

The GPL covers this harness, not the models it produces. Trained weights are outputs, not a
derivative of the code, so they carry no copyleft obligation: the published `base` and `mini`
weights are **Apache-2.0** (matching the `htmlsift` package and its Hugging Face release repo),
and weights you train on your own data are yours to license as you choose.

## References

- **WMB (WebMainBench).** ROUGE-5 and fine-grained main-content benchmark.
  Liu et al., *Dripper: Token-Efficient Main HTML Extraction with a Lightweight LM*.
  [arXiv:2511.23119](https://arxiv.org/abs/2511.23119) ·
  [repo](https://github.com/opendatalab/WebMainBench)
- **WCXB (Web Content Extraction Benchmark).** Foley, *WCXB: A Multi-Type Web Content
  Extraction Benchmark*. [arXiv:2605.21097](https://arxiv.org/abs/2605.21097) ·
  [repo](https://github.com/Murrough-Foley/web-content-extraction-benchmark)
- **DAnIEL.** Multilingual news corpus (Mutuvi et al.,
  [LREC 2020](https://aclanthology.org/2020.lrec-1.509/)); main-content scoring follows
  *Multilingual Evaluation of Main Content Extractors for Web Pages*, SIGIR 2025
  ([ACM](https://dl.acm.org/doi/10.1145/3726302.3730234)).
- **Backbone.** granite-embedding-311m-multilingual-r2
  ([HF](https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2)).
