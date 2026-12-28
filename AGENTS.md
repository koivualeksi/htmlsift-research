# AGENTS.md

Orientation for anyone working in this repo, human or agent.

## What this is

One job: someone reads the writeup, clones this repo, and reproduces a number.
Nothing else earns a place here. This is the reproduction harness behind
[`htmlsift`](https://github.com/koivualeksi/htmlsift), a contextual web
main-content extractor; the models are trained, benchmarked, and checked here, and
published through the `htmlsift` package.

It is a public artifact, and its credibility is partly typographic: no emoji, no
decorative headers, no marketing prose, no file that exists only to look thorough.
A comment explains *why*, never *what*. A broken invariant should raise, not be
swallowed by a fallback that hides the bug.

## Layout

One directory per benchmark under `vendors/`, split by provenance rather than by
function.

| path | contents |
|---|---|
| `vendors/<board>/upstream/` | their code, vendored verbatim. Diffs empty against the commit named in that board's `README.md`. Their licence and headers, no edits. |
| `vendors/<board>/adapter/` | our code for that board: acquire, resolve, clean, label, benchmark. Fits their data and format to this repo. |
| `vendors/<board>/data/` | corpus landing site. Gitignored, created by the adapter, never committed. |
| `vendors/<board>/README.md` | provenance: repo, path, commit, licence, and the sha256 of every acquired file. |
| `vendors/neutral/` | multilingual block-labeled board across six page types (`neutral`), plus optional train-only teacher distillation (`neutral-distill`, `distill/` on HF); private source (third-party page HTML is never vendored or redistributed); its `README.md` records the pin. |
| `vendors/shared/` | board-agnostic data-prep and sweep config used by more than one board and never run at inference (labeling primitives, the arm matrix). |
| `core/` | board-agnostic model primitives only: encoder, heads, pooling, quant, band attention (`band.py`), the keeper loader, and the training-only page helpers (`training.py`). Render, prep, and features come from the `htmlsift` package. Nothing names a benchmark; nothing trains. |
| `trainers/` | board-agnostic training: `train.py` (the one entry point: spec or `run.yaml` in, run folders out), `spec.py` (spec loading and expansion), `runs.py` (the run store on HF), `loop.py` (the two epoch loops), and `recipes/` (what one run does: `finetune`, `table`). Runs training, never inference. The finished ablation trainers (frozen screen, features-only, XGBoost head) live at tag `ablations-v1`. |
| `experiments/` | committed sweep specs, one YAML per experiment, named by its file; each lists only what differs from its recipe's shipped config. A launcher, not the record: each run records its own resolved config. |
| `bench/` | offline harnesses that consume the library layer and produce writeup numbers. `accuracy/` is cross-board F1 through the `Benchmark` seam; `speed/` is the WMB speed spine (CPU compare, GPU throughput, per-stage latency). |
| `export/` | the shipped `mini` artifact's lifecycle: pure-NumPy fp16 + `r64 int4-asym` + 64k BPE export (plus legacy ONNX), and the parity gate that reproduces the torch mini bit-for-bit. |
| `tools/` | laptop-side results transport: run folders down into `results/*.md`, a kept run's checkpoint into the model repo (`promote.py`), pod logs back from the results dataset. Run by hand, never at inference. |
| `deploy/` | how the pinned stack is materialised to run: `deploy/pod/` (metered provisioning; pods mount no volume and build each board from its published source), `deploy/colab/` (headless Colab runner staging snapshots through HF), and `deploy/docker/` (local images). Never imported by the reproduction pipeline. |
| `results/` | rendered result tables the writeup and README cite. Committed; raw artifacts are not. |
| `tests/` | the gate tests below, plus unit tests. |

## The reproduction gate

Gate module by module as work proceeds, not once at the end. A module is not done
until its invariant passes on this repo's own run.

| module | invariant |
|---|---|
| render | the html2text scorer reproduces `convert_main_content` from stored `main_html` byte-identically, 7,809/7,809. Model input and labels render through `htmlsift.core.render` (lxml). |
| model input | `tools/fingerprint.py` on the pinned `htmlsift` matches its entry in `tools/fingerprints.json`. |
| pruner | vendored `extract_main_html` is byte-identical to upstream; composed with the scorer it reproduces the reference markdown byte-identically on the fixture. |
| corpus | no board `track_id` in the training pool; pool = 7,809 − 529 = 7,280, asserted. |
| labels | DOM-provenance labels for every page, 0 fallbacks, no matcher; harvested before sanitization strips the selection marker. |
| sanitize | applied symmetrically to model input and label generation; eval references stay verbatim. |
| split | domain-grouped, fixed seed, zero domain overlap asserted. |
| eval | ROUGE vendored, never reimplemented; predictions are the package's own pruned html (`htmlsift.core.prune`, imported) through WMB's html2text; oracle ceiling asserted (test 0.9914 / val 0.9772). |
| model | encoder dtype resolves to fp32; every run prints its resolved parameter dtype. |
| bench | speed comparisons run only over pages both sides measured; the harness refuses otherwise. |
| export (mini) | NumPy (and legacy ONNX) parity reproduces the torch mini bit-for-bit through the shipped forward: 0 flips at the 0.5 threshold. |

Drift anywhere in the html2text config, the mean-pooling, the window boundaries, the
0.5 threshold, or the DOM serializer silently decouples the writeup from the artifact.

## Where changes go

The `htmlsift` package is the single source of the inference path: render, features,
prep_page, and the `mini` forward (`base` and `band.py` live in this repo). This repo imports it at a pinned version and keeps no
copy. Before a package change that touches its `core/` is merged, and before every
package release, run `tools/fingerprint.py` against it (install the branch from GitHub).

- Fingerprint unchanged (an output-only or speed-only change): package only. The
  current bundle stays.
- Fingerprint changed (the model input changed): a new package version and a bundle
  retrained on it, released together. Record the new fingerprint here. Exception: if the
  current bundle scores identically to 4 dp on every board on the rebuilt data, record
  the fingerprint and keep the bundle (0.3.0: the C0 strip changed 10 DAnIEL/WCXB pages,
  no score moved).
- New weights on the same inputs: this repo builds the bundle; the package pins its
  SHA.

## Conventions

- **Adapt around upstream code, never inside it.** If `upstream/` is not verbatim,
  the claim that ROUGE and `extract_main_html` are vendored rather than reimplemented
  cannot be checked by anyone.
- **Acquisition always starts from the published source.** A new user has no local
  copy, and that new user is the only audience this repo has. The one exception is
  `vendors/neutral/`, a private dataset: never needed to reproduce a published number.
- **Read results down a column, never across a row.** The benchmarks encode different
  labelling policies, so cross-board numbers are policy comparisons, not model rankings.
  No model is trained on a board it is scored against.
- **Zero-shot vs. in-domain WMB/WCXB splits:**
  - **In-domain (training on WMB or WCXB):** Internal `train`/`val`/`test` splits (`splits.json`) exist **solely** for training and data-efficiency ladders on that board. Never report full-set WMB (`fold="all"`) for a WMB-trained model (training uses 6,548 of 7,809).
  - **Zero-shot (models trained outside the target board, e.g. `neutral`):** Always evaluate on **all data** of the public board — **WMB 7,809 ROUGE-5 (`fold="all"`)**, **WCXB `dev` (1,497) + `test` (511)**, and **DAnIEL (1,689)**. Never evaluate zero-shot models on WMB's internal `val` (732) or `test` (544) ROUGE-5 splits (WMB 545 is only for the fine-grained `USE_LLM` benchmark). `bench/accuracy/predict.py` enforces this by default.
- **Never commit data, weights, caches, or run outputs.** Corpora are read from
  configured paths. `data/` is ignored in full.

## Documents

| need | file |
|---|---|
| metric, splits, rendering, labelling per board | `docs/PROTOCOL.md` |
| every published number and the command that regenerates it | `docs/CLAIMS.md` |
| corpus acquisition, environment, run order | `docs/REPRODUCE.md` |
| scope limits, caveats, and retractions | `docs/LIMITS.md` |
| the mini's objective changes and what each did | `docs/objective.md` |
| where the mini still fails, on WMB val | `docs/mini-error-groups.md` |

## Licence

GPL-3.0-or-later. This repo imports `html2text` as the scorer (WMB's metric is
defined against its output), which is acceptable here and only here: it is a
reproduction harness, not a distributed library. That is the reason the published
package renders with lxml instead and can be Apache-2.0.
