# REPRODUCE

Regenerate the published artifacts from a clean clone. Read only this file to
run; the per-board `README.md` files carry provenance (source, commit, sha256)
and are reference, not run steps.

## Environment

- Python >= 3.11
- Install the reproduction dependencies (pinned):

      pip install -e ".[repro]"

  `-e` installs the repo as an editable namespace package: the repo root goes on
  `sys.path`, so `core/`, `vendors/` and `trainers/` import absolutely and
  `python -m trainers.train` runs against the working tree, not an installed
  snapshot. It also resolves the pinned reproduction dependencies:
  `huggingface-hub==1.12.2`,
  `lxml==6.1.1`, `html2text==2025.4.15`, `tldextract==5.3.2`, `jieba==0.42.1`
  and `rouge_score==0.1.2`. The `html2text` and `lxml` pins are load-bearing for
  byte-identity (render and DOM serialization); `jieba` and `rouge_score` are
  load-bearing for the scores. Another version does not reproduce
  `convert_main_content` or the ROUGE numbers. (`lxml` 6.1.1 was verified
  byte-identical to the 5.4.0 baseline across the whole corpus: the lxml render
  of model input and labels, 7,825/7,825 (`wmb/blocks.py`).)

- GPU training or model eval additionally needs the torch stack:

      pip install -e ".[repro,train]"

  `torch==2.11.0`, `transformers==5.15.0`, `numpy==2.2.6`. A local GPU is
  sufficient -- nothing here requires RunPod. On a pod or a newer card, install
  the matching `torch` from the pytorch cu128 index first.

- Metered GPU runs (operator only) need `pip install -e ".[runpod]"`, plus
  `RUNPOD_API_KEY`, `HF_TOKEN` and a private `HF_RESULTS_DATASET` in `.env` (and a
  private `HF_MODELS_REPO` for a bench run); `launch.py` refuses a public repo. A pod
  runs one spec: `launch.py` loads and expands it on the laptop, so a bad spec fails
  before anything is paid for, and takes the boards to build from its configs. Pods
  mount no volume: the code snapshot travels through the dataset under `code/`, each
  pod rebuilds its boards from the published source on its own Linux render (the WMB
  serialize gate runs before training), pushes every run folder as the run ends, and on
  exit pushes its logs under `logs/<spec>-<launch>/`. A restarted container resumes its
  launch, skipping the runs already pushed.

      python deploy/pod/launch.py --spec experiments/wmb-lite.yaml --smoke   # 1-epoch pod check
      python deploy/pod/launch.py --spec experiments/wmb-mini.yaml --queue 12   # wait for a GPU
      python tools/pod_logs.py --run <name>                                  # its logs, after exit

## WMB training data

    python vendors/wmb/adapter/prepare.py

Downloads the source (~1.3 GB), builds the corpus, and writes the training data
under `vendors/wmb/data/`:

- `wmb.jsonl` — the merged, `track_id`-keyed corpus (7,825 records)
- `splits.json` — per-record source, train/val fold, and stratification `level`
- `blocks.jsonl` — per-line blocks, labels and gold-free box sizes (the training data)

`prepare.py` runs `acquire -> collapse -> repopulate -> split -> blocks`, and every
stage prints its own gate result and stops the chain on failure. The `repopulate`
stage is the render gate: the `html2text==2025.4.15` scorer reproduces
`convert_main_content` from each stored `main_html` byte-for-byte, 7,809/7,809 (the
7,280-page train pool plus the 529 shared with the board). Labels are DOM provenance
by construction — `htmlsift.core.render`'s per-line source maps each rendered line to its
elements — so every page is labeled exactly, with no matcher and no fallback. The
final self-check asserts all 7,825 records are present:

    blocks.jsonl: 7825 pages, every page labeled (no fallback)

`acquire` downloads ~1.3 GB and `collapse` deletes the two source files after
merging, so a full re-run re-downloads. To rebuild only the blocks off an
existing `wmb.jsonl`, run `python vendors/wmb/adapter/blocks.py`; add
`--feats ABC` to also gather the structural features on the same render into
`feats.jsonl` (table-embedding arm; column spec in `PROTOCOL.md`).

## WMB model training

Training runs an experiment: a YAML spec in `experiments/` that names only what differs
from the shipped config (key table in `README.md`). Selection is val-only, so the depth
screen records each run's val ROUGE-5 and scores no test:

    python -m trainers.train experiments/wmb-depth-311m.yaml
    python -m trainers.train experiments/wmb-depth-97m.yaml

The spec expands into one run per config and seed (swept keys crossed, seeds innermost).
Each run trains through `core` (encoder truncated to N layers + fresh final LayerNorm +
head, per-block BCE, best epoch on val) and writes `data/runs/<run_id>/`: `run.yaml`
(resolved config, git SHA and dirty flag, `htmlsift` version, host, `result` with
`best_val` and `best_epoch`), `curves.jsonl` (val, block F1 and loss per epoch, so the
basis can be best-epoch or epoch-mean, chosen at analysis time) and `log.txt`. The folder
is pushed to `runs/<run_id>/` on `$HF_RESULTS_DATASET` in one commit when the run ends;
the run refuses to start unless that dataset is private and writable. `feats: ABC`
trains with structural columns concatenated at the head, z-scored on the train fold, and
requires `feats.jsonl` (from `blocks.py --feats ABC` above). A local CPU smoke before any
GPU spend (20 pages per fold, 1 epoch, seed 0 only, kept under `data/runs/smoke/`, never
pushed):

    python -m trainers.train experiments/wmb-lite.yaml --smoke

Every run gets a fresh id; nothing is deduplicated, so running a spec again adds runs
beside the old ones. A restarted pod passes its launch id as `$LAUNCH` and skips only that
launch's finished runs. `python -m trainers.train <dir>/run.yaml` reruns one run.
`qat_w8a8: true` trains the int8 encoder. GPU training (RunPod) is metered and launched
by hand.

Test is spent once on the chosen keeper, not on every run: `export_test` (on by default)
writes the val and test probs to `data/probs/<run_id>/`, scores them through the eval gate
below and adds `test_f1` to the run's result:

    python -m trainers.train experiments/wmb-base.yaml

The `table` recipe (`experiments/wmb-mini.yaml`) keeps its checkpoint as `ckpt.pt` in the
run folder and, with `export_test`, reloads it through `core.loader.build_infer`, the same
path `bench/accuracy/predict.py --ckpt` uses. An fp32-table run is also scored with an
int8 table (`*_int8_f1`), the 0.2.x mini's numerics.

`keep: true` saves any run's checkpoint as `ckpt.pt` in its run folder, pushed with the
run. A kept run becomes a keeper, the checkpoint `bench/` and `tools/release.py` load from
the model repo as `<board>/ckpt/<arm>_s<seed>.pt`, only when promoted by hand:

    python tools/promote.py <run-id> --dry-run     # source and target
    python tools/promote.py <run-id>               # --replace to overwrite a keeper

Shipping it in the package is then an edit of the keeper constants in `tools/release.py`.

The `0.5.0` `mini` release (`htmlsift==0.5.0`, release commit `86db114` on
`koivualeksi/htmlsift-release`) ships a 64k pruned BPE tokenizer (`export/prune_bpe.py`), `r64
int4-asym` mmap table, and pure-NumPy fp16 `StructNet` + Lockstep BiGRU head via
`python tools/release.py mini --ckpt <path> --tokenizer-dir <dir>` (gated by
`export/gate.py:parity_struct_numpy`, `0` flips, no `onnxruntime`). Its PyPI fingerprint
(`416b3189a07affd4`) differs from `0.4.1`'s `de3d2754e2c3ec53` solely because
`tools/fingerprint.py` tokenizes with `resolve_bundle("mini")["tokenizer"]` (64k pruned vocab vs
262k).

The `0.4.0` release models (`htmlsift==0.4.0` and `0.4.1`, release commit `954f6d0` on
`koivualeksi/htmlsift-release`) train on the private `neutral` board (`experiments/neutral-base.yaml`
for `base`, single-teacher distillation via `tools/distill_label.py` +
`experiments/neutral-mini-distill.yaml` factored to rank 128 for `mini`), and ship via
`python tools/release.py mini` (mmap `.npy` int8 table + split stateful fwd/bwd ONNX head) and
`python tools/release.py base`.

For the public-WMB `0.3.0` mini (`a86f08a`, tag `v0.3.0`), train the chosen objective arm
(`docs/objective.md`), promote each seed's run, derive the rank-128 keepers (on the Linux render:
the factor is fit on WMB train renders), then build, gate and publish the bundle:

    python -m trainers.train experiments/wmb-mini-pf-confirm.yaml
    python tools/promote.py <run-id>               # the feat_drop 0.0 runs of seeds 0, 1, 2
    python -m vendors.wmb.adapter.lowrank 311m-table-bigru-fABC-nb1-pf4-ema0.999 --rank 128 --push
    python tools/release.py mini                   # build + gate under data/bundles/mini
    python tools/release.py mini --push            # + upload to koivualeksi/htmlsift-release

`train_limit` trains on stratified nested prefixes of the training pool matched to val's
level distribution. It is the data-efficiency ladder in `CLAIMS.md`, val-only:

    python -m trainers.train experiments/wmb-ladder.yaml

## WMB evaluation

The board metric is ROUGE-5 F1 against `convert_main_content` (their
`calc_rouge_n_score`, vendored). Predictions are the package's own pruned html
(`htmlsift.core.prune`) through WMB's html2text, so the oracle (gold labels) bounds every
model result and is the eval gate:

    python vendors/wmb/adapter/eval.py            # test fold
    python vendors/wmb/adapter/eval.py --fold val # val fold

Expected, frozen from this repo's run and asserted on every run (the ORACLE line before each
also prints n, P and R):

    ceiling gate OK: 0.991384 == 0.991384         # test545, n=544, F1 0.9914
    ceiling gate OK: 0.977170 == 0.977170         # val732, n=732, F1 0.9772

Drift in the render config, the serializer or the scorer trips the ceiling
assertion. A model checkpoint's exported per-block probabilities are scored the
same way:

    python vendors/wmb/adapter/eval.py --probs <probs.jsonl> [--fold val] [--threshold 0.5]

The select-all floor (every block selected) is scored the same way — context for a
model number, not a gate (`CLAIMS.md`):

    python vendors/wmb/adapter/eval.py --selectall [--fold val]

## WCXB training data

    python vendors/wcxb/adapter/prepare.py

Runs acquire -> collapse -> blocks -> labels and writes, under
`vendors/wcxb/data/`:

- `wcxb.jsonl` — dev+test corpus, `track_id`-keyed (2,008 records)
- `splits.json` — `track_id` -> source, fold (dev = train 1,497 / test 511)
- `blocks.jsonl` — per-page rendered blocks (2,008 pages, `render_hidden=True`)
- `labels.jsonl` — per-block 0/1 targets, dev only (1,497 pages)

Each stage asserts its invariant (stem pairing + manifest sha256 in acquire;
1,497 / 511 / 2,008 counts in collapse; 2,008 pages in blocks). The labeler's
self-check is the ceiling, frozen and asserted:

    label ceiling (mean F1): 0.9890   (dev, n=1471 scoreable)

WCXB's dev/test split is used verbatim (no custom fold); test is never labeled.
The source tree is kept — their `evaluate.py` reads it — so a re-run re-verifies
against the cache. To rebuild only blocks+labels off an existing `wcxb.jsonl`:
`python vendors/wcxb/adapter/blocks.py` then `labels.py`; add `--feats ABC` to the
`blocks.py` call to also write `feats.jsonl` (table-embedding arm).

## WCXB model training

Train on WCXB-dev and score test:

    python -m trainers.train experiments/wcxb-depth-311m.yaml
    python -m trainers.train experiments/wcxb-depth-97m.yaml

Same recipe and run folders as WMB, fit to WCXB through its `Benchmark`
(`vendors/wcxb/adapter/benchmark.py`): pages are built from `blocks.jsonl` +
`labels.jsonl` (dev only), and the val monitor is word-F1 against `main_content` (text
assembly, not a DOM re-render). There is no carved val fold -- dev is both the train set
and the selection monitor -- so the honest number is the test board below; `export_test`
writes each run's val+test probs to `data/probs/<run_id>/` and adds test F1 to its result.
`train_limit` is refused on this board, since its val is its training set. A local CPU
smoke before any GPU spend:

    python -m trainers.train experiments/wcxb-depth-97m.yaml --smoke

### Article ladder (`wcxb-article`)

The data-efficiency ladder on one page type, in `CLAIMS.md`. Board `wcxb-article` narrows
every fold to articles and carves its own val: dev articles byte-identical to a test article
are dropped, the rest split by registrable domain into a 200-page val and a 513-page pool,
and `train_limit` takes nested seeded subsets of the pool. Test is all 257 test articles,
with the 155 from domains no dev article has scored beside it (`test_domain_disjoint_f1`).
Each spec gives every rung the same `steps` budget; the `-init` specs start from the shipped
keeper (`init`) instead of a fresh head or the pretrained backbone, and need
`HF_MODELS_REPO`:

    python -m trainers.train experiments/wcxb-article-ladder.yaml               # mini, scratch
    python -m trainers.train experiments/wcxb-article-ladder-init.yaml          # mini, from shipped
    python -m trainers.train experiments/wcxb-article-ladder-base.yaml          # base, scratch
    python -m trainers.train experiments/wcxb-article-ladder-base-init.yaml     # base, from shipped

Then score and render. The base's zero-shot row needs its probs first (a GPU model: run it
on a pod, or wait for it on CPU); the mini runs are factored to rank 128 and scored on CPU
by the harness; the third-party extractors are scored on the same pages:

    python bench/accuracy/predict.py --ckpt wmb/ckpt/311m-10_s1.pt --benchmark wcxb-article         --fold val --out data/ladder/zero-shot-base-val.jsonl            # and --fold test
    python bench/accuracy/ladder.py                    # -> results/wcxb-article-ladder.md
    python bench/accuracy/heuristics.py --board wcxb-article --bundle data/bundles/mini

## WCXB evaluation

The board metric is word-level F1 against plain-text `main_content`, scored by
their `evaluate.py` verbatim. Predictions are the selected blocks assembled into
text; the oracle (best selection) bounds every model result and is the gate:

    python vendors/wcxb/adapter/evaluate.py --split test --oracle

The oracle ceiling is frozen and asserted at **F1 0.9933** over the 511 test pages
(`ORACLE_CEILING`); the shipped `evaluate.py` prints its own per-type table.

A model's output is scored the same way — either a run's exported per-block probs
(`--probs`, thresholded and assembled into text exactly as the oracle) or a
`{file_id: text}` json (`--preds`):

    python -X utf8 vendors/wcxb/adapter/evaluate.py --split test --probs <probs.jsonl> [--threshold 0.5]
    python vendors/wcxb/adapter/evaluate.py --split test --preds <model_out.json>

`--probs` scores the whole split and asserts its count (511 test / 1,497 dev), so
a partial smoke export does not pass — it is the full-board scorer. The select-all
floor is scored the same way (`CLAIMS.md`):

    python -X utf8 vendors/wcxb/adapter/evaluate.py --split test --selectall

Both write `data/eval/wcxb_test_<tag>_preds.json`, re-scorable with the shipped
scorer beside the tree (add `-X utf8` on Windows — their loader omits `encoding=`):

    python vendors/wcxb/data/evaluate.py --split test --results <preds.json> --per-type

## DAnIEL eval board

Appendix board, eval-only, ROUGE-L against the `<p>`-derived gold (metric and
caveats in `docs/LIMITS.md`). Build the corpus, blocks and oracle labels:

    python vendors/daniel/adapter/prepare.py   # acquire -> collapse -> blocks -> labels

Writes, under `vendors/daniel/data/`:

- `daniel.jsonl` — 1,689 paired records (html + `<p>`-derived gold + language)
- `blocks.jsonl` — per-page rendered blocks (`render_hidden=False`)
- `labels.jsonl` — per-block oracle labels (align + word-F1-optimal selection)

Each stage asserts its invariant (manifest sha256 + 1,689 / 2,120 / 2,089 counts
in acquire; 1,689 and the per-language split el 273 / pl 274 / ru 266 / zh 401 /
en 475 in collapse; 1,689 in blocks and labels). The labeler's self-check is the
word-F1 selection ceiling, frozen and asserted:

    word-F1 selection ceiling: 0.9870

The board metric is ROUGE-L per language; the oracle (gold-labeled block-text
join) bounds every model result and is the gate:

    python vendors/daniel/adapter/eval.py

Expected, frozen and asserted (ROUGE-L macro F1), with the per-language table:

    ORACLE/daniel1689 macro F1 0.9816 (micro 0.9838)
      el 0.9922  pl 0.9694  ru 0.9627  en 0.9962  zh 0.9875

A model or baseline's text output is scored the same way (`--preds` is a
`{track_id: text}` json), and the select-all floor with `--selectall` (`CLAIMS.md`):

    python vendors/daniel/adapter/eval.py --preds <out.json>
    python vendors/daniel/adapter/eval.py --selectall

## DAnIEL leave-one-language-out and cross-lingual transfer

Two DAnIEL experiments train:

1. **Leave-one-language-out (`daniel`, `holdout`):** sweeps `holdout` over the five languages; each
   run trains on the other four and scores the held-out language as its test fold. A `daniel` run
   without `holdout` is refused before training, and the `table` recipe has no holdout:

       python -m trainers.train experiments/daniel-lolo.yaml

   For a single language, sweep only that one (`holdout: [Chinese]`) in a spec of its own.

2. **Cross-lingual policy transfer (`daniel-en`):** carves English into 400 train / 75
   domain-disjoint val pages, warm-starts `0.4.0` `mini` on nested English subsets (`25`–`400`),
   and scores all 1,214 unseen `el`/`pl`/`ru`/`zh` pages (`results/daniel-en-ladder.md`):

       python -m trainers.train experiments/daniel-en-ladder-neutral-mini.yaml
       python tools/render_tables.py results/daniel-en-ladder.md

## Cross-board generalization

Run a keeper checkpoint over every board, each scored by that board's own metric.
`--model` is `<board>-<arm>`, split on the first hyphen to locate
`<board>/ckpt/<arm>_s<seed>.pt` in the model repo:

    python bench/accuracy/predict.py --model wmb-311m-10 --boards wmb,wcxb,daniel --push

Each (board, seed) is one eval run in the experiment `generalization`, pushed as it
finishes. `--limit` makes them smoke runs, kept in `data/runs/smoke/` and never pushed;
a pushed run that did not cover a whole board still makes the renderer refuse the table.

## CPU speed comparison (§7)

`bench/speed/cpu_compare.py` times our model against the third-party extractors (trafilatura,
resiliparse, readability) on WMB CPU-side and scores each through the board metric.
Speed is extraction only, html2text off the clock (§7). Every method is scored over one
population — the cmc-scored pages — on both axes: an empty return is timed and scores as
an empty prediction (F1 0 vs non-empty gold), only a crash is excluded (asterisk). The
published figure is the **ratio** with its size dependence, never an absolute: a cgroup
CPU cap fixes the thread count, not the host microarchitecture, so absolute ms does not
carry across machines. On CPU we are not faster than the heuristics (`LIMITS.md`); the
ratio is reported honestly and size-bucketed. The mini is timed through the installed
package on a bundle directory (`--bundle`); the published figures are the 0.3.0 mini's, from
the two container runs below (`CLAIMS.md`). Methods are timed page by page in rotating
order, and `--memory` records each method's resident memory in its own process. An encoder
keeper via `--ckpt`/`--model` is slower and not the CPU competitor.

Run it in the pinned container so the render stack (Python 3.13 + lxml 6.1.1, the §4
render-gate versions) and the extractor versions are fixed, and the report records the
CPU model, the visible core count and the pinned versions it ran on. The published runs, on
Linux from the repo root:

    docker build -f deploy/docker/Dockerfile -t htmlsift-bench .
    python tools/release.py mini                   # the bundle, under data/bundles/mini
    sh deploy/docker/cpu_speed.sh                  # 2 vCPU / 4 GB and 1 vCPU / 2 GB, one thread

Data and the bundle mount read-only at run time, never baked (§2), and nothing is fetched
(`HF_HUB_OFFLINE=1`). `--cpuset-cpus` pins which cores, `--cpus` how many and `--memory`
the RAM. The thread count is part of the claim, not just hygiene: our ONNX forward gains on
more cores (ORT intra-op) while a single trafilatura call cannot (GIL-bound), so handing ORT
more threads than trafilatura would manufacture an unfair win (§7). Both published runs
pin ORT to one thread (`--threads 1`), as trafilatura runs; the single-threaded lxml
render+prep floor caps any threaded gain regardless. The runs write `results/speed-wmb.md`
(2 vCPU) and `results/speed-wmb-1vcpu.md` (1 vCPU); an encoder keeper via `--ckpt` writes
`results/speed-wmb-<model>.md`.

## GPU throughput vs MinerU-HTML v1.1 (§7)

Two harnesses, two pods, one card type. `bench/speed/gpu_throughput.py` batches an encoder
keeper over WMB test545 and reports sustained pages/s (full pipeline and model-only) with
batch-1 p50/p90; `bench/speed/gpu_dripper.py` runs MinerU-HTML v1.1 through vLLM over the
same pages and scores it html-mode through `WMB.score_text`. The competitor's stack (vLLM
0.11.1, torch 2.9) collides with `[train]`, so it always runs on its own pod from the
`vllm/vllm-openai` image (`pyproject.toml` `[bench-gpu]`, `deploy/pod/pod_dripper.sh`). The
comparison holds only on the same card type — the published rows are all RTX 4090:

    python deploy/pod/launch.py --bench gpu_throughput --gpu "<card>" --name thr311  --args "--model 311m-10 --device cuda"
    python deploy/pod/launch.py --bench gpu_throughput --gpu "<card>" --name thr311b --args "--model 311m-10 --device cuda --band"
    python deploy/pod/launch.py --bench gpu_throughput --gpu "<card>" --name thr97q  --args "--model 97m-6-qat --device cuda"
    python deploy/pod/launch.py --bench gpu_throughput --gpu "<card>" --name thr040  --args "--bundle base --device cuda --band"
    python deploy/pod/launch.py --dripper --gpu "<card>" --name dripper-v11 --args "--device cuda"

Both harnesses print their report and write it to `results/` on the pod; nothing is pushed.
Pull the pod logs (each pod pushes them to the results dataset on exit) and copy the
tables into `results/throughput-wmb.md` (one row per arm; the writer merges rows) and
`results/dripper-wmb.md`:

    python tools/pod_logs.py --run thr311      # likewise thr311b, thr97q, dripper-v11

Speed rows are one run of the seed-0 keeper; the F1 beside base is its shipped seed s1 through
the package, and beside 97m-6-qat the 3-seed predict ledger (`results/generalization.md`). Pods are metered and human-launched (§2).

## Results tables

The run folders on the HF dataset render to `results/`:

    python tools/render_tables.py

Eight files are the old result ledgers converted to run folders (run.yaml's `legacy`
block names the source line, and the latest record per cell wins, as it did): the WMB
frozen screen, WMB fine-tune and its QAT ledger, the three WCXB ledgers, the DAnIEL LOLO
holdouts, and the generalization matrix, which also takes every eval run `predict.py` has
pushed since. Every other file is one experiment of new runs (`results/wmb-mini.md` is
`experiments/wmb-mini.yaml`): one row per config with its seeds pooled, nothing
deduplicated, and every run listed by id and commit below it. Legacy val tables render
once per basis — epoch-mean (the §6 selection basis) and best-epoch (what the kept
checkpoint realizes) — with the epoch budget as a row dimension, since neither basis
is comparable across budgets. Full-pool runs, the train-limit ladder and the LOLO
holdouts are separate tables: one cell never averages two populations.
