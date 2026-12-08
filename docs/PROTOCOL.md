# PROTOCOL

Metric, splits, rendering and labeling per board. Numbers carry their population
and basis; the commands that regenerate them are in `REPRODUCE.md`.

## Model

Board-agnostic (`core/`). A page's blocks are `\n`-joined and encoded in one
forward pass by a granite-embedding backbone truncated to N of its layers with a
fresh trainable final LayerNorm (parameters fp32, bf16 autocast on the forward).
Each block's tokens are mean-pooled (fast-tokenizer offset_mapping) to one vector;
a per-block head (BiGRU / linear / transformer) emits a logit; sigmoid at 0.5
selects. Pages over 8,192 tokens are encoded in 50%-overlap windows and stitched by
most-interior-token ownership -- a trained-in property, so training samples and
inference cannot diverge. Training is per-block BCE with `pos_weight`, AdamW
(encoder 2e-5 / head 1e-3), warmup then linear decay, checkpoint on best val. Every
arm runs at 3 seeds, compared on epoch means; sub-1-pt val differences are not
decision-grade. `python -m trainers.train experiments/<name>.yaml` expands a spec into
runs and drives this loop; each board's data and val metric reach it through that
board's `Benchmark` (`vendors/<board>/adapter/benchmark.py`)
(`REPRODUCE.md`).

**Delivered models.** A claim about a delivered model (`0.4.0` `mini`/`base`, `0.3.0` `mini`/`base`,
`0.2.x` `mini`) is its one shipped seed run through the `htmlsift` package, never a seed mean.
For `0.4.0`, both models train on the private benchmark-neutral `neutral` corpus, so every public
board (including full-set WMB 7,809 and WMB 545 fine-grained) is strictly zero-shot. WMB takes the
package's `output="html"` through WMB's own html2text (below; WMB 545 fine-grained takes
`output="markdown"`); DAnIEL and WCXB take `output="text"` as-is into their vendored scorers
(DAnIEL macro over its five languages, WCXB per-page word-F1). Seed means are kept for research
arms that are not delivered.

## WMB

**Metric.** ROUGE-5 F1 against `convert_main_content`, their `calc_rouge_n_score`
vendored and never reimplemented (`vendors/wmb/upstream/`). Both sides are tokenized
with `jieba.lcut`, n=5, arithmetic mean over records. The reference is rendered
markdown: `html2text==2025.4.15` (the scorer) over the stored `main_html`, reproduced
byte-for-byte by the `repopulate` render gate (7,809/7,809; `REPRODUCE.md`). Test is
n=544, not 545, because one board page (`2fe1c202`) carries no `cmc` reference and the
scorer reads `r.get('cmc')` and skips it. A prediction is the package's own pruned html
(`htmlsift.core.prune`, imported) through that same html2text with WMB's parameters, so research
and package give identical numbers and the package's lxml markdown renderer never enters the
score. Earlier research tables scored WMB with WMB's whole-element pruner (`extract_main_html`),
about 0.001 higher; comparisons within one table are unaffected.

**Split.** Domain-grouped so no domain spans folds. `tldextract` (offline snapshot)
groups the pool by registered domain, seed 20260815, 10% to val (545 domains / 732
pages), and zero train/val domain overlap is asserted, not assumed. The 545-page test
board and the 529 pages it shares with the corpus stay out of training: the pool is
7,809 minus 529, i.e. 7,280 (6,548 train + 732 val), and "no 545 `track_id` in the
pool" is an assertion in the split, not a comment.

**Rendering.** `htmlsift.core.render` (lxml), `render_hidden=False` (the default). WMB's
reference is built by a pruner that also skips `display:none`, so the model input is
rendered under the same visibility rule as the reference. The renderer, the flag and
the serializer must be identical across blocks, inference and eval-prediction
assembly, or labels do not transfer.

**Labeling.** DOM provenance by construction, with no matcher and no marker injection.
`htmlsift.core.render.render_tree`'s `line_src` maps each rendered line to the DOM elements that
produced it, and a line is positive iff its elements fall in the main set. The
`cc-select` annotation is harvested **before** sanitization strips it; inverting that
order is silent label leakage. Every page labels exactly: 7,825/7,825, 0 fallbacks.
The same render also records each line's gold-free box: the line count of the largest
element that contains it and no positive line, a line being inside an element iff all
of its source elements are. It is training-only (the `fp_box` loss reads it), never model
input, and follows the rule htmlsift-data's annotator uses to mark boxes, so the two agree.

**Sanitize.** Applied symmetrically to the model input and to label generation, so the
two cannot diverge. Eval references stay verbatim, since they define the score.

**Ceiling.** The oracle (gold labels through the DOM serializer to ROUGE-5) bounds
every model result and is the eval gate, frozen and asserted: test 0.991384, val
0.977170 (`REPRODUCE.md`). Drift in the render config, the `offset_mapping` mean-pool,
the window boundaries, the 0.5 threshold or the serializer trips it.

## WCXB

**Metric.** Word-level F1 against the plain-text `main_content` reference: tokens
`\w+` lowercased, multiset (bag-of-words) overlap, macro-mean over pages. Scored
by their `evaluate.py` verbatim (`vendors/wcxb/upstream/evaluate.py`), never
reimplemented. The reference is plain text, not rendered — unlike WMB's
`convert_main_content`. Because the metric is bag-of-words, block order does not
affect the score; labeling is pure subset selection.

**Split.** WCXB's dev/test split is used verbatim: dev = training pool (1,497),
test = eval board (511), never labeled or trained on. No custom val fold — the
reporting basis is epoch-mean at a fixed 0.5 threshold, which needs no carved val.

**Rendering.** `htmlsift.core.render` (lxml), `render_hidden=True` for WCXB. WCXB's
reference is captured from a hydrated DOM, so content shipped
`display:none`-until-hydration is main content here; WMB keeps the default
`render_hidden=False` because its reference is built by a pruner that also skips
`display:none`. The flag must be identical across blocks, inference and
eval-prediction assembly, or labels do not transfer. `adapt` maps a rendered
markdown block into the `\w+` token space (the only marker `\w+` does not already
wash out is the underscore: emphasis `_..._` dropped, escaped `\_` kept).

**Labeling** (dev only). No DOM annotations, so per-block 0/1 targets are derived:
align reference lines to blocks (length-weighted LCS + order-constrained
containment), recover split paragraphs (revcont), cover `with[]` / drop
`without[]` snippets, then hill-climb the exact word-F1 to a fixpoint. The
per-page fixpoint is the training ceiling. Every page is emitted with its ceiling;
nothing is dropped. The incremental score is cross-checked against the vendored
`word_f1` on every page and raises on drift.

**Leakage.** 139 dev/test stems are byte-identical duplicates (27% of test); the
benchmark is used as-is (upstream issues filed), `track_id` namespaces the split,
and the board number is not de-contaminated. See `LIMITS.md`.

## DAnIEL (appendix, eval-only + transfer probes)

Metric ROUGE-L against the `<p>`-derived gold, per language (el / en / pl / ru / zh),
macro-mean. Eval-only, never trained on except the leave-one-language-out probe (`daniel`,
`holdout`) and the cross-lingual policy-transfer ladder (`daniel-en`: 400 train / 75
domain-disjoint val English pages -> 1,214 `el`/`pl`/`ru`/`zh` test pages; `LIMITS.md`).
Rendering is `htmlsift.core.render` with `render_hidden=False`. Labels are the word-F1-optimal
block selection (align + hill-climb) built on the shared labeling primitives (`vendors/shared/`),
scored to a frozen selection ceiling 0.9870. It carries the Chinese claim WMB cannot support
(`LIMITS.md`).

## Features (`mini` and `0.4.0 base`, board-agnostic)

Structural columns concatenated at the BiGRU head input for the table-embedding arm (`mini`) and
`0.4.0 base` (`311m-10-fABC`). The manifest -- column order and group map -- is `htmlsift.core.features`;
computed post-hoc from `htmlsift.core.render.render_tree`'s `line_src` (the DOM elements behind
each block), so no second parse and no renderer change. Booleans for presence;
the two scalars z-scored on train-fold stats. Gathered on the same render by
`vendors/wmb/adapter/blocks.py --feats <groups>` (e.g. `--feats ABC`) into
`data/feats.jsonl`, parallel to `blocks.jsonl`; the pass runs only when `--feats`
is given, so a run that does not want features pays nothing.

A column earns its place only if it is **absent from the tokenized block text and
not recoverable by the BiGRU**. The block vector is a mean-pool of token
embeddings -- a bag of words -- so it cannot see structure markdown flattened,
links the renderer prints as plain text, or the block's own length.

| group | columns | kind | why it is not in the text |
|---|---|---|---|
| A | `tag_*` x 30 (`main` .. `div`) | boolean | ancestor-or-self tag presence; the structure markdown flattens, and the marker the mean-pool dilutes for tags that keep one |
| B | `depth` | scalar (z-scored) | DOM nesting depth never appears in the rendered text |
| B | `has_link` | boolean | an `<a>` ancestor; the renderer prints `<a>` as bare text, so link-ness is invisible in the output |
| C | `log_chars` | scalar (z-scored) | block length -- destroyed the moment the tokens are mean-pooled |

**Dropped, with reason.** The class/id name heuristics (`cls_negative` /
`cls_positive` / `cls_byline`): the only expensive tier (per-ancestor string scan),
and the head learns boilerplate indirectly from A across pages; the archive
ablation ladder showed it wash-to-negative. The marker flags (`heading_level`,
`is_bullet`, `is_numbered`, `is_blockquote`, `is_table_row`, `is_separator_row`):
redundant with A's tag booleans and already present in the text as markdown
markers. `position`: the BiGRU carries block order.
