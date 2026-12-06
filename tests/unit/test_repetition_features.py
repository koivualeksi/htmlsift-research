"""Unit: group F (repetition counts), the research screen WMB's blocks.py appends after E.
Values hand-checked on a small page, and adding F must leave every column an ABC or ABCDE
run reads, and its z-score, unchanged."""
import math

import numpy as np

from core.training import feature_dim, group_columns, zscore_stats
from vendors.wmb.adapter import blocks as wmb_blocks

# Rows: "# Title"; three <li class="item-N"> (digits dropped: one signature, one run of 3);
# "Share" twice in differently classed <p>s (same text, different signatures).
PAGE = ('<html><body><h1>Title</h1><ul>'
        '<li class="item-1">One</li><li class="item-2">Two</li><li class="item-3">Three</li>'
        '</ul><p class="a">Share</p><p class="b">Share</p></body></html>')
L2, L1 = math.log1p(2), math.log1p(1)
WANT = [[0, 0, 0, 0],
        [L2, 2 / 5, L2, 0], [L2, 2 / 5, L2, 0], [L2, 2 / 5, L2, 0],
        [0, 0, 0, L1], [0, 0, 0, L1]]


def test_values():
    blocks, *_, fa = wmb_blocks.label_page(PAGE, "ABCDEF")
    assert len(blocks) == 6, blocks
    assert fa.shape[1] == feature_dim("ABCDEF") == feature_dim("ABCDE") + 4
    np.testing.assert_allclose(fa[:, -4:], WANT, atol=1e-6)


def test_single_row_page():
    *_, fa = wmb_blocks.label_page("<p>Only.</p>", "F")
    np.testing.assert_allclose(fa, [[0, 0, 0, 0]], atol=1e-6)


def test_earlier_groups_unchanged_by_f():
    *_, full = wmb_blocks.label_page(PAGE, "ABCDEF")
    for g in ("ABC", "ABCDE"):
        *_, sub = wmb_blocks.label_page(PAGE, g)
        assert np.array_equal(full[:, group_columns(g)], sub)
        for got, want in zip(zscore_stats([full[:, group_columns(g)]], g), zscore_stats([sub], g)):
            assert np.array_equal(got, want)


def test_f_zscore_columns():
    """rep_sig_log, rep_run_log and rep_text_log are z-scored; rep_sig_frac is bounded."""
    *_, full = wmb_blocks.label_page(PAGE, "ABCDEF")
    assert zscore_stats([full[:, group_columns("ABCF")]], "ABCF")[0] == [30, 32, 33, 35, 36]
    assert zscore_stats([full], "ABCF", full=True)[0] == [30, 32, 40, 42, 43]
