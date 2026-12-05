"""The mini artifact's graph filenames, in one place: the builder, the bench runtime, and
the publisher all read the names from here, so a rename touches one line."""
from pathlib import Path

TABLE = "mini-table-int8.onnx"
HEAD = "mini-head-fABC.onnx"
HEAD_FWD = "mini-head-fABC-fwd.onnx"         # names must match the package's _artifacts.py
HEAD_BWD = "mini-head-fABC-bwd.onnx"


def mini_paths(root):
    """(table_path, head_path, head_fwd_path, head_bwd_path) under a local dir `root`
    (e.g. data/onnx). head_path is the single-graph head of bundles before the split."""
    root = Path(root)
    return root / TABLE, root / HEAD, root / HEAD_FWD, root / HEAD_BWD
