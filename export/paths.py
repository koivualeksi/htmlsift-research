"""The mini artifact's file names, in one place: the builder, the bench runtime, and the
publisher all read the names from here, so a rename touches one line. Names must match the
package's _artifacts.py."""
from pathlib import Path

TABLE = "mini-table-int8.onnx"               # table graph of bundles before 0.4.0
TABLE_Q = "mini-table-int8.npy"              # 0.4.0+: int8 rows [V, r], memory-mapped
TABLE_SCALE = "mini-table-scale.npy"         # 0.4.0+: fp32 per-row scale [V, 1]
HEAD = "mini-head-fABC.onnx"                 # single head graph of bundles before 0.4.0
HEAD_FWD = "mini-head-fABC-fwd.onnx"
HEAD_BWD = "mini-head-fABC-bwd.onnx"


def mini_paths(root):
    """(table_path, (table_q_path, table_scale_path), head_path, head_fwd_path,
    head_bwd_path) under a local dir `root` (e.g. data/onnx)."""
    root = Path(root)
    return (root / TABLE, (root / TABLE_Q, root / TABLE_SCALE), root / HEAD,
            root / HEAD_FWD, root / HEAD_BWD)
