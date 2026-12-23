"""The mini artifact's file names, in one place: the builder, the bench runtime, and the
publisher all read the names from here, so a rename touches one line. Names must match the
package's _artifacts.py."""
from pathlib import Path

TABLE = "mini-table-int8.onnx"               # table graph of bundles before 0.4.0
TABLE_Q = "mini-table-int8.npy"              # 0.4.0+: int8 rows [V, r], memory-mapped
TABLE_Q4 = "mini-table-q4.npy"               # 0.5.0+: packed uint8 int4-asym [V, r/2], memory-mapped
TABLE_SCALE = "mini-table-scale.npy"         # 0.4.0+: fp32 (int8) or fp16 (int4) scale [V, 1]
TABLE_MIN = "mini-table-min.npy"             # 0.5.0+: fp16 per-row min [V, 1]
HEAD = "mini-head-fABC.onnx"                 # single head graph of bundles before 0.4.0
HEAD_FWD = "mini-head-fABC-fwd.onnx"
HEAD_BWD = "mini-head-fABC-bwd.onnx"
STRUCT_ONNX = "mini-struct.onnx"             # 0.5.0 ONNX StructNet (legacy)
HEAD_NPZ = "mini-head-fp16.npz"              # 0.5.0+: pure-NumPy fp16 StructNet + BiGRU head


def mini_paths(root):
    """(table_path, (table_q_path, table_scale_path), head_path, head_fwd_path,
    head_bwd_path) under a local dir `root` (e.g. data/onnx)."""
    root = Path(root)
    return (root / TABLE, (root / TABLE_Q, root / TABLE_SCALE), root / HEAD,
            root / HEAD_FWD, root / HEAD_BWD)


def struct_paths(root):
    """((table_q4, table_scale, table_min), struct_onnx, (head_fwd, head_bwd))
    under a local dir `root`."""
    root = Path(root)
    return ((root / TABLE_Q4, root / TABLE_SCALE, root / TABLE_MIN),
            root / STRUCT_ONNX, (root / HEAD_FWD, root / HEAD_BWD))


def struct_numpy_paths(root):
    """((table_q4, table_scale, table_min), head_npz) under a local dir `root`."""
    root = Path(root)
    return ((root / TABLE_Q4, root / TABLE_SCALE, root / TABLE_MIN), root / HEAD_NPZ)
