WMB test545 -- CPU speed + memory vs third-party extractors (`htmlsift 0.5.0` pure-NumPy `mini` vs `0.4.1` ONNX `mini` and heuristics).

CPU: AMD Ryzen 5 3600 | cgroup 1 vCPU, 2 GiB Docker | `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
Python 3.13. Pins: `htmlsift==0.5.0` (bundle `86db114`, `4.71 MB` download, pure NumPy, no `onnxruntime`), `htmlsift==0.4.1` (bundle `954f6d0`, `42.6 MB` download, ONNX), `trafilatura==2.2.0`, `readability-lxml==0.9`, `resiliparse==1.0.9`.

Speed = extraction only (html2text not timed), WMB `test545`. RSS loaded = resident memory after loading the extractor and running warmup; worst page = largest single-page peak RSS over the fold.

| method | median ms | mean ms | p90 ms | pages/s | RSS loaded MB | worst page MB | download |
|---|---:|---:|---:|---:|---:|---:|---|
| `htmlsift mini` (0.5.0, NumPy) | 23.7 | 51.9 | 78.7 | 42.1 | 80 | 235 | 4.71 MB |
| `htmlsift mini` (0.4.1, ONNX) | 18.9 | 38.6 | 65.4 | 52.8 | 193 | 437 | 42.6 MB |
| `trafilatura` (2.2.0) | 26.0 | 59.5 | 110.2 | 38.4 | 50 | 278 | — |
| `readability` (0.9) | 22.3 | 36.7 | 68.0 | 44.8 | 34 | 134 | — |
| `resiliparse` (1.0.9) | 1.3 | 2.9 | 4.6 | 742.4 | 27 | 88 | — |
