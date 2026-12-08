WMB test -- GPU throughput, NVIDIA RTX PRO 4500 Blackwell (htmlsift 0.4.0 `base` bundle @ `954f6d0`).

545 pages, batch<= 64, B*T cap 8192, shipped `base` bundle (`311m-10-fABC`, seed 0), fp32 weights under bf16 autocast, one run. Full pipeline = render+prep+model serial; model only = encoder+pool+head batched; batch-1 latency is model only.

| arm | full pipeline pg/s | model only pg/s | batch-1 p50 ms | batch-1 p90 ms | CPU render ms/pg | regenerate |
|---|---|---|---|---|---|---|
| base +band | 17.8 | 29.8 | 12.5 | 53.0 | 11.7 | `python bench/speed/gpu_throughput.py --bundle base --device cuda --band` |
