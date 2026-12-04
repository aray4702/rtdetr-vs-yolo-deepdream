# Phase 1 component benchmark

arm64 · 27.0.1 · torch 2.15.0 · device `mps` · 4 views at 1920×1080 · 60 crops · median of 15 runs, pre- and post-processing included

Gate: **PASS**: 9 of 28 detector + embedder pairs meet the 1000 ms end-to-end target at p95 with 60 crops (worst-case basket). Fastest: rfdetr-n + dinov2-s:coreml at 770 ms.

End to end = 300 ms stability hold + detection p95 + embedding p95 + 20 ms fusion (barcode decoding overlaps on the CPU).

| detector     | embedder        |   end_to_end_p95_ms | within_1s   |
|:-------------|:----------------|--------------------:|:------------|
| rfdetr-n     | dinov2-s:coreml |                 770 | True        |
| dfine-n      | dinov2-s:coreml |                 805 | True        |
| dfine-s      | dinov2-s:coreml |                 832 | True        |
| rfdetr-s     | dinov2-s:coreml |                 835 | True        |
| rtdetrv2-r18 | dinov2-s:coreml |                 882 | True        |
| rfdetr-seg-s | dinov2-s:coreml |                 896 | True        |
| dfine-m      | dinov2-s:coreml |                 957 | True        |
| rfdetr-n     | dinov2-s:torch  |                 963 | True        |
| dfine-n      | dinov2-s:torch  |                 998 | True        |
| dfine-s      | dinov2-s:torch  |                1025 | False       |
| rfdetr-s     | dinov2-s:torch  |                1028 | False       |
| rtdetrv2-r18 | dinov2-s:torch  |                1076 | False       |

## All components

| stage    | model                 |   batch |   p50_ms |   p95_ms |   params_M |   dim |
|:---------|:----------------------|--------:|---------:|---------:|-----------:|------:|
| detect@1 | rfdetr-n              |       1 |     51.2 |     71.9 |       30.5 |   nan |
| detect   | rfdetr-n              |       4 |    127.7 |    133   |       30.5 |   nan |
| detect@1 | rfdetr-s              |       1 |     53.2 |     58.7 |       32.1 |   nan |
| detect   | rfdetr-s              |       4 |    191.4 |    198.5 |       32.1 |   nan |
| detect@1 | rfdetr-seg-s          |       1 |     63   |     66.6 |       33.7 |   nan |
| detect   | rfdetr-seg-s          |       4 |    225.3 |    258.8 |       33.7 |   nan |
| detect@1 | dfine-n               |       1 |     39.6 |     42.1 |        3.8 |   nan |
| detect   | dfine-n               |       4 |    129   |    168   |        3.8 |   nan |
| detect@1 | dfine-s               |       1 |     50.3 |     53.4 |       10.3 |   nan |
| detect   | dfine-s               |       4 |    178.8 |    194.8 |       10.3 |   nan |
| detect@1 | dfine-m               |       1 |     78.4 |     81.3 |       19.6 |   nan |
| detect   | dfine-m               |       4 |    307.2 |    320.2 |       19.6 |   nan |
| detect@1 | rtdetrv2-r18          |       1 |     59.3 |     66.2 |       20.2 |   nan |
| detect   | rtdetrv2-r18          |       4 |    232.1 |    245.7 |       20.2 |   nan |
| embed    | dinov2-s:torch        |      60 |    484.4 |    509.8 |       22.1 |   384 |
| embed    | dinov2-s:coreml       |      60 |    301.9 |    316.8 |       22.1 |   384 |
| embed    | dinov2-b:coreml       |      60 |    668.8 |    743.9 |       86.6 |   768 |
| embed    | siglip2-b:torch       |      60 |   1189.7 |   1256.3 |       92.9 |   768 |
| barcode  | zxing-cpp 1080p frame |       1 |     15.1 |    nan   |      nan   |   nan |
| barcode  | zxing-cpp 60 crops    |      60 |    101   |    nan   |      nan   |   nan |

![components](components.png)
