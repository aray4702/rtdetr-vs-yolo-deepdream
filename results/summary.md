# Benchmark summary

COCO val2017 random subset: 500 images, 3824 boxes. imgsz 640, batch 1.

| model     |   params_M |   GFLOPs |   forward_ms |   end2end_ms |   AP |   AP50 |   AP75 |   AP_small |   AP_medium |   AP_large |   AR100 |
|:----------|-----------:|---------:|-------------:|-------------:|-----:|-------:|-------:|-----------:|------------:|-----------:|--------:|
| YOLO26-N  |        2.6 |      6.2 |         10.5 |         14.5 | 40.9 |   57.9 |   43.9 |       18.8 |        47.7 |       60.7 |    54.5 |
| YOLO26-L  |       26.3 |     94.2 |         55.6 |         49.2 | 53.9 |   72.4 |   57.4 |       37.1 |        61.9 |       69.9 |    66.1 |
| YOLO11-L  |       25.4 |     87.9 |         56.3 |         50   | 53.2 |   70.8 |   56.6 |       36   |        61.7 |       70.9 |    64.5 |
| RT-DETR-L |       33   |    110.2 |         68.2 |         72.3 | 53.9 |   72.4 |   57.1 |       36.4 |        59.7 |       75.3 |    71.4 |

![AP vs latency](figures/ap_vs_latency.png)

![AP by size](figures/ap_by_size.png)

![Per-class delta](figures/per_class_delta.png)
