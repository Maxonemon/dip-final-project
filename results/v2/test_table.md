| Method | Precision | Recall | F1 | mAP@0.5 | Count error (eggs/image) | Seconds/image |
|---|---|---|---|---|---|---|
| A: threshold + watershed (tuned) | 0.17 | 0.13 | 0.15 | 0.08 | 1.25 | 0.23 |
| B: edge ellipses + vote + size prior | 0.24 | 0.35 | 0.29 | 0.18 | 1.77 | 0.18 |
| C1: B + descriptors + scorer | 0.46 | 0.33 | 0.39 | 0.22 | 1.00 | 0.18 |
| C2 (final): C1 + adaptive edges + watershed regions | 0.46 | 0.34 | 0.39 | 0.22 | 0.97 | 1.18 |
| C2 without size prior | 0.43 | 0.34 | 0.38 | 0.22 | 1.02 | 2.34 |
| YOLOv8n (deep) | 0.88 | 0.77 | 0.82 | 0.87 | 0.51 | 0.47 |

Test set: 65 images, 105 eggs. A detection counts if IoU >= 0.5.
