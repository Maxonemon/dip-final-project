| Method | Precision | Recall | F1 | mAP@0.5 | Count error (eggs/image) | Seconds/image |
|---|---|---|---|---|---|---|
| A: threshold + watershed | 0.01 | 0.21 | 0.02 | 0.04 | 33.71 | 0.54 |
| B: edge ellipses + vote + size prior | 0.24 | 0.35 | 0.29 | 0.18 | 1.77 | 0.38 |
| C: B + descriptors + scorer | 0.46 | 0.33 | 0.39 | 0.22 | 1.00 | 0.34 |
| C without size prior | 0.43 | 0.33 | 0.37 | 0.22 | 1.03 | 4.43 |
| YOLOv8n (deep) | 0.88 | 0.77 | 0.82 | 0.87 | 0.51 | 0.11 |

Test set: 65 images, 105 eggs. A detection counts if IoU >= 0.5.
