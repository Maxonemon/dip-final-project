| Method | Precision | Recall | F1 | mAP@0.5 | Count error | Seconds/image (CPU) |
|---|---|---|---|---|---|---|
| A tuned, 1024 px (round 2) | 0.17 | 0.13 | 0.15 | 0.08 | 1.25 | 0.23 |
| A tuned, 1536 px (round 3) | 0.22 | 0.11 | 0.15 | 0.08 | 1.34 | 0.73 |
| B edges + vote + prior | 0.24 | 0.35 | 0.29 | 0.18 | 1.77 | 0.18 |
| C1 B + scorer | 0.46 | 0.33 | 0.39 | 0.22 | 1.00 | 0.18 |
| **C2 final classical, 1024 px** | 0.46 | 0.34 | 0.39 | 0.22 | 0.97 | 1.18 |
| C2 without size prior | 0.43 | 0.34 | 0.38 | 0.22 | 1.02 | 2.34 |
| YOLOv8n 30 ep CPU, 640 px (round 2) | 0.88 | 0.77 | 0.82 | 0.87 | 0.51 | 0.47 |
| YOLOv8n 150 ep GPU, 640 px | 0.81 | 0.89 | 0.85 | 0.88 | 0.40 | — |
| **YOLOv8n 150 ep GPU, 1024 px (chosen on val)** | 0.86 | 0.74 | 0.80 | 0.85 | 0.55 | — |
| Fusion: YOLO 1024 + C2 (chosen on val) | 0.75 | 0.74 | 0.75 | 0.59 | 0.63 | — |

Test set: 65 images, 105 eggs. IoU >= 0.5. Every threshold and choice made on validation. GPU-trained YOLO detections saved on Colab at conf >= 0.05 (CPU time not measured).
