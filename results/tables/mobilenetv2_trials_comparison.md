# MobileNetV2 Learning Rate Trial Comparison

All metrics are measured on the validation split. No test evaluation was performed during this study.

| Trial                       |   Learning Rate |   Best VAL Accuracy (%) |   Best VAL Macro-F1 (%) |   Best Step |   Steps to 90% Best Accuracy |   Training Time (s) |   Parameters |   Peak Memory (MB) |
|:----------------------------|----------------:|------------------------:|------------------------:|------------:|-----------------------------:|--------------------:|-------------:|-------------------:|
| mobilenetv2_member2_trial02 |          0.0001 |                   76.69 |                   76.9  |        5000 |                         2500 |              149.55 |        89546 |             806.74 |
| mobilenetv2_member2_trial03 |          0.0003 |                   83.62 |                   83.59 |        4700 |                         1500 |              149.51 |        89546 |             806.74 |
| mobilenetv2_member2_trial01 |          0.001  |                   86.85 |                   86.87 |        3700 |                         1400 |              140.85 |        89546 |             806.74 |
| mobilenetv2_member2_trial04 |          0.003  |                   87.38 |                   87.47 |        2500 |                         1000 |              104.92 |        89546 |             806.74 |
