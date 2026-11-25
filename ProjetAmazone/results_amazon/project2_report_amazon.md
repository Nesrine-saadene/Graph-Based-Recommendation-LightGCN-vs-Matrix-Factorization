# Project 2 Results — Gift Cards

## 1. Model Comparison
| Model      |   Layers |   Recall@20 |   NDCG@20 |   Cosine_Sim |   Time(s) |
|:-----------|---------:|------------:|----------:|-------------:|----------:|
| BPR-MF     |        0 |      0.4711 |    0.2265 |       0.0859 |   43.5140 |
| LightGCN-1 |        1 |      0.5667 |    0.2790 |       0.0914 |   39.0528 |
| LightGCN-2 |        2 |      0.5720 |    0.2973 |       0.1945 |   23.5414 |
| LightGCN-3 |        3 |      0.5947 |    0.3034 |       0.2501 |   18.5136 |
| LightGCN-4 |        4 |      0.6000 |    0.3071 |       0.4478 |   23.6842 |

## 2. User Groups (Few vs Many Interactions)
| Model      | Group   |   Users |   Avg_Train |   Recall@20 |   NDCG@20 |
|:-----------|:--------|--------:|------------:|------------:|----------:|
| BPR-MF     | Few     |     125 |      2.8640 |      0.5040 |    0.2522 |
| BPR-MF     | Medium  |     125 |      3.5440 |      0.4240 |    0.1913 |
| BPR-MF     | Many    |     125 |      6.2960 |      0.4493 |    0.2055 |
| LightGCN-4 | Few     |     125 |      2.8640 |      0.6400 |    0.3374 |
| LightGCN-4 | Medium  |     125 |      3.5440 |      0.5040 |    0.2437 |
| LightGCN-4 | Many    |     125 |      6.2960 |      0.6480 |    0.3070 |

## 3. Summary
- Best model: LightGCN-4 (NDCG@20 = 0.3071).
- Gain over BPR-MF: +0.0806 in NDCG@20.
- Over-smoothing: User similarity rose from 0.0859 (0 layers) to 0.4478 (4 layers).
