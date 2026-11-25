# Project 2 — LightGCN vs Matrix Factorization on Amazon Reviews 2023

This workspace implements the Project 2 setup described in slides 18–23 using
Amazon Reviews 2023 data.

The pipeline compares BPR-MF (matrix factorization) with LightGCN, builds a
user-item graph from ratings >= 4, applies an 80/10/10 random per-user split,
and evaluates full-catalogue Recall@20 and NDCG@20.

## What this project does

- Reads a benchmark CSV from Amazon Reviews 2023 (example: `Toys_and_Games.csv`)
- Builds a user-item graph from positive interactions.
- Trains BPR-MF as the 0-layer baseline.
- Trains LightGCN with 1, 2, 3, and 4 propagation layers.
- Plots test NDCG@20 across depths.
- Compares users with few and many interactions.
- Tracks over-smoothing through mean user-vector similarity.

## Run it

```powershell
python -m pip install -r requirements.txt
python project2_lightgcn.py --data "AmazonReviews2023\benchmark_files\5core\rating_only\Toys_and_Games.csv" --epochs 50 --latent-dim 32 --top-k 20 --seed 42
```

The `AmazonReviews2023` folder contains the processing code, not the benchmark
ratings CSV. Place the 5-core `rating_only` CSV at the path above, or pass its
location with `--data`. The loader accepts the benchmark header
(`user_id,parent_asin,rating,timestamp`) and the headerless format written by
the repository's `kcore_filtering.py`.

## Outputs

- `results_amazon/project2_metrics_amazon.csv`: metrics by layer depth
- `results_amazon/project2_user_groups_amazon.csv`: few/medium/many interaction comparison
- `results_amazon/layers_plot_amazon.png`: ranking quality and embedding similarity by graph depth
- `results_amazon/project2_report_amazon.md`: summary of the experiment and interpretation

This folder keeps only the code needed for the Amazon Reviews 2023 Project 2 version.
