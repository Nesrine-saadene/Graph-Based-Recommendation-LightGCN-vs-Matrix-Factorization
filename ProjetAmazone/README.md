# Project 2 — RecBole LightGCN vs Matrix Factorization on Amazon Reviews 2023

This workspace implements the Project 2 setup described in slides 18–23 using
Amazon Reviews 2023 data.

The pipeline uses RecBole's BPR matrix-factorization model and LightGCN. It
keeps ratings >= 4, makes a random per-user 80/10/10 split, and evaluates
full-catalogue Recall@20 and NDCG@20.

## What this project does

- Reads a benchmark CSV from Amazon Reviews 2023 (example: `Toys_and_Games.csv`)
- Writes the interactions in RecBole's pre-split `.inter` format.
- Trains RecBole BPR as the matrix-factorization baseline.
- Trains RecBole LightGCN with 1, 2, 3, and 4 propagation layers.
- Plots test NDCG@20 across depths.
- Compares users with few and many interactions.
- Tracks over-smoothing through mean user-vector similarity.

## Run it

To run the bundled Gift Cards experiment (the default dataset):

```powershell
.\.venv-recbole\Scripts\python.exe project2_lightgcn.py
```

To run a different Amazon Reviews 2023 benchmark CSV, pass its path:

```powershell
py -3.11 -m venv .venv-recbole
.\.venv-recbole\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-recbole\Scripts\python.exe project2_lightgcn.py --data "AmazonReviews2023\benchmark_files\5core\rating_only\Toys_and_Games.csv" --epochs 50 --latent-dim 32 --top-k 20 --seed 42
```

Use Python 3.11 for this environment: RecBole 1.2.1 depends on Ray 2.6.3,
which does not currently resolve in the workspace's Python 3.15 environment.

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
- `results_amazon/recbole_data/`: the generated train/validation/test files RecBole reads
- `results_amazon/checkpoints/` and `results_amazon/logs/`: RecBole training artifacts

The test and validation ranking metrics are calculated by RecBole. The user
group breakdown uses the trained RecBole embeddings and excludes each user's
training positives when ranking items.
