# Project 2 — BPR-MF vs LightGCN on Amazon Gift Cards

This project compares RecBole's BPR matrix-factorization baseline with
LightGCN on Amazon Gift Cards ratings. By default, it loads `Gift_Cards.csv`
from the project directory. Another Amazon Reviews 2023 ratings CSV can be
provided with `--data`.

The pipeline keeps ratings of 4 or higher, requires at least three distinct
positive items per user, and creates a random per-user train/validation/test
split (approximately 80/10/10, with at least one item in each split). It
evaluates full-catalogue Recall@20 and NDCG@20.

## What this project does

- Reads `Gift_Cards.csv` by default, or a supplied Amazon Reviews 2023 benchmark CSV
- Writes the interactions in RecBole's pre-split `.inter` format.
- Trains RecBole BPR as the matrix-factorization baseline.
- Trains RecBole LightGCN with 1, 2, 3, and 4 propagation layers.
- Plots ranking quality and embedding similarity across layer depths.
- Compares users with few and many interactions.
- Tracks over-smoothing through mean user-vector similarity.

## Setup

Use Python 3.11 to create the environment and install dependencies:

```powershell
py -3.11 -m venv .venv-recbole
.\.venv-recbole\Scripts\python.exe -m pip install -r requirements.txt
```

RecBole 1.2.1 depends on Ray 2.6.3, which is not supported by the workspace's
Python 3.15 environment.

## Run it

Run the bundled Gift Cards experiment (default: 50 epochs, 32 dimensions,
Recall/NDCG at 20, seed 42):

```powershell
.\.venv-recbole\Scripts\python.exe project2_lightgcn.py
```

To use another ratings file, pass its path:

```powershell
.\.venv-recbole\Scripts\python.exe project2_lightgcn.py --data "AmazonReviews2023\benchmark_files\5core\rating_only\Toys_and_Games.csv"
```

The benchmark ratings CSV is not included in `AmazonReviews2023`; provide your
own 5-core `rating_only` CSV. The loader accepts the header
`user_id,parent_asin,rating,timestamp` and the headerless format written by
`kcore_filtering.py`. Training options such as `--epochs`, `--latent-dim`,
`--top-k`, and `--seed` can also be passed on the command line.

## Current Gift Cards results

The included 50-epoch run produced:

| Model | Recall@20 | NDCG@20 |
|---|---:|---:|
| BPR-MF | 0.4711 | 0.2265 |
| LightGCN-4 | 0.6000 | 0.3071 |

## Outputs

- `results_amazon/project2_metrics_amazon.csv`: metrics by layer depth
- `results_amazon/project2_user_groups_amazon.csv`: few/medium/many interaction comparison
- `results_amazon/layers_plot_amazon.png`: ranking quality and embedding similarity by graph depth
- `results_amazon/tsne_items_0_vs_3.png`: item embedding visualization
- `results_amazon/user_item_graph_sample.png`: sample of the user-item graph
- `results_amazon/project2_report_amazon.md`: summary of the experiment and interpretation
- `results_amazon/recbole_data/`: the generated train/validation/test files RecBole reads
- `results_amazon/checkpoints/`: model checkpoints

The test and validation ranking metrics are calculated by RecBole. The user
group breakdown uses the trained RecBole embeddings and excludes each user's
training positives when ranking items.
