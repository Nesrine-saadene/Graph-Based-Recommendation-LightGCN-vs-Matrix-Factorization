"""Compare RecBole BPR matrix factorization and LightGCN on Amazon ratings."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from IPython.display import display, Markdown
except ImportError:
    display = print
    Markdown = lambda text: text

DATASET_NAME = "amazon_reviews_positive"
USER_FIELD = "user_id"
ITEM_FIELD = "item_id"


def parse_args() -> argparse.Namespace:
    """Read the experiment settings from the command line."""
    data_default = Path(__file__).resolve().parent / "Gift_Cards.csv"
    parser = argparse.ArgumentParser(
        description="Compare RecBole BPR-MF and LightGCN on Amazon Reviews 2023."
    )
    parser.add_argument("--data", type=Path, default=data_default)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--regularization", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_ratings(path: Path) -> tuple[pd.DataFrame, str]:
    """Load ratings, keep positive events, and map raw IDs to integer IDs."""
    if not path.is_file():
        raise FileNotFoundError(f"Rating file not found: {path}")

    # Amazon benchmark files have headers; some repository exports are headerless.
    sample = pd.read_csv(path, nrows=5)
    known_columns = {
        "user_id",
        "user",
        "item_id",
        "item",
        "parent_asin",
        "rating",
    }
    has_header = any(column in sample.columns for column in known_columns)

    if has_header:
        ratings = pd.read_csv(path)
        rename_map = {
            "user": USER_FIELD,
            "user_id": USER_FIELD,
            "item": ITEM_FIELD,
            "item_id": ITEM_FIELD,
            "parent_asin": ITEM_FIELD,
            "asin": ITEM_FIELD,
            "rating": "rating",
            "score": "rating",
            "timestamp": "timestamp",
        }
        ratings = ratings.rename(
            columns={key: value for key, value in rename_map.items() if key in ratings.columns}
        )
        required = [USER_FIELD, ITEM_FIELD, "rating", "timestamp"]
        missing = [column for column in required if column not in ratings.columns]
        if missing:
            raise ValueError(f"Rating file must contain columns {required}; missing: {missing}")
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as file:
            preview = file.read(200)
        separator = "::" if "::" in preview else ","
        ratings = pd.read_csv(
            path,
            sep=separator,
            engine="python",
            header=None,
            names=[USER_FIELD, ITEM_FIELD, "rating", "timestamp"],
        )

    # Treat ratings of 4 or 5 as positive implicit-feedback interactions.
    positives = ratings.loc[ratings["rating"] >= 4, [USER_FIELD, ITEM_FIELD]].copy()
    positives = positives.drop_duplicates([USER_FIELD, ITEM_FIELD])
    if positives.empty:
        raise ValueError("The rating file contains no interactions with ratings >= 4.")

    # Three distinct positives are needed to give each retained user train,
    # validation, and test interactions.
    user_counts = positives.groupby(USER_FIELD)[ITEM_FIELD].nunique()
    positives = positives[positives[USER_FIELD].isin(user_counts[user_counts >= 3].index)]
    if positives.empty:
        raise ValueError("No users have at least three distinct ratings >= 4.")

    # Sorted mappings make the integer IDs stable for a given input file.
    user_ids = sorted(positives[USER_FIELD].unique())
    item_ids = sorted(positives[ITEM_FIELD].unique())
    user_map = {raw_id: index for index, raw_id in enumerate(user_ids)}
    item_map = {raw_id: index for index, raw_id in enumerate(item_ids)}
    positives[USER_FIELD] = positives[USER_FIELD].map(user_map).astype(int)
    positives[ITEM_FIELD] = positives[ITEM_FIELD].map(item_map).astype(int)
    positives = positives.sort_values([USER_FIELD, ITEM_FIELD]).reset_index(drop=True)

    min_positive_count = positives.groupby(USER_FIELD).size().min()
    print(f"Min positive interactions per retained user: {min_positive_count}")
    return positives, path.stem.replace("_", " ")


def split_by_user(
    interactions: pd.DataFrame,
    seed: int,
) -> tuple[dict[int, set[int]], dict[int, set[int]], dict[int, set[int]]]:
    """Randomly split each user's positive items into train, validation, and test."""
    rng = np.random.default_rng(seed)
    train: dict[int, set[int]] = {}
    valid: dict[int, set[int]] = {}
    test: dict[int, set[int]] = {}

    for user_id, group in interactions.groupby(USER_FIELD, sort=True):
        items = group[ITEM_FIELD].to_numpy(dtype=np.int64).copy()
        rng.shuffle(items)
        # Reserve at least one positive for validation and test, while keeping
        # at least one training positive even for users with only 3 items.
        test_count = max(1, int(np.ceil(len(items) * 0.10)))
        valid_count = max(1, int(np.ceil(len(items) * 0.10)))
        while test_count + valid_count >= len(items):
            if test_count > 1:
                test_count -= 1
            else:
                valid_count -= 1

        test_items = items[:test_count]
        valid_items = items[test_count : test_count + valid_count]
        train_items = items[test_count + valid_count :]
        train[int(user_id)] = set(map(int, train_items))
        valid[int(user_id)] = set(map(int, valid_items))
        test[int(user_id)] = set(map(int, test_items))

    return train, valid, test


def write_recbole_dataset(
    dataset_root: Path,
    train: dict[int, set[int]],
    valid: dict[int, set[int]],
    test: dict[int, set[int]],
) -> Path:
    """Write the pre-split positive interactions in RecBole's atomic format."""
    dataset_dir = dataset_root / DATASET_NAME
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # RecBole reads each split from a separate .inter file; the typed header
    # marks both columns as categorical tokens.
    for split_name, split in (("train", train), ("valid", valid), ("test", test)):
        file_path = dataset_dir / f"{DATASET_NAME}.{split_name}.inter"
        with file_path.open("w", encoding="utf-8", newline="\n") as file:
            file.write(f"{USER_FIELD}:token\t{ITEM_FIELD}:token\n")
            for user_id in sorted(split):
                for item_id in sorted(split[user_id]):
                    file.write(f"{user_id}\t{item_id}\n")

    return dataset_dir


def make_user_groups(train: dict[int, set[int]]) -> dict[str, list[int]]:
    """Divide users into thirds by number of training interactions."""
    # Tertiles let us compare ranking quality for users with different history sizes.
    ordered = sorted(train, key=lambda user_id: (len(train[user_id]), user_id))
    thirds = np.array_split(np.asarray(ordered, dtype=np.int64), 3)
    return {
        name: [int(user_id) for user_id in group]
        for name, group in zip(("few", "medium", "many"), thirds)
    }


def mean_user_cosine_similarity(user_embeddings: np.ndarray) -> float:
    """Compute mean pairwise cosine similarity without building an N-by-N matrix."""
    if user_embeddings.shape[0] < 2:
        return 0.0
    # Normalize first, then use the squared sum of vectors to compute all
    # pairwise cosine scores in O(ND) memory/time instead of storing N-by-N.
    norms = np.linalg.norm(user_embeddings, axis=1, keepdims=True)
    normalized = user_embeddings / np.where(norms > 0.0, norms, 1.0)
    squared_sum_norm = float(np.sum(normalized.sum(axis=0) ** 2))
    diagonal_sum = float(np.sum(normalized * normalized))
    pair_count = user_embeddings.shape[0] * (user_embeddings.shape[0] - 1)
    return (squared_sum_norm - diagonal_sum) / pair_count


def ranking_metrics_for_group(
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    user_id_map: dict[int, int],
    item_id_map: dict[int, int],
    users: list[int],
    heldout: dict[int, set[int]],
    train: dict[int, set[int]],
    top_k: int,
) -> tuple[float, float]:
    """Calculate full-catalogue Recall@K and NDCG@K for selected users."""
    per_user: list[tuple[float, float]] = []
    item_ids = np.arange(item_embeddings.shape[0])

    for raw_user_id in users:
        user_index = user_id_map[raw_user_id]
        relevant = {
            item_id_map[item_id]
            for item_id in heldout.get(raw_user_id, set())
            if item_id in item_id_map
        }
        if not relevant:
            continue

        # Dot products are the model's recommendation scores. RecBole reserves
        # item 0 for padding, and training positives are excluded from ranking.
        scores = user_embeddings[user_index] @ item_embeddings.T
        scores = np.asarray(scores, dtype=np.float64).copy()
        scores[0] = -np.inf
        seen_items = [
            item_id_map[item_id]
            for item_id in train.get(raw_user_id, set())
            if item_id in item_id_map
        ]
        if seen_items:
            scores[seen_items] = -np.inf

        candidate_count = len(scores) - len(set(seen_items)) - 1
        k = min(top_k, candidate_count)
        if k <= 0:
            continue
        candidates = np.argpartition(scores, -k)[-k:]
        # Sort only the top-k candidates; item ID breaks score ties consistently.
        ranked = candidates[np.lexsort((item_ids[candidates], -scores[candidates]))]
        hits = np.fromiter((int(item in relevant) for item in ranked), dtype=np.float64)
        recall = float(hits.sum() / len(relevant))
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = float(np.sum(hits * discounts))
        ideal_hits = min(len(relevant), k)
        idcg = float(np.sum(discounts[:ideal_hits]))
        per_user.append((recall, dcg / idcg if idcg else 0.0))

    if not per_user:
        return 0.0, 0.0
    # Macro-average user scores so each user contributes equally.
    values = np.asarray(per_user, dtype=np.float64)
    return float(values[:, 0].mean()), float(values[:, 1].mean())


def recbole_id_map(
    token_map: dict[str, int],
    field: str,
    raw_ids: set[int],
) -> dict[int, int]:
    """Translate the input's integer IDs to RecBole's remapped token IDs."""
    # RecBole builds its own token vocabulary, so custom group metrics must use
    # the model's embedding indices rather than the input file's integer IDs.
    missing = [raw_id for raw_id in raw_ids if str(raw_id) not in token_map]
    if missing:
        raise ValueError(f"RecBole did not retain {len(missing)} {field} IDs.")
    return {raw_id: int(token_map[str(raw_id)]) for raw_id in raw_ids}


def extract_embeddings(model: Any, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the trained model's user and item vectors for similarity and group metrics."""
    model.eval()
    import torch

    with torch.no_grad():
        if model_name == "LightGCN":
            # LightGCN.forward() returns embeddings after graph propagation.
            user_embeddings, item_embeddings = model.forward()
        else:
            # BPR-MF directly learns one embedding per user and item.
            user_embeddings = model.user_embedding.weight
            item_embeddings = model.item_embedding.weight
    return user_embeddings.detach().cpu().numpy(), item_embeddings.detach().cpu().numpy()


def run_recbole_model(
    model_name: str,
    layers: int,
    args: argparse.Namespace,
    dataset_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Train one RecBole model and evaluate its best validation checkpoint."""
    try:
        from recbole.config import Config
        from recbole.data import data_preparation
        from recbole.data.utils import create_dataset
        from recbole.utils import get_model, get_trainer, init_logger, init_seed
    except ImportError as error:
        raise RuntimeError(
            "RecBole and PyTorch are required. Install the project requirements "
            "in a supported Python environment before running this experiment."
        ) from error

    model_class = get_model(model_name)
    run_name = "bpr_mf" if model_name == "BPR" else f"lightgcn_{layers}"
    checkpoint_dir = output_dir / "checkpoints" / run_name
    # benchmark_filename tells RecBole to use our fixed user-wise splits rather
    # than randomly splitting the data again. Evaluation ranks over all items.
    config_dict: dict[str, Any] = {
        "data_path": str(dataset_dir.parent),
        "benchmark_filename": ["train", "valid", "test"],
        "USER_ID_FIELD": USER_FIELD,
        "ITEM_ID_FIELD": ITEM_FIELD,
        "field_separator": "\t",
        "load_col": {"inter": [USER_FIELD, ITEM_FIELD]},
        "eval_args": {
            "group_by": "user",
            "order": "RO",
            "split": {"RS": [0.8, 0.1, 0.1]},
            "mode": "full",
        },
        "train_neg_sample_args": {
            "distribution": "uniform",
            "sample_num": 1,
        },
        "metrics": ["Recall", "NDCG"],
        "topk": [args.top_k],
        "valid_metric": f"NDCG@{args.top_k}",
        "epochs": args.epochs,
        "eval_step": 1,
        "stopping_step": args.patience,
        "embedding_size": args.latent_dim,
        "learning_rate": args.learning_rate,
        "learner": "adam",
        # RecBole exposes regularization through different settings per model.
        "weight_decay": args.regularization if model_name == "BPR" else 0.0,
        "reg_weight": args.regularization if model_name == "LightGCN" else 0.0,
        "seed": args.seed,
        "reproducibility": True,
        "train_batch_size": 2048,
        "eval_batch_size": 128,
        "show_progress": False,
        "checkpoint_dir": str(checkpoint_dir),
        "log_dir": str(output_dir / "logs"),
        "save_dataset": False,
        "save_dataloaders": False,
    }
    if model_name == "LightGCN":
        config_dict["n_layers"] = layers

    config = Config(model=model_class, dataset=DATASET_NAME, config_dict=config_dict)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = model_class(config, train_data.dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    started = time.perf_counter()
    # Validation chooses the best checkpoint; test data is evaluated only after
    # training, so its scores do not affect early stopping or model selection.
    _, valid_result = trainer.fit(
        train_data,
        valid_data,
        saved=True,
        show_progress=False,
    )
    training_seconds = time.perf_counter() - started
    test_result = trainer.evaluate(
        test_data,
        load_best_model=True,
        show_progress=False,
    )

    user_embeddings, item_embeddings = extract_embeddings(trainer.model, model_name)
    return {
        "valid_result": valid_result,
        "test_result": test_result,
        "training_seconds": training_seconds,
        "user_embeddings": user_embeddings,
        "item_embeddings": item_embeddings,
        "user_token_map": dataset.field2token_id[USER_FIELD],
        "item_token_map": dataset.field2token_id[ITEM_FIELD],
    }


def metric_value(metrics: dict[str, Any], metric_name: str, top_k: int) -> float:
    """Find a metric in RecBole's result dictionary, ignoring key capitalization."""
    expected = f"{metric_name.lower()}@{top_k}"
    for name, value in metrics.items():
        if name.lower() == expected:
            return float(value)
    raise KeyError(f"RecBole result did not contain {expected}: {sorted(metrics)}")


def plot_results(results: pd.DataFrame, output_path: Path, top_k: int) -> None:
    """Plot test ranking quality and mean user similarity by LightGCN depth."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # Depth 0 is the BPR-MF baseline; depths 1-4 are LightGCN variants.
    ax1.plot(results["layers"], results["test_ndcg"], marker="o", linewidth=2.5)
    ax1.set_xticks(results["layers"])
    ax1.set_xlabel("Propagation layers (0 = BPR-MF)")
    ax1.set_ylabel(f"Test NDCG@{top_k}")
    ax1.grid(alpha=0.25)

    ax2.plot(results["layers"], results["user_similarity"], marker="s", linewidth=2.5)
    ax2.set_xticks(results["layers"])
    ax2.set_xlabel("Propagation layers (0 = BPR-MF)")
    ax2.set_ylabel("Mean user cosine similarity")
    ax2.grid(alpha=0.25)
    fig.suptitle("RecBole BPR-MF and LightGCN on Amazon")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.show()
    plt.close(fig)

#extension : t-SNE of item vectors for 0 and 3 layers.

def plot_tsne_items(item_emb_0: np.ndarray, item_emb_3: np.ndarray, output_path: Path) -> None:
    """Plot 2D t-SNE of item embeddings at 0 layers (BPR-MF) vs 3 layers (LightGCN-3)."""
    from sklearn.manifold import TSNE

    # Skip index 0 (RecBole padding token)
    emb0 = item_emb_0[1:]
    emb3 = item_emb_3[1:]
    perplexity = min(30, max(5, emb0.shape[0] - 1))

    proj0 = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(emb0)
    proj3 = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(emb3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    ax1.scatter(proj0[:, 0], proj0[:, 1], s=18, alpha=0.75, color="#126782")
    ax1.set_title("Items t-SNE — 0 Layers (BPR-MF)")
    ax1.grid(alpha=0.25)

    ax2.scatter(proj3[:, 0], proj3[:, 1], s=18, alpha=0.75, color="#2a9d8f")
    ax2.set_title("Items t-SNE — 3 Layers (LightGCN-3)")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.show()
    plt.close(fig)

def plot_bipartite_subgraph(
    train: dict[int, set[int]],
    output_path: Path,
    max_users: int = 10,
) -> None:
    """Draw a clean bipartite subgraph of real users and items from the training set."""
    import networkx as nx

    # Pick users with 2 to 5 interactions that share items so collaborative paths are visible
    candidate_users = [u for u, items in train.items() if 2 <= len(items) <= 5][:max_users]
    if not candidate_users:
        candidate_users = list(train.keys())[:max_users]

    G = nx.Graph()
    user_nodes = []
    item_nodes = set()

    for u in candidate_users:
        u_label = f"U{u}"
        user_nodes.append(u_label)
        G.add_node(u_label, bipartite=0)
        for item in sorted(train[u]):
            i_label = f"I{item}"
            item_nodes.add(i_label)
            G.add_node(i_label, bipartite=1)
            G.add_edge(u_label, i_label)

    item_nodes = sorted(item_nodes)
    pos = {}
    for idx, u_label in enumerate(user_nodes):
        pos[u_label] = (0.0, -idx * (max(len(item_nodes), len(user_nodes)) / max(1, len(user_nodes))))
    for idx, i_label in enumerate(item_nodes):
        pos[i_label] = (1.0, -idx * (max(len(item_nodes), len(user_nodes)) / max(1, len(item_nodes))))

    fig, ax = plt.subplots(figsize=(9, 6))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#94a3b8", width=1.4, alpha=0.8)
    nx.draw_networkx_nodes(G, pos, nodelist=user_nodes, node_color="#1d4ed8", node_size=450, label="Users", ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=item_nodes, node_color="#15803d", node_size=400, node_shape="s", label="Gift Cards (Items)", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, font_color="white", font_weight="bold", ax=ax)

    ax.set_title("User–Item Bipartite Graph Sample (Gift Cards, rating >= 4)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.latent_dim < 1 or args.top_k < 1 or args.patience < 1:
        raise ValueError("--epochs, --latent-dim, --top-k, and --patience must be positive.")
    if args.learning_rate <= 0 or args.regularization < 0:
        raise ValueError("--learning-rate must be positive and --regularization non-negative.")

    interactions, dataset_name = load_ratings(args.data)
    train, valid, test = split_by_user(interactions, args.seed)
    output_dir = Path(__file__).resolve().parent / "results_amazon"
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = write_recbole_dataset(output_dir / "recbole_data", train, valid, test)

    # Keep one shared split so every model is compared on identical examples.
    print(f"\nDataset: {dataset_name} | Users: {interactions[USER_FIELD].nunique():,} | Items: {interactions[ITEM_FIELD].nunique():,} | Interactions: {len(interactions):,}")
    print("Training models...\n")

    trained: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    # Compare pairwise matrix factorization with LightGCN at four graph depths.
    model_specs = [("BPR", 0)] + [("LightGCN", layers) for layers in range(1, 5)]

    for model_name, layers in model_specs:
        result = run_recbole_model(model_name, layers, args, dataset_dir, output_dir)
        trained[layers] = result
        label = "BPR-MF" if layers == 0 else f"LightGCN-{layers}"
        rows.append(
            {
                "Model": label,
                "Layers": layers,
                f"Recall@{args.top_k}": metric_value(result["test_result"], "recall", args.top_k),
                f"NDCG@{args.top_k}": metric_value(result["test_result"], "ndcg", args.top_k),
                "Cosine_Sim": mean_user_cosine_similarity(result["user_embeddings"][1:]),
                "Time(s)": result["training_seconds"],
                "valid_ndcg": metric_value(result["valid_result"], "ndcg", args.top_k),
            }
        )
        print(f"Done: {label:<10} -> NDCG@{args.top_k}: {rows[-1][f'NDCG@{args.top_k}']:.4f}")

    results = pd.DataFrame(rows)
    # Choose the winning depth using validation NDCG, not test performance.
    selected_layers = int(results.loc[results["valid_ndcg"].idxmax(), "Layers"])
    groups = make_user_groups(train)

    # Detailed group metrics compare the baseline against the validation winner.
    user_ids = set(train)
    item_ids = set().union(*train.values(), *valid.values(), *test.values())
    for l_idx in (0, selected_layers):
        trained[l_idx]["user_id_map"] = recbole_id_map(trained[l_idx]["user_token_map"], USER_FIELD, user_ids)
        trained[l_idx]["item_id_map"] = recbole_id_map(trained[l_idx]["item_token_map"], ITEM_FIELD, item_ids)

    group_rows: list[dict[str, Any]] = []
    for layers in sorted({0, selected_layers}):
        result = trained[layers]
        model_label = "BPR-MF" if layers == 0 else f"LightGCN-{layers}"
        for group_name, group_users in groups.items():
            recall, ndcg = ranking_metrics_for_group(
                result["user_embeddings"],
                result["item_embeddings"],
                result["user_id_map"],
                result["item_id_map"],
                group_users,
                test,
                train,
                args.top_k,
            )
            group_rows.append(
                {
                    "Model": model_label,
                    "Group": group_name.capitalize(),
                    "Users": len(group_users),
                    "Avg_Train": float(np.mean([len(train[u]) for u in group_users])) if group_users else 0.0,
                    f"Recall@{args.top_k}": recall,
                    f"NDCG@{args.top_k}": ndcg,
                }
            )
    group_results = pd.DataFrame(group_rows)

    # Save the headline metrics, user-group breakdown, and comparison figure.
    display_results = results.drop(columns=["valid_ndcg"])
    display_results.to_csv(output_dir / "project2_metrics_amazon.csv", index=False)
    group_results.to_csv(output_dir / "project2_user_groups_amazon.csv", index=False)
    plot_results(
        results.rename(columns={"Layers": "layers", f"NDCG@{args.top_k}": "test_ndcg", "Cosine_Sim": "user_similarity"}),
        output_dir / "layers_plot_amazon.png",
        args.top_k,
    )

    plot_tsne_items(trained[0]["item_embeddings"], trained[3]["item_embeddings"], output_dir / "tsne_items_0_vs_3.png")
    plot_bipartite_subgraph(train, output_dir / "user_item_graph_sample.png")
    
    # Summarize the validation-selected model and embedding similarity trend.
    best = results.loc[results["Layers"] == selected_layers].iloc[0]
    base = results.loc[results["Layers"] == 0].iloc[0]
    diff = float(best[f"NDCG@{args.top_k}"] - base[f"NDCG@{args.top_k}"])
    best_name = "BPR-MF" if selected_layers == 0 else f"LightGCN-{selected_layers}"

    s1 = f"- Best model: {best_name} (NDCG@{args.top_k} = {best[f'NDCG@{args.top_k}']:.4f})."
    s2 = f"- Gain over BPR-MF: {diff:+.4f} in NDCG@{args.top_k}."
    s3 = f"- Over-smoothing: User similarity rose from {base['Cosine_Sim']:.4f} (0 layers) to {results.iloc[-1]['Cosine_Sim']:.4f} (4 layers)."

    # Clean terminal output
    print("\n" + "=" * 65)
    print(f"1. MODEL COMPARISON ({dataset_name.upper()})")
    print("=" * 65)

    # 1. عرض جدول المقارنة
    display(Markdown(f"### 1. Model Comparison ({dataset_name})"))
    display(display_results.style.format({
        f"Recall@{args.top_k}": "{:.4f}",
        f"NDCG@{args.top_k}": "{:.4f}",
        "Cosine_Sim": "{:.4f}",
        "Time(s)": "{:.2f}"
    }))

    # 2. عرض جدول مجموعات المستخدمين
    display(Markdown("### 2. User Interaction Groups (Few vs Many)"))
    display(group_results.style.format({
        "Avg_Train": "{:.2f}",
        f"Recall@{args.top_k}": "{:.4f}",
        f"NDCG@{args.top_k}": "{:.4f}"
    }))

    # 3. عرض الخلاصة
    display(Markdown(f"### 3. Key Takeaways\n{s1}\n{s2}\n{s3}"))
    # Write a portable report alongside the CSVs and plot.
    report = "\n".join([
        f"# Project 2 Results — {dataset_name}",
        "",
        "## 1. Model Comparison",
        display_results.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 2. User Groups (Few vs Many Interactions)",
        group_results.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 3. Summary",
        s1,
        s2,
        s3,
        "",
    ])
    (output_dir / "project2_report_amazon.md").write_text(report, encoding="utf-8")

if __name__ == "__main__":
    main()
