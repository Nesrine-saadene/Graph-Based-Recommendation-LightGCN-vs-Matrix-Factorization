"""Train and compare BPR-MF with LightGCN on Amazon Reviews 2023 data."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, diags


def parse_args() -> argparse.Namespace:
    """Read the common experiment settings from the command line."""
    data_default = (
        Path(__file__).resolve().parent
        / "AmazonReviews2023"
        / "benchmark_files"
        / "5core"
        / "rating_only"
        / "Toys_and_Games.csv"
    )
    parser = argparse.ArgumentParser(
        description="Compare BPR-MF and LightGCN on Amazon Reviews 2023."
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


def load_ratings(path: Path) -> tuple[pd.DataFrame, int, int, str]:
    """Load a rating CSV and turn ratings >= 4 into positive user-item events."""
    if not path.is_file():
        raise FileNotFoundError(f"Rating file not found: {path}")

    # Robust header detection: if the first row contains any strings that match our expected names
    sample = pd.read_csv(path, nrows=5)
    has_header = any(
        col in sample.columns for col in ["user_id", "user", "item_id", "item", "parent_asin", "rating"]
    )

    if has_header:
        ratings = pd.read_csv(path)
        rename_map = {
            "user": "user_id",
            "user_id": "user_id",
            "item": "item_id",
            "item_id": "item_id",
            "parent_asin": "item_id",
            "asin": "item_id",
            "rating": "rating",
            "score": "rating",
            "timestamp": "timestamp",
        }
        ratings = ratings.rename(
            columns={k: v for k, v in rename_map.items() if k in ratings.columns}
        )
        required = ["user_id", "item_id", "rating", "timestamp"]
        missing = [col for col in required if col not in ratings.columns]
        if missing:
            raise ValueError(f"Rating file must contain columns {required}; missing: {missing}")
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as file:
            preview = file.read(200)
        sep = "::" if "::" in preview else ","
        ratings = pd.read_csv(
            path,
            sep=sep,
            engine="python",
            header=None,
            names=["user_id", "item_id", "rating", "timestamp"],
        )

    positives = ratings.loc[ratings["rating"] >= 4].copy()
    positives = positives.drop_duplicates(["user_id", "item_id"])
    if positives.empty:
        raise ValueError("The rating file contains no interactions with ratings >= 4.")

    # Three interactions allow every retained user to have train, validation,
    # and test data, while keeping the split independent of event chronology.
    user_counts = positives.groupby("user_id")["item_id"].nunique()
    positives = positives[positives["user_id"].isin(user_counts[user_counts >= 3].index)]
    positives = positives.sort_values(["user_id", "item_id"]).reset_index(drop=True)

    # 5-core filtering applies before the positive-rating filter, so positive
    # interactions do not need to remain 5-core at the item level.
    if positives.empty:
        raise ValueError("No users have at least three distinct ratings >= 4.")
    min_user = positives.groupby("user_id").size().min()
    print(f"Min positive interactions per retained user: {min_user}")
    if min_user < 3:
        raise ValueError(
            "Every retained user must have at least three distinct ratings >= 4 "
            "to support train/validation/test splitting."
        )

    user_ids = sorted(positives["user_id"].unique())
    item_ids = sorted(positives["item_id"].unique())
    user_map = {raw_id: index for index, raw_id in enumerate(user_ids)}
    item_map = {raw_id: index for index, raw_id in enumerate(item_ids)}
    positives["user_id"] = positives["user_id"].map(user_map).astype(int)
    positives["item_id"] = positives["item_id"].map(item_map).astype(int)

    dataset_name = path.stem.replace("_", " ")
    return positives, len(user_map), len(item_map), dataset_name


def split_by_user(
    interactions: pd.DataFrame,
    seed: int,
) -> tuple[dict[int, set[int]], dict[int, set[int]], dict[int, set[int]]]:
    """Randomly split each user's events, approximately 80/10/10 for long histories."""
    rng = np.random.default_rng(seed)
    train: dict[int, set[int]] = {}
    valid: dict[int, set[int]] = {}
    test: dict[int, set[int]] = {}

    for user_id, group in interactions.groupby("user_id", sort=True):
        items = group["item_id"].to_numpy(dtype=np.int64).copy()
        rng.shuffle(items)
        test_count = max(1, int(np.ceil(len(items) * 0.10)))
        valid_count = max(1, int(np.ceil(len(items) * 0.10)))
        # At three events, reserve one event for each split.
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


def build_normalized_adjacency(
    train: dict[int, set[int]],
    n_users: int,
    n_items: int,
) -> csr_matrix:
    """Build D^-1/2 A D^-1/2 for the undirected user-item training graph."""
    edge_users: list[int] = []
    edge_items: list[int] = []
    for user_id, items in train.items():
        for item_id in items:
            edge_users.append(user_id)
            edge_items.append(n_users + item_id)

    node_count = n_users + n_items
    rows = np.asarray(edge_users + edge_items, dtype=np.int64)
    cols = np.asarray(edge_items + edge_users, dtype=np.int64)
    adjacency = coo_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(node_count, node_count),
    ).tocsr()
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse_sqrt = np.zeros_like(degrees)
    nonzero = degrees > 0
    inverse_sqrt[nonzero] = np.power(degrees[nonzero], -0.5)
    normalized = diags(inverse_sqrt) @ adjacency @ diags(inverse_sqrt)
    return normalized.tocsr()


def mean_user_cosine_similarity(user_embeddings: np.ndarray) -> float:
    """Measure average pairwise cosine similarity among user embeddings."""
    if user_embeddings.shape[0] < 2:
        return 0.0
    norms = np.linalg.norm(user_embeddings, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normalized = user_embeddings / safe_norms
    similarities = normalized @ normalized.T
    mask = ~np.eye(similarities.shape[0], dtype=bool)
    return float(similarities[mask].mean())


def training_triplets(
    train: dict[int, set[int]],
    n_items: int,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Prepare positive pairs and each user's valid negative-item pool."""
    users: list[int] = []
    positives: list[int] = []
    negative_pools: dict[int, np.ndarray] = {}
    catalogue = np.arange(n_items, dtype=np.int64)

    for user_id, items in train.items():
        if not items:
            continue
        users.extend([user_id] * len(items))
        positives.extend(sorted(items))
        negative_pools[user_id] = np.setdiff1d(
            catalogue,
            np.fromiter(items, dtype=np.int64),
            assume_unique=False,
        )
        if negative_pools[user_id].size == 0:
            raise ValueError(f"User {user_id} has no items available for negative sampling.")
    return (
        np.asarray(users, dtype=np.int64),
        np.asarray(positives, dtype=np.int64),
        negative_pools,
    )


def propagate_embeddings(
    ego_embeddings: np.ndarray,
    adjacency: csr_matrix,
    layers: int,
) -> np.ndarray:
    """Average layer-0 and neighborhood-propagated embeddings."""
    layer_sum = ego_embeddings.copy()
    current = ego_embeddings
    for _ in range(layers):
        current = adjacency @ current
        layer_sum += current
    return layer_sum / (layers + 1)


def ranking_metrics(
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    heldout: dict[int, set[int]],
    train: dict[int, set[int]],
    users: list[int] | None,
    top_k: int,
) -> tuple[float, float, dict[int, tuple[float, float]]]:
    """Compute full-catalogue Recall@K and NDCG@K, hiding training items."""
    selected_users = list(heldout) if users is None else users
    per_user: dict[int, tuple[float, float]] = {}
    item_ids = np.arange(item_embeddings.shape[0])

    for user_id in selected_users:
        relevant = heldout.get(user_id, set())
        if not relevant:
            continue
        scores = user_embeddings[user_id] @ item_embeddings.T
        seen_items = train.get(user_id, set())
        if seen_items:
            scores[np.fromiter(seen_items, dtype=np.int64)] = -np.inf

        k = min(top_k, len(scores) - len(seen_items))
        if k <= 0:
            continue
        candidates = np.argpartition(scores, -k)[-k:]
        ranked = candidates[np.lexsort((item_ids[candidates], -scores[candidates]))]
        hits = np.fromiter((int(item in relevant) for item in ranked), dtype=np.float64)
        recall = float(hits.sum() / len(relevant))
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = float(np.sum(hits * discounts))
        ideal_hits = min(len(relevant), k)
        idcg = float(np.sum(discounts[:ideal_hits]))
        per_user[user_id] = (recall, dcg / idcg if idcg else 0.0)

    if not per_user:
        return 0.0, 0.0, per_user
    values = np.asarray(list(per_user.values()), dtype=np.float64)
    return float(values[:, 0].mean()), float(values[:, 1].mean()), per_user


def train_model(
    train: dict[int, set[int]],
    valid: dict[int, set[int]],
    adjacency: csr_matrix,
    n_users: int,
    n_items: int,
    layers: int,
    epochs: int,
    latent_dim: int,
    learning_rate: float,
    regularization: float,
    patience: int,
    top_k: int,
    seed: int,
) -> dict[str, object]:
    """Train BPR-MF (0 layers) or LightGCN end-to-end with BPR loss."""
    rng = np.random.default_rng(seed)
    node_count = n_users + n_items
    embeddings = rng.normal(0.0, 0.1, size=(node_count, latent_dim))
    first_moment = np.zeros_like(embeddings)
    second_moment = np.zeros_like(embeddings)
    pair_users, pair_positive, negative_pools = training_triplets(train, n_items)
    if not len(pair_users):
        raise ValueError("The training split contains no positive interactions.")

    best_valid_ndcg = -1.0
    best_valid_recall = 0.0
    best_embeddings = embeddings.copy()
    best_epoch = 0
    stale_epochs = 0
    best_similarity = 0.0
    last_loss = 0.0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        permutation = rng.permutation(len(pair_users))
        users = pair_users[permutation]
        positives = pair_positive[permutation]
        negatives = np.fromiter(
            (rng.choice(negative_pools[int(user)]) for user in users),
            dtype=np.int64,
            count=len(users),
        )

        final_embeddings = propagate_embeddings(embeddings, adjacency, layers)
        positive_nodes = n_users + positives
        negative_nodes = n_users + negatives
        user_vectors = final_embeddings[users]
        positive_vectors = final_embeddings[positive_nodes]
        negative_vectors = final_embeddings[negative_nodes]
        differences = np.sum(user_vectors * (positive_vectors - negative_vectors), axis=1)
        coefficients = -np.exp(-np.logaddexp(0.0, differences))
        last_loss = float(np.mean(np.logaddexp(0.0, -differences)))

        final_gradient = np.zeros_like(embeddings)
        np.add.at(final_gradient, users, coefficients[:, None] * (positive_vectors - negative_vectors))
        np.add.at(final_gradient, positive_nodes, coefficients[:, None] * user_vectors)
        np.add.at(final_gradient, negative_nodes, -coefficients[:, None] * user_vectors)
        final_gradient /= len(users)

        base_gradient = final_gradient.copy()
        propagated_gradient = final_gradient
        for _ in range(layers):
            propagated_gradient = adjacency @ propagated_gradient
            base_gradient += propagated_gradient
        base_gradient /= layers + 1

        scale = regularization / len(users)
        np.add.at(base_gradient, users, scale * embeddings[users])
        np.add.at(base_gradient, positive_nodes, scale * embeddings[positive_nodes])
        np.add.at(base_gradient, negative_nodes, scale * embeddings[negative_nodes])

        first_moment *= 0.9
        first_moment += 0.1 * base_gradient
        second_moment *= 0.999
        second_moment += 0.001 * np.square(base_gradient)
        first_corrected = first_moment / (1.0 - 0.9**epoch)
        second_corrected = second_moment / (1.0 - 0.999**epoch)
        embeddings -= learning_rate * first_corrected / (np.sqrt(second_corrected) + 1e-8)

        current_embeddings = propagate_embeddings(embeddings, adjacency, layers)
        valid_recall, valid_ndcg, _ = ranking_metrics(
            current_embeddings[:n_users],
            current_embeddings[n_users:],
            valid,
            train,
            None,
            top_k,
        )
        if valid_ndcg > best_valid_ndcg + 1e-12:
            best_valid_ndcg = valid_ndcg
            best_valid_recall = valid_recall
            best_embeddings = embeddings.copy()
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0:
            label = "BPR-MF" if layers == 0 else f"LightGCN-{layers}"
            print(f"[{label}] epoch {epoch}/{epochs} loss={last_loss:.4f} valid NDCG@{top_k}={valid_ndcg:.4f}")
        if stale_epochs >= patience:
            break

    elapsed = time.perf_counter() - started
    best_final = propagate_embeddings(best_embeddings, adjacency, layers)
    best_similarity = mean_user_cosine_similarity(best_final[:n_users])
    return {
        "layers": layers,
        "best_epoch": best_epoch,
        "valid_recall": best_valid_recall,
        "valid_ndcg": best_valid_ndcg,
        "training_seconds": elapsed,
        "user_similarity": best_similarity,
        "user_embeddings": best_final[:n_users],
        "item_embeddings": best_final[n_users:],
    }


def make_user_groups(train: dict[int, set[int]]) -> dict[str, list[int]]:
    """Partition users into thirds ordered by number of training interactions."""
    ordered = sorted(train, key=lambda user_id: (len(train[user_id]), user_id))
    thirds = np.array_split(np.asarray(ordered, dtype=np.int64), 3)
    return {name: [int(user) for user in group] for name, group in zip(("few", "medium", "many"), thirds)}


def plot_layer_results(results: pd.DataFrame, output_path: Path, top_k: int) -> None:
    """Plot test NDCG and user similarity for BPR-MF and LightGCN depths 1-4."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(results["layers"], results["test_ndcg"], marker="o", linewidth=2.5, color="#126782")
    ax1.set_xticks(results["layers"])
    ax1.set_xlabel("Propagation layers (0 = BPR-MF)")
    ax1.set_ylabel(f"Test NDCG@{top_k}")
    ax1.grid(alpha=0.25)

    ax2.plot(results["layers"], results["user_similarity"], marker="s", linewidth=2.5, color="#c1121f")
    ax2.set_xticks(results["layers"])
    ax2.set_xlabel("Propagation layers (0 = BPR-MF)")
    ax2.set_ylabel("Mean user cosine similarity")
    ax2.grid(alpha=0.25)

    fig.suptitle("BPR-MF and LightGCN on Amazon: ranking quality and embedding collapse by depth")
    fig.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_report(
    results: pd.DataFrame,
    group_results: pd.DataFrame,
    selected_layers: int,
    n_users: int,
    n_items: int,
    n_interactions: int,
    dataset_name: str,
    top_k: int,
    epochs: int,
    latent_dim: int,
    learning_rate: float,
    regularization: float,
    patience: int,
    seed: int,
    output_path: Path,
) -> None:
    """Write a human-readable report with measured results and interpretation."""
    best = results.loc[results["layers"] == selected_layers].iloc[0]
    baseline = results.loc[results["layers"] == 0].iloc[0]
    delta_ndcg = float(best["test_ndcg"] - baseline["test_ndcg"])
    relative_change = (100.0 * delta_ndcg / float(baseline["test_ndcg"])) if baseline["test_ndcg"] > 0 else 0.0

    if delta_ndcg > 0:
        comparison = (
            f"The validation-selected LightGCN ({selected_layers} layers) improved "
            f"test NDCG@{top_k} by {delta_ndcg:.4f} ({relative_change:+.1f}%) over BPR-MF."
        )
    elif delta_ndcg < 0:
        comparison = (
            f"The validation-selected LightGCN ({selected_layers} layers) reduced "
            f"test NDCG@{top_k} by {abs(delta_ndcg):.4f} ({relative_change:+.1f}%) versus BPR-MF."
        )
    else:
        comparison = f"The validation-selected LightGCN ({selected_layers} layers) tied BPR-MF on test NDCG@{top_k}."

    layer_word = "layer" if selected_layers == 1 else "layers"

    # Over-smoothing logic
    similarity_by_depth = results.set_index("layers")["user_similarity"].to_dict()
    max_layer = int(max(similarity_by_depth))
    peak_layer = int(results.loc[results["test_ndcg"].idxmax(), "layers"])
    s0 = similarity_by_depth[0]
    smax = similarity_by_depth[max_layer]

    if peak_layer < max_layer:
        smooth = "consistent with over-smoothing"
    else:
        smooth = "not yet showing over-smoothing at this depth"

    similarity_note = (
        f"Mean user cosine similarity grows from {s0:.4f} at 0 layers to {smax:.4f} at "
        f"{max_layer} layers; the best test NDCG occurs at {peak_layer} layer(s), which is {smooth}."
    )

    # Dynamic pattern logic for user groups
    selected_model = f"LightGCN-{selected_layers}" if selected_layers > 0 else "BPR-MF"
    deltas = {}
    group_findings = []
    if selected_layers > 0:
        for group_name in ("few", "medium", "many"):
            bpr_group = group_results.loc[(group_results["model"] == "BPR-MF") & (group_results["user_group"] == group_name)]
            graph_group = group_results.loc[(group_results["model"] == selected_model) & (group_results["user_group"] == group_name)]
            if not bpr_group.empty and not graph_group.empty:
                recall_delta = float(graph_group.iloc[0]["test_recall"]) - float(bpr_group.iloc[0]["test_recall"])
                ndcg_delta = float(graph_group.iloc[0]["test_ndcg"]) - float(bpr_group.iloc[0]["test_ndcg"])
                deltas[group_name] = ndcg_delta
                group_findings.append(
                    f"For users with {group_name} training interactions, "
                    f"LightGCN changed Recall@{top_k} by {recall_delta:+.4f} "
                    f"and NDCG@{top_k} by {ndcg_delta:+.4f} versus BPR-MF."
                )

    if deltas:
        if all(v > 0 for v in deltas.values()):
            if deltas["few"] > deltas["many"]:
                pattern = ("graph propagation helps every user group, and the gain is largest "
                           "for users with sparse histories")
            else:
                pattern = ("graph propagation helps every user group, and the gain is largest "
                           "for users with dense histories")
        elif all(v <= 0 for v in deltas.values()):
            pattern = "graph propagation does not help on this configuration"
        else:
            pattern = ("graph propagation helps some user groups and hurts others; the "
                       "effect is not uniform across interaction counts")
    else:
        pattern = "the baseline was selected, so no group comparison is available."

    group_interpretation = " ".join(group_findings)
    if not group_interpretation:
        group_interpretation = "The validation-selected model was the zero-layer BPR-MF baseline."

    lines = [
        "# Project 2 — BPR-MF vs LightGCN (Amazon Variant)",
        "",
        "## Experiment setup",
        "",
        f"- Dataset: Amazon Reviews 2023, category `{dataset_name}` (5-core); {n_users:,} users, {n_items:,} items, "
        f"and {n_interactions:,} distinct positive interactions.",
        "- Positive feedback: ratings >= 4; each user's positives are randomly "
        "split into train/validation/test at approximately 80/10/10 for long histories. "
        "At least one validation and one test event are held out; all remaining events "
        "are used for training.",
        "- The split is random, not chronological, and the graph is built from "
        "training interactions only.",
        f"- Evaluation: full-catalogue Recall@{top_k} and NDCG@{top_k}; training "
        "items are excluded from recommendation rankings.",
        f"- Settings: seed={seed}, max epochs={epochs}, embedding dimension="
        f"{latent_dim}, learning rate={learning_rate:g}, regularization="
        f"{regularization:g}, early-stopping patience={patience}.",
        "- Negative samples exclude every known training-positive item for that user; "
        "held-out validation and test positives are treated as unknown during training.",
        "- BPR-MF is LightGCN with zero propagation layers. Each depth is trained "
        "from its own embeddings with the same BPR objective; graph propagation "
        "is included in the forward pass and its gradients are back-propagated "
        "to the trainable embeddings.",
        f"- Mean user cosine similarity is tracked by depth: {similarity_note}",
        "- Reported fit time is wall-clock training time, including validation "
        "runs used for early stopping. For each depth, the checkpoint with the "
        "highest validation NDCG is tested. The LightGCN depth for the "
        "user-group comparison is chosen by validation NDCG, not by test results.",
        "",
        "## Results by graph depth",
        "",
        f"| Model | Layers | Best epoch | Validation NDCG@{top_k} | "
        f"Test Recall@{top_k} | Test NDCG@{top_k} | Mean user cosine sim | Training seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results.itertuples(index=False):
        model_name = "BPR-MF" if row.layers == 0 else "LightGCN"
        lines.append(
            f"| {model_name} | {row.layers} | {row.best_epoch} | "
            f"{row.valid_ndcg:.4f} | {row.test_recall:.4f} | "
            f"{row.test_ndcg:.4f} | {row.user_similarity:.4f} | {row.training_seconds:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Users with few versus many training interactions",
            "",
            f"The model shown below uses the validation-selected depth "
            f"({selected_layers} {layer_word}). Groups are thirds of users "
            "sorted by training-interaction count.",
            "",
            f"| Model | User group | Users | Mean train interactions | "
            f"Recall@{top_k} | NDCG@{top_k} |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in group_results.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.user_group} | {row.users} | "
            f"{row.mean_train_interactions:.2f} | {row.test_recall:.4f} | "
            f"{row.test_ndcg:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            comparison,
            "",
            f"The best validation NDCG was achieved at {selected_layers} "
            f"propagation {layer_word} "
            f"({'BPR-MF / no graph propagation' if selected_layers == 0 else 'LightGCN'}). "
            f"{similarity_note} The core pattern is that {pattern}. {group_interpretation}",
            "",
            "These conclusions apply to this random split and configuration. "
            "For a robust research claim, repeat with multiple seeds and report "
            "the mean and variation.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.latent_dim < 1 or args.top_k < 1 or args.patience < 1:
        raise ValueError("--epochs, --latent-dim, --top-k, and --patience must be positive.")
    if args.learning_rate <= 0 or args.regularization < 0:
        raise ValueError("--learning-rate must be positive and --regularization non-negative.")

    interactions, n_users, n_items, dataset_name = load_ratings(args.data)
    train, valid, test = split_by_user(interactions, args.seed)
    adjacency = build_normalized_adjacency(train, n_users, n_items)
    print(
        f"Data: {n_users} users, {n_items} items, {len(interactions)} positive "
        f"interactions; random per-user train/validation/test split."
    )

    trained: dict[int, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    for layers in range(5):
        result = train_model(
            train=train,
            valid=valid,
            adjacency=adjacency,
            n_users=n_users,
            n_items=n_items,
            layers=layers,
            epochs=args.epochs,
            latent_dim=args.latent_dim,
            learning_rate=args.learning_rate,
            regularization=args.regularization,
            patience=args.patience,
            top_k=args.top_k,
            seed=args.seed,
        )
        test_recall, test_ndcg, _ = ranking_metrics(
            result["user_embeddings"], result["item_embeddings"], test, train, None, args.top_k
        )
        result["test_recall"] = test_recall
        result["test_ndcg"] = test_ndcg
        trained[layers] = result
        rows.append(
            {
                "model": "BPR-MF" if layers == 0 else "LightGCN",
                "layers": layers,
                "best_epoch": int(result["best_epoch"]),
                "valid_recall": float(result["valid_recall"]),
                "valid_ndcg": float(result["valid_ndcg"]),
                "test_recall": test_recall,
                "test_ndcg": test_ndcg,
                "training_seconds": float(result["training_seconds"]),
                "user_similarity": float(result["user_similarity"]),
            }
        )

    results = pd.DataFrame(rows)
    selected_layers = int(results.loc[results["valid_ndcg"].idxmax(), "layers"])
    groups = make_user_groups(train)
    group_rows: list[dict[str, object]] = []
    for layers in sorted({0, selected_layers}):
        model_name = "BPR-MF" if layers == 0 else f"LightGCN-{layers}"
        result = trained[layers]
        for group_name, group_users in groups.items():
            recall, ndcg, _ = ranking_metrics(
                result["user_embeddings"],
                result["item_embeddings"],
                test,
                train,
                group_users,
                args.top_k,
            )
            group_rows.append(
                {
                    "model": model_name,
                    "user_group": group_name,
                    "users": len(group_users),
                    "mean_train_interactions": float(
                        np.mean([len(train[user]) for user in group_users])
                    ),
                    "test_recall": recall,
                    "test_ndcg": ndcg,
                }
            )
    group_results = pd.DataFrame(group_rows)

    output_dir = Path(__file__).resolve().parent / "results_amazon"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "project2_metrics_amazon.csv"
    group_path = output_dir / "project2_user_groups_amazon.csv"
    results.to_csv(metrics_path, index=False)
    group_results.to_csv(group_path, index=False)
    plot_layer_results(results, output_dir / "layers_plot_amazon.png", args.top_k)
    report_path = output_dir / "project2_report_amazon.md"
    write_report(
        results,
        group_results,
        selected_layers,
        n_users,
        n_items,
        len(interactions),
        dataset_name,
        args.top_k,
        args.epochs,
        args.latent_dim,
        args.learning_rate,
        args.regularization,
        args.patience,
        args.seed,
        report_path,
    )

    print("\n=== Project 2 Amazon results (full-catalogue test metrics) ===")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nValidation-selected LightGCN depth: {selected_layers}")
    print("\n=== Test metrics by user interaction group ===")
    print(group_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved user-group comparison: {group_path}")
    print(f"Saved layer plot: {output_dir / 'layers_plot_amazon.png'}")
    print(f"Saved explanation: {report_path}")


if __name__ == "__main__":
    main()