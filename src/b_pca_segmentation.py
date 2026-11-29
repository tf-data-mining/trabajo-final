from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
K_VALUES = [3, 4, 5]
SEEDS = [42, 2025, 73]
DBSCAN_CONFIGS = [
    {"eps": 0.50, "min_samples": 5},
    {"eps": 0.75, "min_samples": 5},
    {"eps": 1.00, "min_samples": 10},
    {"eps": 1.50, "min_samples": 10},
]

FEATURE_COLUMNS = [
    "antiguedad_meses",
    "compras_mes_2025",
    "ticket_medio_2025_pen",
    "gasto_mes_2025_pen",
    "recencia_dias_2025",
    "proporcion_descuento_2025",
    "proporcion_online_2025",
    "unidades_mes_2025",
]


def load_mining_profile(base_dir: Path) -> pd.DataFrame:
    processed_dir = base_dir / "data" / "processed"
    clients = pd.read_csv(processed_dir / "clientes_limpio.csv")
    mining_tickets_path = processed_dir / "tickets_mineria_80.csv"

    if not mining_tickets_path.exists():
        raise RuntimeError("tickets_mineria_80.csv does not exist")

    mining_ids = set(pd.read_csv(mining_tickets_path)["cliente_id"])
    return clients[clients["cliente_id"].isin(mining_ids)].copy()


def valid_silhouette(values: np.ndarray, labels: np.ndarray) -> tuple[float | None, str]:
    if -1 in labels:
        mask_no_noise = labels != -1
        subset_values = values[mask_no_noise]
        subset_labels = labels[mask_no_noise]
    else:
        subset_values = values
        subset_labels = labels

    unique_labels = set(subset_labels.tolist())
    cluster_count = len(unique_labels)
    if cluster_count < 2 or cluster_count >= len(subset_labels):
        return None, "No válida: se requieren al menos dos clústeres y menos clústeres que puntos"

    try:
        return float(silhouette_score(subset_values, subset_labels)), "Sí"
    except ValueError as error:
        return None, f"No válida: {error}"


def cluster_profile(
    original: pd.DataFrame,
    feature_columns: list[str],
    labels: np.ndarray,
) -> pd.DataFrame:
    profiled = original.assign(cluster=labels)
    summary = profiled.groupby("cluster")[feature_columns].mean().round(3)
    counts = profiled.groupby("cluster").size()
    summary.insert(0, "tamano", counts)
    summary.insert(1, "proporcion", (counts / len(profiled)).round(4))
    return summary.reset_index()


def compute_pca_analysis(
    df: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    variance_threshold: float = 0.90,
    random_state: int = SEED,
) -> dict[str, Any]:
    x = df[feature_columns].copy()
    correlations = x.corr(method="pearson")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    pca_full = PCA(random_state=random_state)
    pca_full.fit(x_scaled)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
    components_count = int(np.searchsorted(cumulative_variance, variance_threshold) + 1)
    components_count = min(components_count, len(feature_columns))

    pca = PCA(n_components=components_count, random_state=random_state)
    x_pca = pca.fit_transform(x_scaled)

    pca_2d = PCA(n_components=2, random_state=random_state).fit_transform(x_scaled)

    variance_table = pd.DataFrame(
        {
            "componente": [f"PC{i}" for i in range(1, len(pca_full.components_) + 1)],
            "varianza_explicada": pca_full.explained_variance_ratio_,
            "varianza_acumulada": cumulative_variance,
        }
    )
    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_columns,
        columns=[f"PC{i}" for i in range(1, components_count + 1)],
    ).round(4)

    return {
        "x_scaled": x_scaled,
        "x_pca": x_pca,
        "pca_2d": pca_2d,
        "correlations": correlations,
        "variance_table": variance_table,
        "loadings": loadings,
        "components_count": components_count,
        "retained_variance": float(cumulative_variance[components_count - 1]),
    }


def run_kmeans_experiments(
    mining: pd.DataFrame,
    feature_columns: list[str],
    values: np.ndarray,
    representation_name: str,
    k_values: list[int] = K_VALUES,
    seeds: list[int] = SEEDS,
    n_init: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    profiles: list[pd.DataFrame] = []
    base_labels_by_k: dict[int, np.ndarray] = {}

    for k in k_values:
        seed_rows: list[dict[str, Any]] = []
        for seed in seeds:
            started = perf_counter()
            model = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
            labels = model.fit_predict(values)
            elapsed = perf_counter() - started

            silhouette, silhouette_status = valid_silhouette(values, labels)
            counts = pd.Series(labels).value_counts().sort_index()
            row = {
                "representacion": representation_name,
                "algoritmo": "K-Means",
                "k": k,
                "semilla": seed,
                "eps": None,
                "min_samples": None,
                "tiempo_segundos": round(elapsed, 6),
                "silhouette": silhouette,
                "silhouette_estado": silhouette_status,
                "n_clusters": len(counts),
                "tamano_ruido": 0,
                "proporcion_ruido": 0.0,
                "tamano_cluster_min": int(counts.min()),
                "tamano_cluster_max": int(counts.max()),
            }
            seed_rows.append(row)
            rows.append(row)

            if seed == seeds[0]:
                base_labels_by_k[k] = labels
                profiles.append(cluster_profile(mining, feature_columns, labels).assign(k=k))

        silhouette_values = [r["silhouette"] for r in seed_rows if r["silhouette"] is not None]
        avg_sil = round(float(np.mean(silhouette_values)), 6) if silhouette_values else None
        for r in seed_rows:
            r["silhouette_promedio_k"] = avg_sil

    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True), base_labels_by_k


def run_dbscan_experiments(
    mining: pd.DataFrame,
    feature_columns: list[str],
    x_scaled: np.ndarray,
    configs: list[dict[str, Any]] = DBSCAN_CONFIGS,
) -> tuple[pd.DataFrame, pd.DataFrame, list[np.ndarray]]:
    rows: list[dict[str, Any]] = []
    profiles: list[pd.DataFrame] = []
    labels_list: list[np.ndarray] = []

    for config in configs:
        eps = config["eps"]
        min_samples = config["min_samples"]

        started = perf_counter()
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x_scaled)
        elapsed = perf_counter() - started

        unique = set(labels.tolist())
        cluster_count = len(unique - {-1})
        noise_count = int((labels == -1).sum())
        silhouette, silhouette_status = valid_silhouette(x_scaled, labels)
        counts = pd.Series(labels).value_counts().sort_index()

        if cluster_count > 0:
            cluster_sizes = counts[counts.index != -1]
            size_min = int(cluster_sizes.min())
            size_max = int(cluster_sizes.max())
        else:
            size_min = 0
            size_max = 0

        rows.append(
            {
                "representacion": "escalado",
                "algoritmo": "DBSCAN",
                "k": None,
                "semilla": None,
                "eps": eps,
                "min_samples": min_samples,
                "tiempo_segundos": round(elapsed, 6),
                "silhouette": silhouette,
                "silhouette_estado": silhouette_status,
                "n_clusters": cluster_count,
                "tamano_ruido": noise_count,
                "proporcion_ruido": round(noise_count / len(labels), 4),
                "tamano_cluster_min": size_min,
                "tamano_cluster_max": size_max,
                "silhouette_promedio_k": None,
            }
        )
        profiles.append(
            cluster_profile(mining, feature_columns, labels).assign(
                eps=eps, min_samples=min_samples
            )
        )
        labels_list.append(labels)

    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True), labels_list