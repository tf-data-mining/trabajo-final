from pathlib import Path
import pandas as pd


def test_block_b_outputs_exist():
    results_dir = Path(__file__).resolve().parents[1] / "results" / "b_pca_segmentation" / "data"
    required = [
        "bitacora_experimental.csv",
        "correlaciones_pearson.csv",
        "pca_varianza.csv",
        "pca_cargas.csv",
        "perfiles_kmeans_escalado.csv",
        "perfiles_kmeans_pca.csv",
        "perfiles_dbscan.csv",
        "resumen.md",
    ]
    for name in required:
        assert (results_dir / name).is_file(), name


def test_experimental_configurations():
    results_dir = Path(__file__).resolve().parents[1] / "results" / "b_pca_segmentation" / "data"
    results = pd.read_csv(results_dir / "bitacora_experimental.csv")

    kmeans = results[results["algoritmo"] == "K-Means"]
    assert set(kmeans["k"]) == {3.0, 4.0, 5.0}
    assert set(kmeans["semilla"]) == {42.0, 73.0, 2025.0}
    assert set(kmeans["representacion"]) == {"escalado", "PCA"}

    dbscan = results[results["algoritmo"] == "DBSCAN"]
    assert len(dbscan) == 4
    assert set(dbscan["eps"]) == {0.5, 0.75, 1.0, 1.5}