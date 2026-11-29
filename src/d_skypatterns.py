import numpy as np
import pandas as pd

COLUMNAS_SKY = [
    "itemset",
    "n_items",
    "soporte",
    "tamano",
    "margen_ref",
    "es_dominado",
    "es_skypattern",
    "dominado_por",
]


def calcular_skypatterns_2_3(
    df_itemsets: pd.DataFrame,
    productos_df: pd.DataFrame,
    col_itemset: str = "itemsets",
    col_soporte: str = "support",
    col_id_prod: str = "producto_id",
    col_margen: str = "margen_unitario_pen",
    atol: float = 1e-12,
) -> pd.DataFrame:
    """
    Filtra itemsets candidatos de longitud 2 o 3 y calcula dominancia de Pareto
    maximizando simultáneamente: soporte, tamano y margen_ref.
    """
    if df_itemsets.empty:
        return pd.DataFrame(columns=COLUMNAS_SKY)

    mapa_margen = {
        str(k): float(v)
        for k, v in zip(productos_df[col_id_prod], productos_df[col_margen])
    }

    # Consolidar por frozenset tomando el máximo soporte si hubiera duplicados
    soporte_por_itemset: dict[frozenset, float] = {}
    for _, fila in df_itemsets.iterrows():
        items = frozenset(str(x) for x in fila[col_itemset])
        if len(items) not in (2, 3):
            continue
        sop = float(fila[col_soporte])
        if items not in soporte_por_itemset or sop > soporte_por_itemset[items]:
            soporte_por_itemset[items] = sop

    if not soporte_por_itemset:
        return pd.DataFrame(columns=COLUMNAS_SKY)

    registros: list[dict] = []
    for items, sop in soporte_por_itemset.items():
        tam = len(items)
        margen_ref = sum(mapa_margen.get(p, 0.0) for p in items)
        registros.append({
            "itemset": " + ".join(sorted(items)),
            "n_items": tam,
            "soporte": sop,
            "tamano": tam,
            "margen_ref": margen_ref,
        })

    sky = pd.DataFrame(registros)
    vals = sky[["soporte", "tamano", "margen_ref"]].to_numpy(dtype=float)
    n = len(vals)
    dominado_por: list[list[str]] = [[] for _ in range(n)]

    # j domina a i si vals[j] >= vals[i] en todas las métricas (con tolerancia atol)
    # y vals[j] > vals[i] en al menos una métrica.
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ge_all = bool(np.all(vals[j] + atol >= vals[i]))
            gt_any = bool(np.any(vals[j] > vals[i] + atol))
            if ge_all and gt_any:
                dominado_por[i].append(sky.loc[j, "itemset"])

    sky["es_dominado"] = [len(d) > 0 for d in dominado_por]
    sky["es_skypattern"] = ~sky["es_dominado"]
    sky["dominado_por"] = [", ".join(d) if d else "-" for d in dominado_por]

    return (
        sky.sort_values(
            by=["es_skypattern", "soporte", "margen_ref", "tamano"],
            ascending=[False, False, False, False],
        )
        .reset_index(drop=True)[COLUMNAS_SKY]
    )