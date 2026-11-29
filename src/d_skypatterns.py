import numpy as np
import pandas as pd

def calcular_skypatterns_2_3(
    df_itemsets: pd.DataFrame,
    productos_df: pd.DataFrame,
    col_itemset: str = "itemsets",
    col_soporte: str = "support"
) -> pd.DataFrame:
    """
    df_itemsets debe contener colecciones de producto_id en col_itemset y soporte en col_soporte.
    Filtra longitud 2 o 3 y calcula dominancia de Pareto maximizando soporte, tamaño y margen_ref.
    """
    mapa_margen = dict(zip(productos_df["producto_id"], productos_df["margen_unitario_pen"]))

    registros = []
    for _, fila in df_itemsets.iterrows():
        items = frozenset(fila[col_itemset])
        tam = len(items)
        if tam not in (2, 3):
            continue
        margen_ref = sum(float(mapa_margen.get(p, 0.0)) for p in items)
        registros.append({
            "itemset": " + ".join(sorted(items)),
            "n_items": tam,
            "soporte": float(fila[col_soporte]),
            "tamano": tam,
            "margen_ref": margen_ref,
        })

    sky = pd.DataFrame(registros)
    if sky.empty:
        return sky

    vals = sky[["soporte", "tamano", "margen_ref"]].to_numpy(dtype=float)
    n = len(vals)
    dominado_por = [[] for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ge_all = np.all(vals[j] >= vals[i])
            gt_any = np.any(vals[j] > vals[i])
            if ge_all and gt_any:
                dominado_por[i].append(sky.loc[j, "itemset"])

    sky["es_dominado"] = [len(d) > 0 for d in dominado_por]
    sky["es_skypattern"] = ~sky["es_dominado"]
    sky["dominado_por"] = [", ".join(d) if d else "-" for d in dominado_por]
    return sky.sort_values(by=["es_skypattern", "soporte", "margen_ref"], ascending=[False, False, False]).reset_index(drop=True)