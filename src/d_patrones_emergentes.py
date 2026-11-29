import pandas as pd
import numpy as np

def construir_canastas_por_ticket(detalle_df: pd.DataFrame) -> dict[str, frozenset]:
    return (
        detalle_df.groupby("ticket_id")["producto_id"]
        .apply(frozenset)
        .to_dict()
    )


def comparar_patrones_emergentes(
    tickets_df: pd.DataFrame,
    detalle_df: pd.DataFrame,
    col_grupo: str,
    grupo_objetivo: str,
    grupo_base: str,
    candidatos: list[frozenset],
    min_sop_objetivo: float = 0.01,
    umbral_crecimiento: float = 1.5
) -> pd.DataFrame:
    canastas = construir_canastas_por_ticket(detalle_df)

    tickets_obj = tickets_df.loc[tickets_df[col_grupo] == grupo_objetivo, "ticket_id"].unique()
    tickets_base = tickets_df.loc[tickets_df[col_grupo] == grupo_base, "ticket_id"].unique()

    n_obj, n_base = len(tickets_obj), len(tickets_base)
    c_obj = [canastas.get(tid, frozenset()) for tid in tickets_obj]
    c_base = [canastas.get(tid, frozenset()) for tid in tickets_base]

    filas = []
    for itemset in candidatos:
        cnt_obj = sum(1 for c in c_obj if itemset.issubset(c))
        cnt_base = sum(1 for c in c_base if itemset.issubset(c))

        sop_obj = cnt_obj / n_obj if n_obj > 0 else 0.0
        sop_base = cnt_base / n_base if n_base > 0 else 0.0

        if sop_obj < min_sop_objetivo:
            continue

        if sop_base > 0:
            crecimiento = sop_obj / sop_base
            es_infinito = False
            cumple_umbral = crecimiento >= umbral_crecimiento
        else:
            crecimiento = np.inf if cnt_obj > 0 else np.nan
            es_infinito = cnt_obj > 0
            cumple_umbral = False  # prudencia: no tratar crecimiento infinito como evidencia automática

        filas.append({
            "comparacion": f"{grupo_objetivo} vs {grupo_base}",
            "itemset": " + ".join(sorted(itemset)),
            "conteo_objetivo": cnt_obj,
            "n_tickets_objetivo": n_obj,
            "soporte_objetivo": sop_obj,
            "conteo_base": cnt_base,
            "n_tickets_base": n_base,
            "soporte_base": sop_base,
            "crecimiento": crecimiento,
            "crecimiento_infinito": es_infinito,
            "cumple_umbral_finito": cumple_umbral,
        })

    return pd.DataFrame(filas)