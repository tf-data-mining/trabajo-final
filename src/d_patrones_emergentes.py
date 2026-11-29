from collections.abc import Iterable
import numpy as np
import pandas as pd

COLUMNAS_EMERGENTES = [
    "comparacion",
    "itemset",
    "n_items",
    "conteo_objetivo",
    "n_tickets_objetivo",
    "soporte_objetivo",
    "conteo_base",
    "n_tickets_base",
    "soporte_base",
    "crecimiento",
    "crecimiento_infinito",
    "cumple_umbral_finito",
]


def construir_canastas_por_ticket(detalle_df: pd.DataFrame) -> dict[object, frozenset]:
    """Construye un diccionario {ticket_id: frozenset(producto_id)} a partir del detalle."""
    if detalle_df.empty:
        return {}
    return (
        detalle_df.groupby("ticket_id")["producto_id"]
        .apply(frozenset)
        .to_dict()
    )


def _normalizar_candidatos(candidatos: Iterable[Iterable]) -> list[frozenset]:
    """Convierte itemsets a frozenset y elimina duplicados conservando el orden."""
    vistos: set[frozenset] = set()
    unicos: list[frozenset] = []
    for itemset in candidatos:
        fs = frozenset(itemset)
        if fs and fs not in vistos:
            vistos.add(fs)
            unicos.append(fs)
    return unicos


def comparar_patrones_emergentes(
    tickets_df: pd.DataFrame,
    detalle_df: pd.DataFrame,
    col_grupo: str,
    grupo_objetivo: object,
    grupo_base: object,
    candidatos: Iterable[Iterable],
    min_sop_objetivo: float = 0.01,
    umbral_crecimiento: float = 1.5,
) -> pd.DataFrame:
    """
    Compara el soporte relativo de itemsets candidatos entre grupo_objetivo y grupo_base.
    No trata crecimiento infinito como evidencia automática (cumple_umbral_finito = False).
    """
    canastas = construir_canastas_por_ticket(detalle_df)
    candidatos_limpios = _normalizar_candidatos(candidatos)

    tickets_obj = tickets_df.loc[tickets_df[col_grupo] == grupo_objetivo, "ticket_id"].unique()
    tickets_base = tickets_df.loc[tickets_df[col_grupo] == grupo_base, "ticket_id"].unique()

    n_obj = len(tickets_obj)
    n_base = len(tickets_base)

    c_obj = [canastas.get(tid, frozenset()) for tid in tickets_obj]
    c_base = [canastas.get(tid, frozenset()) for tid in tickets_base]

    filas: list[dict] = []
    for itemset in candidatos_limpios:
        cnt_obj = sum(1 for c in c_obj if itemset.issubset(c))
        cnt_base = sum(1 for c in c_base if itemset.issubset(c))

        sop_obj = (cnt_obj / n_obj) if n_obj > 0 else 0.0
        sop_base = (cnt_base / n_base) if n_base > 0 else 0.0

        if sop_obj < min_sop_objetivo:
            continue

        if sop_base > 0.0:
            crecimiento = sop_obj / sop_base
            es_infinito = False
            cumple_umbral = bool(crecimiento >= umbral_crecimiento)
        else:
            crecimiento = np.inf if cnt_obj > 0 else np.nan
            es_infinito = bool(cnt_obj > 0)
            cumple_umbral = False  # prudencia: sin soporte base no se valida como umbral finito

        etiqueta = " + ".join(sorted(map(str, itemset)))
        filas.append({
            "comparacion": f"{grupo_objetivo} vs {grupo_base}",
            "itemset": etiqueta,
            "n_items": len(itemset),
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

    if not filas:
        return pd.DataFrame(columns=COLUMNAS_EMERGENTES)

    df_res = pd.DataFrame(filas, columns=COLUMNAS_EMERGENTES)
    return df_res.sort_values(
        by=["cumple_umbral_finito", "crecimiento", "soporte_objetivo"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)