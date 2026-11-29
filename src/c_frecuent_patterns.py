from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from scipy.stats import binomtest

@dataclass(frozen=True)
class ConfigMine:
    """Parámetros del experimento de minería de itemsets y reglas."""
    soportes: tuple[float, ...] = (0.01, 0.02, 0.03)
    max_len: int = 3
    n_rep: int = 3
    tol: float = 1e-9
    soporte_trabajo: float = 0.01
    min_conteo: int = 100
    min_conf: float = 0.50
    min_lift: float = 1.50
    alpha: float = 0.05
    n_reglas: int = 5


# ---------------------------------------------------------------------------
# 1. Carga, auditoría y preparación de transacciones
# ---------------------------------------------------------------------------

def load_mining_data(base_dir: Path) -> tuple[pd.DataFrame, dict[str, str], dict[str, int]]:
    detail = pd.read_csv(base_dir / "detail_mineria_80.csv")
    tickets = pd.read_csv(base_dir / "tickets_mineria_80.csv")
    tickets_res = pd.read_csv(base_dir / "tickets_reserva_20.csv")
    products = pd.read_csv(base_dir / "productos_limpio.csv")

    nombre = dict(zip(products["producto_id"], products["producto"]))
    auditoria = {
        "lineas_detalle": len(detail),
        "tickets_mineria": int(tickets["ticket_id"].nunique()),
        "tickets_fuera_mineria": int((~detail["ticket_id"].isin(tickets["ticket_id"])).sum()),
        "clientes_compartidos_reserva": len(set(tickets["cliente_id"]) & set(tickets_res["cliente_id"])),
    }
    return detail, nombre, auditoria


def build_baskets(detail: pd.DataFrame, nombre: dict[str, str]) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Agrupa transacciones por ticket, codifica la matriz binaria y resume soportes por ítem."""
    canastas = detail.groupby("ticket_id")["producto_id"].apply(lambda s: sorted(set(s)))

    te = TransactionEncoder()
    X = pd.DataFrame(te.fit_transform(canastas.tolist()), columns=te.columns_)

    soporte_item = (
        X.mean()
        .rename("soporte")
        .to_frame()
        .assign(producto=lambda d: d.index.map(nombre))
        .sort_values("soporte", ascending=False)
    )
    stats_canasta = canastas.str.len().describe().round(2).to_dict()
    return canastas, X, soporte_item, stats_canasta


def formatear_itemset(itemset: frozenset | set | list, nombre: dict[str, str]) -> str:
    """Convierte un conjunto de IDs de producto en una etiqueta legible."""
    return " + ".join(nombre[p] for p in sorted(itemset))


# ---------------------------------------------------------------------------
# 2. Benchmark Apriori vs. FP-Growth y equivalencia
# ---------------------------------------------------------------------------

def execute_benchmark(
    X: pd.DataFrame,
    cfg: ConfigMine,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, float], pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Ejecuta Apriori y FP-Growth con calentamiento y alternancia, y verifica equivalencia."""
    algos: dict[str, Callable] = {"Apriori": apriori, "FP-Growth": fpgrowth}

    def minar(algo: str, soporte: float) -> pd.DataFrame:
        return algos[algo](X, min_support=soporte, use_colnames=True, max_len=cfg.max_len)

    # Calentamiento (no se mide)
    for algo in algos:
        minar(algo, max(cfg.soportes))

    tiempos: list[dict] = []
    resultados: dict[tuple[str, float], pd.DataFrame] = {}

    for sop in cfg.soportes:
        for rep in range(cfg.n_rep):
            orden = list(algos) if rep % 2 == 0 else list(algos)[::-1]
            for algo in orden:
                t0 = time.perf_counter()
                res = minar(algo, sop)
                dt = time.perf_counter() - t0
                tiempos.append({
                    "soporte_min": sop,
                    "algoritmo": algo,
                    "rep": rep + 1,
                    "tiempo_ms": dt * 1000,
                    "n_itemsets": len(res),
                })
                resultados[(algo, sop)] = res

    df_t = pd.DataFrame(tiempos)
    resumen_t = (
        df_t.groupby(["soporte_min", "algoritmo"])
        .agg(
            n_itemsets=("n_itemsets", "first"),
            media_ms=("tiempo_ms", "mean"),
            desv_ms=("tiempo_ms", "std"),
            min_ms=("tiempo_ms", "min"),
        )
        .round(2)
    )

    verif = verify_equivalence(resultados, cfg.soportes, cfg.tol)

    por_long = (
        pd.DataFrame({
            sop: resultados[("FP-Growth", sop)]["itemsets"].str.len().value_counts()
            for sop in cfg.soportes
        })
        .fillna(0)
        .astype(int)
    )
    por_long.index.name, por_long.columns.name = "longitud", "soporte_min"

    return df_t, resumen_t, resultados, verif, por_long


def verify_equivalence(
    resultados: dict[tuple[str, float], pd.DataFrame],
    soportes: tuple[float, ...],
    tol: float = 1e-9,
) -> pd.DataFrame:
    """Compara conjuntos de itemsets y diferencias máximas de soporte entre Apriori y FP-Growth."""
    def a_dict(df: pd.DataFrame) -> dict[frozenset, float]:
        return dict(zip(df["itemsets"].apply(frozenset), df["support"]))

    filas = []
    for sop in soportes:
        a = a_dict(resultados[("Apriori", sop)])
        f = a_dict(resultados[("FP-Growth", sop)])
        comunes = a.keys() & f.keys()
        max_dif = max((abs(a[k] - f[k]) for k in comunes), default=0.0)
        filas.append({
            "soporte_min": sop,
            "itemsets_apriori": len(a),
            "itemsets_fpgrowth": len(f),
            "solo_apriori": len(a.keys() - f.keys()),
            "solo_fpgrowth": len(f.keys() - a.keys()),
            "max_dif_soporte": max_dif,
            "equivalentes": a.keys() == f.keys() and all(abs(a[k] - f[k]) <= tol for k in comunes),
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 3. Minería de reglas, prueba binomial con Bonferroni y ejemplos descartados
# ---------------------------------------------------------------------------

def generate_and_filter_rules(
    X: pd.DataFrame,
    N: int,
    nombre: dict[str, str],
    cfg: ConfigMine,
) -> dict:
    """Genera reglas desde el soporte de trabajo, evalúa mejora estadística y aplica el embudo."""
    freq = fpgrowth(X, min_support=cfg.soporte_trabajo, use_colnames=True, max_len=cfg.max_len)
    sop_de = dict(zip(freq["itemsets"].apply(frozenset), freq["support"]))

    reglas = association_rules(freq, num_itemsets=N, metric="confidence", min_threshold=0.0)
    reglas = reglas[
        [
            "antecedents",
            "consequents",
            "antecedent support",
            "consequent support",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
        ]
    ].copy()

    etiqueta = lambda s: formatear_itemset(s, nombre)
    reglas["regla"] = reglas["antecedents"].apply(etiqueta) + "  →  " + reglas["consequents"].apply(etiqueta)
    reglas["conteo"] = (reglas["support"] * N).round().astype(int)
    reglas["itemset"] = [frozenset(a | c) for a, c in zip(reglas["antecedents"], reglas["consequents"])]

    def conf_mejor_subregla(ant: frozenset, cons: frozenset) -> float:
        sub_confs = [sop_de[cons]]
        for k in range(1, len(ant)):
            for sub in combinations(ant, k):
                sub_fs = frozenset(sub)
                sub_confs.append(sop_de[sub_fs | cons] / sop_de[sub_fs])
        return max(sub_confs)

    reglas["conf_base"] = [
        conf_mejor_subregla(a, c) for a, c in zip(reglas["antecedents"], reglas["consequents"])
    ]
    reglas["mejora"] = reglas["confidence"] - reglas["conf_base"]
    n_ant = (reglas["antecedent support"] * N).round().astype(int)
    reglas["p_mejora"] = [
        binomtest(int(k), int(n), q, alternative="greater").pvalue
        for k, n, q in zip(reglas["conteo"], n_ant, reglas["conf_base"])
    ]

    # Embudo secuencial
    embudo: list[tuple[str, pd.DataFrame]] = [("Reglas generadas", reglas)]
    r = reglas[reglas["conteo"] >= cfg.min_conteo]
    embudo.append((f"conteo ≥ {cfg.min_conteo}", r))

    r = r[r["confidence"] >= cfg.min_conf]
    embudo.append((f"confianza ≥ {cfg.min_conf}", r))

    r = r[r["lift"] >= cfg.min_lift]
    embudo.append((f"lift ≥ {cfg.min_lift}", r))

    n_comp = len(r)
    alpha_bonf = cfg.alpha / n_comp
    r = r[r["p_mejora"] < alpha_bonf]
    embudo.append((f"mejora significativa (p < {cfg.alpha}/{n_comp})", r))

    r = r.sort_values("confidence", ascending=False).drop_duplicates("itemset")
    embudo.append(("una dirección por itemset", r))

    candidatas = r.sort_values(["lift", "support"], ascending=False)
    seleccion = candidatas.head(cfg.n_reglas).reset_index(drop=True)
    resumen_embudo = pd.DataFrame([(etapa, len(d)) for etapa, d in embudo], columns=["etapa", "reglas"])

    return {
        "freq": freq,
        "sop_de": sop_de,
        "reglas": reglas,
        "embudo": embudo,
        "resumen_embudo": resumen_embudo,
        "alpha_bonf": alpha_bonf,
        "seleccion": seleccion,
    }


def extract_descarted_examples(
    reglas: pd.DataFrame,
    embudo: list[tuple[str, pd.DataFrame]],
    seleccion: pd.DataFrame,
    alpha_bonf: float,
    min_conteo: int,
) -> pd.DataFrame:
    """Identifica 4 casos ilustrativos de reglas descartadas por los filtros del embudo."""
    cols = ["regla", "conteo", "support", "confidence", "lift", "leverage", "conviction", "mejora", "p_mejora"]
    desc = []

    # 1) Mayor confianza del universo pero redundante frente a una sub-regla
    r1 = reglas[reglas["conteo"] >= min_conteo].sort_values("confidence", ascending=False).iloc[0]
    base1 = (
        reglas[
            (reglas["consequents"] == r1["consequents"])
            & (reglas["antecedents"].apply(lambda a: a < r1["antecedents"]))
        ]
        .sort_values("confidence")
        .iloc[-1]
    )
    desc.append({
        **r1[cols].to_dict(),
        "motivo": (
            f"Redundante: tiene la confianza más alta, pero '{base1['regla']}' ya logra {base1['confidence']:.3f}; "
            f"añadir el otro producto solo mejora {r1['mejora']:.3f} (p = {r1['p_mejora']:.2f}, no significativa) "
            f"y reduce el soporte de {base1['support']:.3f} a {r1['support']:.3f}."
        ),
    })

    # 1b) Regla compuesta más cercana a pasar el umbral de Bonferroni
    cerca = embudo[3][1]
    r1b = cerca[cerca["p_mejora"] >= alpha_bonf].sort_values("p_mejora").iloc[0]
    desc.append({
        **r1b[cols].to_dict(),
        "motivo": (
            f"No significativa: supera la confianza de su mejor sub-regla ({r1b['conf_base']:.3f}) por {r1b['mejora']:.3f}, "
            f"pero p = {r1b['p_mejora']:.3f} no sobrevive la corrección por {len(cerca)} comparaciones (umbral {alpha_bonf:.1e}); "
            f"con tantas reglas evaluadas, mejoras así aparecen por azar."
        ),
    })

    # 2) Confianza aparentemente alta pero lift cercano a 1
    r2 = (
        reglas[(reglas["conteo"] >= min_conteo) & (reglas["lift"] < 1.1)]
        .sort_values("confidence", ascending=False)
        .iloc[0]
    )
    cs = reglas.loc[r2.name, "consequent support"]
    desc.append({
        **r2[cols].to_dict(),
        "motivo": (
            f"Engañosa: {r2['confidence']:.1%} de confianza parece útil, pero el consecuente ya aparece en {cs:.1%} "
            f"de todos los tickets; lift {r2['lift']:.2f} ≈ independencia."
        ),
    })

    # 3) Dirección inversa de la regla más fuerte seleccionada
    top = seleccion.iloc[0]
    r3 = reglas[
        (reglas["antecedents"] == top["consequents"]) & (reglas["consequents"] == top["antecedents"])
    ].iloc[0]
    desc.append({
        **r3[cols].to_dict(),
        "motivo": (
            f"Duplicada: mismo itemset, soporte y lift que '{top['regla']}'; con menor confianza "
            f"({r3['confidence']:.3f} vs {top['confidence']:.3f}) no aporta un hallazgo distinto."
        ),
    })

    return pd.DataFrame(desc)


# ---------------------------------------------------------------------------
# 4. Itemsets cerrados, maximales y contraste sin cota de longitud
# ---------------------------------------------------------------------------

def classify_close_maximals(
    universo_conteos: dict[frozenset, int],
    items: list[str],
    max_len: int,
) -> pd.DataFrame:
    """Clasifica cada itemset frecuente como cerrado y/o maximal respecto al universo dado."""
    filas = []
    for s, c in universo_conteos.items():
        sup_inm = [s | {i} for i in items if i not in s] if len(s) < max_len else []
        en_u = [t for t in sup_inm if t in universo_conteos]
        filas.append({
            "itemset": s,
            "longitud": len(s),
            "conteo": c,
            "cerrado": all(universo_conteos[t] != c for t in en_u),
            "maximal": len(en_u) == 0,
        })
    return pd.DataFrame(filas)


def analyse_itemsets_stucture(
    sop_de: dict[frozenset, float],
    X: pd.DataFrame,
    N: int,
    nombre: dict[str, str],
    cfg: ConfigMine,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Evalúa cerrados y maximales en U (acotado por max_len) y los contrasta sin límite de longitud."""
    items = sorted(X.columns)
    conteo_de = {s: int(round(v * N)) for s, v in sop_de.items()}

    cm = classify_close_maximals(conteo_de, items, cfg.max_len)
    cm["productos"] = cm["itemset"].apply(lambda s: formatear_itemset(s, nombre))

    tabla_cm = cm.groupby("longitud").agg(
        frecuentes=("itemset", "size"),
        cerrados=("cerrado", "sum"),
        maximales=("maximal", "sum"),
    )
    tabla_cm.loc["Total"] = tabla_cm.sum()

    # Contraste sin límite de longitud
    freq_libre = fpgrowth(X, min_support=cfg.soporte_trabajo, use_colnames=True)
    conteo_libre = {
        frozenset(s): int(round(v * N)) for s, v in zip(freq_libre["itemsets"], freq_libre["support"])
    }
    cm_libre = classify_close_maximals(conteo_libre, items, max_len=len(items)).set_index("itemset")

    comp = cm[cm["longitud"] == cfg.max_len].copy()
    comp["cerrado_global"] = comp["itemset"].map(cm_libre["cerrado"])
    comp["maximal_global"] = comp["itemset"].map(cm_libre["maximal"])

    resumen_global = {
        "longitud_max_libre": int(freq_libre["itemsets"].str.len().max()),
        "n_longitud_max_u": len(comp),
        "siguen_maximales": int(comp["maximal_global"].sum()),
        "siguen_cerrados": int(comp["cerrado_global"].sum()),
    }
    return cm, tabla_cm, resumen_global


# ---------------------------------------------------------------------------
# 5. Exportación de artefactos del Bloque C
# ---------------------------------------------------------------------------

def export_mining_artefacts(
    proc_dir: str | Path,
    freq: pd.DataFrame,
    cm: pd.DataFrame,
    seleccion: pd.DataFrame,
    N: int,
) -> Path:
    """Guarda itemsets frecuentes (pkl/csv) y reglas seleccionadas (csv) en data/processed."""
    out_dir = Path(proc_dir)

    freq_out = freq[["itemsets", "support"]].copy()
    freq_out["itemsets"] = freq_out["itemsets"].apply(frozenset)
    freq_out.to_pickle(out_dir / "itemsets_frecuentes_mineria.pkl")

    (
        cm.assign(
            itemset=cm["itemset"].apply(lambda s: "|".join(sorted(s))),
            soporte=cm["conteo"] / N,
        )[["itemset", "productos", "longitud", "conteo", "soporte", "cerrado", "maximal"]]
        .to_csv(out_dir / "itemsets_frecuentes_mineria.csv", index=False)
    )

    (
        seleccion.assign(
            antecedentes=seleccion["antecedents"].apply(lambda s: "|".join(sorted(s))),
            consecuentes=seleccion["consequents"].apply(lambda s: "|".join(sorted(s))),
        )[["antecedentes", "consecuentes", "regla", "conteo", "support", "confidence", "lift"]]
        .to_csv(out_dir / "reglas_seleccionadas.csv", index=False)
    )

    return out_dir