# =========================
# Amor y Algoritmos — v4 (ES)
# Sin sidebar, sin duplicados, estética unificada y etiquetas "humanas".
# =========================
import streamlit as st
import pandas as pd
import numpy as np
import os
import altair as alt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ----------------- CONFIG -----------------
st.set_page_config(page_title="Amor y Algoritmos", layout="wide")

# ----------- STYLE (cores, centralização e formato numérico) -----------
BANNER_BG = "#ffe6ea"
CARD_BG = "#ffe6ea"
PRIMARY_TXT = "#1f2937"

st.markdown(
    f"""
    <style>
    .block-container {{
        text-align: center !important;
    }}
    .banner {{
        background: {BANNER_BG};
        padding: 36px 28px;
        border-radius: 20px;
        margin-bottom: 18px;
        text-align: center;
    }}
    .banner h1 {{
        color: {PRIMARY_TXT};
        font-size: 44px;
        margin: 0;
        font-weight: 800;
    }}
    .banner p {{
        color: #353535;
        font-size: 16px;
        margin-top: 8px;
    }}
    .metric-box {{
        flex: 1;
        min-width: 220px;
        background-color: {CARD_BG};
        padding: 20px 0;
        border-radius: 16px;
        box-shadow: 0px 2px 6px rgba(0,0,0,0.05);
    }}
    .metrics-row {{
        display: flex;
        justify-content: space-around;
        flex-wrap: wrap;
        gap: 1rem;
        margin-bottom: 1rem;
    }}
    .metric-box h3 {{
        margin: 0;
        color: #5b5b5b;
        font-size: 16px;
        font-weight: 600;
    }}
    .metric-box p {{
        margin: 4px 0 0 0;
        color: {PRIMARY_TXT};
        font-size: 28px;
        font-weight: 800;
    }}
    .section-title {{
        font-size: 26px;
        font-weight: 800;
        margin-top: 25px;
        margin-bottom: 12px;
        text-align: center;
    }}
    .viz-card {{
        background: #fff;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        margin-bottom: 12px;
        text-align: left;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------- Tema Altair para manter a estética dos gráficos ---------
def love_theme():
    return {
        "config": {
            "background": "transparent",
            "axis": {
                "labelColor": PRIMARY_TXT,
                "titleColor": PRIMARY_TXT,
                "grid": True,
                "gridColor": "#f8d9df",
                "tickColor": "#f3b6c2"
            },
            "legend": {"labelColor": PRIMARY_TXT, "titleColor": PRIMARY_TXT},
            "view": {"stroke": "transparent"},
            "title": {"color": PRIMARY_TXT, "fontSize": 16, "fontWeight": 800},
            "range": {
                "category": ["#d94675", "#8b5cf6", "#ec4899", "#06b6d4", "#f59e0b"]
            },
            "bar": {"cornerRadiusTopLeft": 6, "cornerRadiusTopRight": 6}
        }
    }

alt.themes.register("love_theme", love_theme)
alt.themes.enable("love_theme")

# ----------- BANNER -----------
st.markdown(
    """
    <div class="banner">
      <h1>💘 Amor y Algoritmos: Lo que los Datos Dicen del Match 💘</h1>
      <p>Análisis de compatibilidad, atracción y matches en citas rápidas</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------- CARGA DE DATOS -----------
CANDIDATE_PATHS = [
    "./dat/Speed_Dating_Data.csv",
    "/mnt/data/Speed_Dating_Data.csv",
    "./Speed_Dating_Data.csv",
]
DEFAULT_CSV = next((p for p in CANDIDATE_PATHS if os.path.exists(p)), None)

if DEFAULT_CSV:
    df = pd.read_csv(DEFAULT_CSV, encoding_errors="ignore")
else:
    st.error("No se encontró el CSV. Colócalo en ./dat/Speed_Dating_Data.csv o /mnt/data/Speed_Dating_Data.csv.")
    st.stop()

# ----------- LIMPIEZA -----------
df = df.copy()
if "gender" in df.columns:
    df = df[df["gender"].isin([0, 1])]  # 0=femenino, 1=masculino en este dataset
df["match"] = pd.to_numeric(df.get("match", np.nan), errors="coerce")
df = df.dropna(subset=["match"])

# ----------- HELPERS -----------
def fmt_int(x: int) -> str:
    return f"{x:,.0f}".replace(",", ".")

def fmt_pct(x: float, decimals: int = 1) -> str:
    return f"{x:.{decimals}f}".replace(",", ".") + "%"

GENDER_MAP = {0: "Femenino", 1: "Masculino"}

# Mapa de códigos -> etiquetas lindas (ES)
NICE = {
    "attr": "Atractivo físico",
    "sinc": "Sinceridad",
    "intel": "Inteligencia",
    "fun": "Diversión",
    "amb": "Ambición",
    "shar": "Intereses compartidos",
}
DECL_IN = ["attr1_1","sinc1_1","intel1_1","fun1_1","amb1_1","shar1_1"]
RATE_IN = ["attr","sinc","intel","fun","amb","shar"]

def available(cols): return [c for c in cols if c in df.columns]

DECL_COLS = available(DECL_IN)
RATE_COLS = available(RATE_IN)

# ----------- MÉTRICAS (única línea) -----------
participants = df["iid"].nunique() if "iid" in df.columns else (df["id"].nunique() if "id" in df.columns else df.shape[0])
interactions = len(df)
matches = int((df["match"] == 1).sum())
match_rate = (matches / interactions * 100) if interactions else 0.0

st.markdown(
    f"""
    <div class="metrics-row">
        <div class="metric-box"><h3>👥 Participantes</h3><p>{fmt_int(participants)}</p></div>
        <div class="metric-box"><h3>💬 Citas (interacciones)</h3><p>{fmt_int(interactions)}</p></div>
        <div class="metric-box"><h3>💞 Matches</h3><p>{fmt_int(matches)}</p></div>
        <div class="metric-box"><h3>📈 Tasa de match</h3><p>{fmt_pct(match_rate)}</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")

# ============================================================
# 💞 Resumen simple — edades y diferencia promedio en matches (CORREGIDO)
# ============================================================
st.markdown('<div class="section-title">💞 Resumen de edades</div>', unsafe_allow_html=True)
st.markdown('<div class="viz-card">', unsafe_allow_html=True)

# helper para garantir numérico
def _num(s):
    return pd.to_numeric(s, errors="coerce")

if all(c in df.columns for c in ["age", "age_o", "match"]) and (
    ("iid" in df.columns)  # para deduplicar participantes
):
    d = df.copy()
    d["age"]   = _num(d["age"])
    d["age_o"] = _num(d["age_o"])
    d["match"] = _num(d["match"])

    # -------- RANGO DE EDADES (único por participante)
    # pega uma linha por iid (a primeira com age válido)
    part = d[["iid", "age"]].dropna().sort_values("iid").drop_duplicates("iid", keep="first")
    if not part.empty:
        age_min = int(np.floor(part["age"].min()))
        age_max = int(np.ceil(part["age"].max()))
    else:
        age_min, age_max = np.nan, np.nan

    # -------- DIFERENCIA MEDIA EN MATCHES (|age - age_o|)
    mm = d.loc[(d["match"] == 1) & d["age"].notna() & d["age_o"].notna(), ["age", "age_o"]]
    if not mm.empty:
        diff_mean = float((mm["age"] - mm["age_o"]).abs().mean())
    else:
        diff_mean = np.nan

    # --- UI
    st.markdown(
        f"""
        <style>
            .summary-cards {{
                display: flex; gap: 1.5rem; justify-content: center; margin-top: 1rem;
            }}
            .summary-card {{
                background: #ffe6ea; padding: 1.2rem 1.6rem; border-radius: 16px;
                text-align: center; flex: 1; max-width: 300px; box-shadow: 0 2px 6px rgba(0,0,0,0.08);
            }}
            .summary-card h3 {{
                color: #5b5b5b; font-size: 0.9rem; margin-bottom: 0.3rem; text-transform: uppercase; letter-spacing: .5px;
            }}
            .summary-card p {{
                font-size: 1.8rem; font-weight: 800; color: #1f2937; margin: 0;
            }}
        </style>

        <div class="summary-cards">
            <div class="summary-card">
                <h3>🎯 Rango de edades</h3>
                <p>{'-' if pd.isna(age_min) else age_min}–{'-' if pd.isna(age_max) else age_max} años</p>
            </div>
            <div class="summary-card">
                <h3>💞 Promedio diferencia en matches</h3>
                <p>{'-' if pd.isna(diff_mean) else f'{diff_mean:.1f}'} años</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.info("Faltan columnas 'iid', 'age', 'age_o' y/o 'match'.")




# ============================================================
# 1) Declarado vs. Real — Mujeres x Hombres (lado a lado)
# ============================================================
st.markdown('<div class="section-title">✨ Declarado vs. Real: Mujeres y Hombres</div>', unsafe_allow_html=True)
st.markdown('<div class="viz-card">', unsafe_allow_html=True)

WOMEN_COLOR = "#c0265e"   # rosa escuro
MEN_COLOR   = "#2563eb"   # azul
ORDER_NICE = [NICE[c] for c in RATE_COLS] if RATE_COLS else list(NICE.values())

def _declared_top(df_in, decl_cols):
    """Retorna dataframe com a coluna 'top_decl_pretty' (etiqueta NICE) e 'Género'."""
    base_decl = df_in[["iid","gender"] + decl_cols].dropna()
    if base_decl.empty: 
        return pd.DataFrame()
    top = base_decl.assign(top=base_decl[decl_cols].idxmax(axis=1).str.replace("1_1","", regex=False))
    top["Género"] = top["gender"].map(GENDER_MAP)
    top["top_decl_pretty"] = top["top"].map(NICE).fillna(top["top"])
    return top[["iid","Género","top_decl_pretty"]]

def _real_importance(df_in, rate_cols):
    """Coeficientes absolutos de LR escalada (importância real)."""
    Xy = df_in[rate_cols + ["match"]].dropna()
    if len(Xy) < 80 or Xy["match"].nunique() < 2:
        return pd.DataFrame()
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=600))])
    pipe.fit(Xy[rate_cols].astype(float), Xy["match"].astype(int))
    return pd.DataFrame({
        "Atributo": [NICE[c] for c in rate_cols],
        "Importancia (|coef.|)": np.abs(pipe.named_steps["lr"].coef_[0]),
    })

# -------- Declarado (lado a lado) — CONTAR PESSOA ÚNICA --------
c_decl_l, c_decl_r = st.columns(2)

if DECL_COLS and "gender" in df.columns:
    # carregar visão "crua" para não perder quem não tem match
    try:
        df_decl = pd.read_csv(DEFAULT_CSV, encoding_errors="ignore")
    except Exception:
        df_decl = df.copy()

    # manter apenas gêneros válidos
    df_decl = df_decl[df_decl["gender"].isin([0, 1])]

    # === função que garante 1 linha por pessoa (iid) ===
    def declared_top_unique(dsrc, decl_cols):
        base = dsrc[["iid","gender"] + decl_cols].dropna(subset=decl_cols, how="any")
        # 1 linha por pessoa: se houver duplicadas, pega a primeira
        base = base.sort_values("iid").drop_duplicates(subset="iid", keep="first")
        if base.empty:
            return pd.DataFrame()
        top = base.assign(top=base[decl_cols].idxmax(axis=1).str.replace("1_1","", regex=False))
        top["Género"] = top["gender"].map(GENDER_MAP)
        top["top_decl_pretty"] = top["top"].map(NICE).fillna(top["top"])
        return top[["iid","Género","top_decl_pretty"]]

    ORDER_NICE = [NICE[c] for c in RATE_COLS] if RATE_COLS else list(NICE.values())

    # MUJERES
    with c_decl_l:
        top_w = declared_top_unique(df_decl[df_decl["gender"]==0], DECL_COLS)
        total_w = int(top_w["iid"].nunique()) if not top_w.empty else 0
        st.markdown("**👩 Mujeres — Lo declarado como más importante**")
        st.caption(f"Participantes mujeres: **{fmt_int(total_w)}**")
        if not top_w.empty:
            cnt_w = top_w.groupby("top_decl_pretty").size().reset_index(name="Participantes")
            chart_w = (
                alt.Chart(cnt_w)
                .mark_bar(color=WOMEN_COLOR)
                .encode(
                    x=alt.X("top_decl_pretty:N", title=None, sort=ORDER_NICE),
                    y=alt.Y("Participantes:Q", title="Participantes"),
                    tooltip=[alt.Tooltip("top_decl_pretty:N", title="Atributo"),
                             alt.Tooltip("Participantes:Q")]
                ).properties(height=320)
            )
            st.altair_chart(chart_w, use_container_width=True)
            # opcional: garantir consistência, soma das barras = total_w
            # st.caption(f"Suma barras: {int(cnt_w['Participantes'].sum())}")
        else:
            st.info("No hay datos declarados para Mujeres.")

    # HOMBRES
    with c_decl_r:
        top_m = declared_top_unique(df_decl[df_decl["gender"]==1], DECL_COLS)
        total_m = int(top_m["iid"].nunique()) if not top_m.empty else 0
        st.markdown("**👨 Hombres — Lo declarado como más importante**")
        st.caption(f"Participantes hombres: **{fmt_int(total_m)}**")
        if not top_m.empty:
            cnt_m = top_m.groupby("top_decl_pretty").size().reset_index(name="Participantes")
            chart_m = (
                alt.Chart(cnt_m)
                .mark_bar(color=MEN_COLOR)
                .encode(
                    x=alt.X("top_decl_pretty:N", title=None, sort=ORDER_NICE),
                    y=alt.Y("Participantes:Q", title="Participantes"),
                    tooltip=[alt.Tooltip("top_decl_pretty:N", title="Atributo"),
                             alt.Tooltip("Participantes:Q")]
                ).properties(height=320)
            )
            st.altair_chart(chart_m, use_container_width=True)
            # st.caption(f"Suma barras: {int(cnt_m['Participantes'].sum())}")
        else:
            st.info("No hay datos declarados para Hombres.")
else:
    st.info("Faltan columnas de preferencias declaradas (attr1_1…shar1_1).")

st.markdown("---")

# -------- Real (lado a lado) — pesos por match (sin modelo) --------
c_real_l, c_real_r = st.columns(2)

if RATE_COLS and "gender" in df.columns:

    def pesos_por_match(dsub: pd.DataFrame):
        """Calcula el peso medio (%) de cada atributo considerando SOLO filas con match==1.
        Normaliza por fila (suma de atributos = 1) y promedia."""
        m = dsub.loc[dsub["match"] == 1, RATE_COLS].dropna()
        if m.empty:
            return None
        # normalización por fila para obtener pesos relativos
        norm = m.div(m.sum(axis=1), axis=0)
        long = norm.melt(var_name="Atributo_code", value_name="peso")
        long["Atributo"] = long["Atributo_code"].map(NICE).fillna(long["Atributo_code"])
        res = long.groupby("Atributo", as_index=False)["peso"].mean()
        res["Peso medio (%)"] = res["peso"] * 100
        # ordenar según tus etiquetas bonitas
        orden = [NICE[c] for c in RATE_COLS]
        res["Atributo"] = pd.Categorical(res["Atributo"], categories=orden, ordered=True)
        return res[["Atributo", "Peso medio (%)"]]

    # MUJERES
    with c_real_l:
        sub_w = df[df["gender"] == 0]
        total_matches_w = int((sub_w["match"] == 1).sum())
        st.markdown("**👩 Mujeres — Lo que pesó en los matches (promedio de pesos por match)**")
        st.caption(f"Total de matches (mujeres): **{fmt_int(total_matches_w)}**")
        res_w = pesos_por_match(sub_w)
        if res_w is not None and not res_w.empty:
            chart_imp_w = (
                alt.Chart(res_w)
                .mark_bar(color=WOMEN_COLOR)
                .encode(
                    x=alt.X("Atributo:N", title=None, sort=[NICE[c] for c in RATE_COLS]),
                    y=alt.Y("Peso medio (%):Q", title="Peso medio (%)"),
                    tooltip=["Atributo:N", alt.Tooltip("Peso medio (%):Q", format=".1f")]
                )
                .properties(height=320)
            )
            st.altair_chart(chart_imp_w, use_container_width=True)
        else:
            st.info("No hay datos suficientes de matches para Mujeres.")

    # HOMBRES
    with c_real_r:
        sub_m = df[df["gender"] == 1]
        total_matches_m = int((sub_m["match"] == 1).sum())
        st.markdown("**👨 Hombres — Lo que pesó en los matches (promedio de pesos por match)**")
        st.caption(f"Total de matches (hombres): **{fmt_int(total_matches_m)}**")
        res_m = pesos_por_match(sub_m)
        if res_m is not None and not res_m.empty:
            chart_imp_m = (
                alt.Chart(res_m)
                .mark_bar(color=MEN_COLOR)
                .encode(
                    x=alt.X("Atributo:N", title=None, sort=[NICE[c] for c in RATE_COLS]),
                    y=alt.Y("Peso medio (%):Q", title="Peso medio (%)"),
                    tooltip=["Atributo:N", alt.Tooltip("Peso medio (%):Q", format=".1f")]
                )
                .properties(height=320)
            )
            st.altair_chart(chart_imp_m, use_container_width=True)
        else:
            st.info("No hay datos suficientes de matches para Hombres.")
else:
    st.info("Faltan columnas de puntuación (attr, sinc, intel, fun, amb, shar).")
    


# ============================================================
# 🔀 Gráfico interativo único (Mujeres y Hombres juntos) — Butterfly
#    Alterna entre: Declarado antes (%)  |  Pesos en matches (%)
# ============================================================

st.markdown('<div class="section-title">🦋 Mujeres y Hombres juntos — Comparación por atributo</div>', unsafe_allow_html=True)
st.markdown('<div class="viz-card">', unsafe_allow_html=True)

ORDER_NICE = [NICE[c] for c in RATE_COLS] if RATE_COLS else list(NICE.values())

# ---------- helpers ROBUSTOS ----------

def declared_percent_by_gender():
    """% de personas por género cuyo 'top declarado' fue cada atributo (1 línea por persona). 
       Robusto: no exige que TODAS las 6 columnas estén llenas."""
    try:
        raw = pd.read_csv(DEFAULT_CSV, encoding_errors="ignore")
    except Exception:
        raw = df.copy()

    if "gender" not in raw.columns or "iid" not in raw.columns:
        return None

    raw = raw[raw["gender"].isin([0, 1])]
    decl_cols = [c for c in ["attr1_1", "sinc1_1", "intel1_1", "fun1_1", "amb1_1", "shar1_1"] if c in raw.columns]
    if not decl_cols:
        return None

    base = raw[["iid", "gender"] + decl_cols].drop_duplicates("iid", keep="first")
    if base.empty:
        return None

    # permitir NaN: preenche com -1 e pega o maior
    filled = base[decl_cols].astype(float).fillna(-1)
    top_code = filled.idxmax(axis=1)  # p.ex. "attr1_1"
    top_code = top_code.str.replace("1_1", "", regex=False)  # -> "attr"
    top = pd.DataFrame({
        "iid": base["iid"].values,
        "gender": base["gender"].values,
        "Atributo": top_code.map(NICE).fillna(top_code)
    })
    top["Género"] = top["gender"].map(GENDER_MAP)

    # % dentro de cada género
    totals = top.groupby("Género")["iid"].nunique().rename("total").reset_index()
    cnt = top.groupby(["Género", "Atributo"])["iid"].nunique().reset_index(name="Personas")
    data = cnt.merge(totals, on="Género", how="left")
    data["Valor (%)"] = (data["Personas"] / data["total"]) * 100
    data["Métrica"] = "Declarado antes (%)"
    return data[["Género", "Atributo", "Valor (%)", "Métrica"]]


def weight_percent_by_gender():
    """Peso medio (%) por atributo considerando SOLO matches, por género (normaliza por línea)."""
    if not RATE_COLS or "gender" not in df.columns or "match" not in df.columns:
        return None

    def pesos(dsub):
        m = dsub.loc[dsub["match"] == 1, RATE_COLS].dropna()
        if m.empty:
            return None
        norm = m.div(m.sum(axis=1), axis=0)
        long = norm.melt(var_name="code", value_name="peso")
        long["Atributo"] = long["code"].map(NICE).fillna(long["code"])
        out = long.groupby("Atributo", as_index=False)["peso"].mean()
        out["Valor (%)"] = out["peso"] * 100
        return out[["Atributo", "Valor (%)"]]

    frames = []
    for g, gname in [(0, "Femenino"), (1, "Masculino")]:
        res = pesos(df[df["gender"] == g])
        if res is not None and not res.empty:
            res["Género"] = gname
            frames.append(res[["Género", "Atributo", "Valor (%)"]])

    if not frames:
        return None

    out = pd.concat(frames, ignore_index=True)
    out["Métrica"] = "Pesos en matches (%)"
    return out[["Género", "Atributo", "Valor (%)", "Métrica"]]


# --- construir dataset unificado ---
decl_p = declared_percent_by_gender()
weight_p = weight_percent_by_gender()

if (decl_p is None) and (weight_p is None):
    st.info("No hay columnas suficientes para generar el gráfico combinado.")
else:
    parts = []
    if decl_p is not None and len(decl_p):
        parts.append(decl_p)
    if weight_p is not None and len(weight_p):
        parts.append(weight_p)

    if not parts:
        st.info("No hay datos para mostrar en el gráfico combinado.")
    else:
        combo = pd.concat(parts, ignore_index=True)

        # garantir tipos e remover NaNs
        combo["Valor (%)"] = pd.to_numeric(combo["Valor (%)"], errors="coerce")
        combo = combo.dropna(subset=["Valor (%)", "Atributo", "Género", "Métrica"])

        # ordenar atributos só pelos que existem no conjunto corrente
        present_attrs = combo["Atributo"].unique().tolist()
        order_now = [NICE[c] for c in RATE_COLS if NICE.get(c) in present_attrs]
        if not order_now:
            order_now = present_attrs
        combo["Atributo"] = pd.Categorical(combo["Atributo"], categories=order_now, ordered=True)

        # Rádio com opções realmente disponíveis
        metric_options = combo["Métrica"].dropna().unique().tolist()
        metric_opt = st.radio(
            "¿Qué quieres comparar?",
            options=metric_options,
            horizontal=True,
            index=0 if metric_options else None
        )

        show = combo[combo["Métrica"] == metric_opt].copy()

        if show.empty:
            st.info("No hay datos para la métrica seleccionada.")
        else:
            # valores negativos para Mujeres, positivos para Hombres
            show["Valor_signed"] = np.where(
                show["Género"] == "Femenino",
                -show["Valor (%)"],
                show["Valor (%)"]
            )

            show = show.dropna(subset=["Valor_signed"])

            # domínio simétrico (deixa o 0 no meio)
            maxabs = float(np.nanmax(np.abs(show["Valor_signed"]))) if not show.empty else 0.0
            dom = [-maxabs * 1.1, maxabs * 1.1] if maxabs > 0 else [-1, 1]

            base = alt.Chart(show).encode(
                y=alt.Y("Atributo:N", sort=list(order_now), title=None)
            )

            # camada esquerda (Mulheres, valores negativos)
            left = (
                base.transform_filter(alt.datum.Género == "Femenino")
                .mark_bar(color=WOMEN_COLOR)
                .encode(
                    x=alt.X("Valor_signed:Q",
                            title="Porcentaje",
                            scale=alt.Scale(domain=dom)),
                    tooltip=[
                        alt.Tooltip("Género:N"),
                        alt.Tooltip("Atributo:N"),
                        alt.Tooltip("Valor (%):Q", format=".1f"),
                    ]
                )
            )

            # camada direita (Homens, valores positivos)
            right = (
                base.transform_filter(alt.datum.Género == "Masculino")
                .mark_bar(color=MEN_COLOR)
                .encode(
                    x=alt.X("Valor_signed:Q",
                            scale=alt.Scale(domain=dom)),
                    tooltip=[
                        alt.Tooltip("Género:N"),
                        alt.Tooltip("Atributo:N"),
                        alt.Tooltip("Valor (%):Q", format=".1f"),
                    ]
                )
            )

            # linha central (x=0)
            rule0 = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")

            chart = (left + right + rule0).resolve_scale(x="shared").properties(height=360)

            st.altair_chart(chart, use_container_width=True)
            


# ----------------- FOOTER -----------------
st.caption("Hecho con 💖 y Altair • Estética consistente • Datos en español • Sin barra lateral")
