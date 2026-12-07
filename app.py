"""Dashboard: ¿Con qué se produce la electricidad del mundo?
Global Power Plant Database (WRI) – Tarea 4, Programación para el análisis de datos (UNAD).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Plantas de energía del mundo", page_icon="⚡", layout="wide")
sns.set_theme(style="whitegrid")

TRADUCCION = {"Solar": "Solar", "Hydro": "Hidráulica", "Wind": "Eólica", "Gas": "Gas", "Coal": "Carbón",
              "Oil": "Petróleo", "Biomass": "Biomasa", "Waste": "Residuos", "Nuclear": "Nuclear",
              "Geothermal": "Geotérmica", "Storage": "Almacenamiento", "Other": "Otros",
              "Cogeneration": "Cogeneración", "Petcoke": "Coque de petróleo", "Wave and Tidal": "Mareomotriz"}
RENOVABLES = ["Solar", "Hidráulica", "Eólica", "Geotérmica", "Biomasa", "Mareomotriz"]


@st.cache_data
def leer_hallazgos():
    """Lee la narrativa una sola vez."""
    with open("hallazgos.md", encoding="utf-8") as f:
        return f.read()


@st.cache_data
def datos_hallazgos(df):
    """Calcula una sola vez los resúmenes de la pestaña Hallazgos (no dependen de los filtros)."""
    part = (df.groupby("combustible")["capacity_mw"].sum().sort_values(ascending=False)
            / df["capacity_mw"].sum() * 100).head(8)
    comp = pd.DataFrame({
        "Número de plantas": df["tipo"].value_counts(normalize=True) * 100,
        "Capacidad instalada": df.groupby("tipo")["capacity_mw"].sum() / df["capacity_mw"].sum() * 100,
    }).T[["Renovable", "No renovable"]]
    return part, comp


@st.cache_data
def cargar_datos():
    """Lee el CSV una sola vez y lo deja listo para el dashboard."""
    df = pd.read_csv("global_power_plant_database.csv", low_memory=False,
                     usecols=["country_long", "name", "primary_fuel", "capacity_mw",
                              "commissioning_year", "latitude", "longitude",
                              "estimated_generation_gwh_2017"])
    df["combustible"] = df["primary_fuel"].map(TRADUCCION)
    df["tipo"] = np.where(df["combustible"].isin(RENOVABLES), "Renovable", "No renovable")
    return df


df = cargar_datos()

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.header("🔎 Filtros")
    combustibles = sorted(df["combustible"].unique())
    sel_comb = st.multiselect("Tipo de combustible", combustibles, default=combustibles)
    paises = ["Todos los países"] + sorted(df["country_long"].unique())
    sel_pais = st.selectbox("País", paises)
    escalones = [1, 5, 10, 50, 100, 500, 1000, 5000, 22500]
    cap_min, cap_max = st.select_slider("Tamaño de la planta (MW)", options=escalones, value=(1, 22500))
    st.caption("MW = megavatios, la potencia máxima que puede entregar una planta. "
               "1 GW (gigavatio) = 1.000 MW, aproximadamente lo que consume una ciudad mediana.")

filtro = df["combustible"].isin(sel_comb) & df["capacity_mw"].between(cap_min, cap_max)
if sel_pais != "Todos los países":
    filtro &= df["country_long"] == sel_pais
dff = df[filtro]

# ------------------------------------------------------------------ ENCABEZADO
st.title("⚡ ¿Con qué se produce la electricidad del mundo?")
st.markdown("Dashboard del análisis exploratorio de la **Global Power Plant Database** del World Resources "
            "Institute: casi 35.000 plantas de generación eléctrica de 167 países.")

if dff.empty:
    st.warning("No hay plantas con esos filtros. Prueba ampliando la selección.")
    st.stop()

tab_exp, tab_vis, tab_val, tab_hal = st.tabs(
    ["📋 Exploración de datos", "📊 Visualizaciones", "✅ Validación estadística", "💡 Hallazgos"])

# ------------------------------------------------------------------ EXPLORACIÓN
with tab_exp:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Plantas", f"{len(dff):,}".replace(",", "."))
    c2.metric("Capacidad total", f"{dff['capacity_mw'].sum() / 1000:,.0f} GW".replace(",", "."))
    c3.metric("Tamaño promedio", f"{dff['capacity_mw'].mean():,.1f} MW")
    c4.metric("Desviación estándar", f"{dff['capacity_mw'].std():,.1f} MW")
    st.caption("El tamaño promedio se ve muy influido por unas pocas plantas gigantes; "
               f"la mitad de las plantas filtradas mide menos de {dff['capacity_mw'].median():,.1f} MW.")
    tabla = dff[["name", "country_long", "combustible", "capacity_mw", "commissioning_year"]].rename(
        columns={"name": "Planta", "country_long": "País", "combustible": "Combustible",
                 "capacity_mw": "Capacidad (MW)", "commissioning_year": "Año de operación"})
    tabla["Año de operación"] = tabla["Año de operación"].round().astype("Int64").astype(str).replace("<NA>", "No registrado")
    st.dataframe(tabla, width="stretch", hide_index=True, height=380,
                 column_config={"Capacidad (MW)": st.column_config.NumberColumn(format="%.1f")})
    # S9: descarga de los datos filtrados
    st.download_button("⬇️ Descargar datos filtrados (CSV)", tabla.to_csv(index=False).encode("utf-8"),
                       file_name="plantas_filtradas.csv", mime="text/csv")

# ------------------------------------------------------------------ VISUALIZACIONES
with tab_vis:
    col_a, col_b = st.columns(2)
    with col_a:
        frec = dff["combustible"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=frec.values, y=frec.index, hue=frec.index, palette="viridis", legend=False, ax=ax)
        ax.set_title("Número de plantas por combustible")
        ax.set_xlabel("Número de plantas")
        ax.set_ylabel("")
        st.pyplot(fig, clear_figure=True)
    with col_b:
        orden = dff.groupby("combustible")["capacity_mw"].median().sort_values(ascending=False).index
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(data=dff, y="combustible", x="capacity_mw", order=orden, hue="combustible",
                    palette="Set3", legend=False, fliersize=1.5, ax=ax)
        ax.set_xscale("log")
        ax.set_title("Tamaño de las plantas por combustible")
        ax.set_xlabel("Capacidad (MW, escala logarítmica)")
        ax.set_ylabel("")
        st.pyplot(fig, clear_figure=True)

    t = dff.dropna(subset=["commissioning_year"])
    t = t[t["commissioning_year"].between(1980, 2020)]
    if not t.empty:
        top = t.groupby("combustible")["capacity_mw"].sum().nlargest(5).index
        linea = (t[t["combustible"].isin(top)]
                 .groupby([t["commissioning_year"].astype(int), "combustible"])["capacity_mw"]
                 .sum().div(1000).reset_index())
        fig, ax = plt.subplots(figsize=(12, 4.5))
        sns.lineplot(data=linea, x="commissioning_year", y="capacity_mw", hue="combustible", marker="o", ax=ax)
        ax.set_title("Capacidad nueva que entró en operación cada año (1980–2020)")
        ax.set_xlabel("Año")
        ax.set_ylabel("Capacidad nueva (GW)")
        ax.legend(title="Combustible")
        st.pyplot(fig, clear_figure=True)
        st.caption(f"Solo {t.shape[0]:,} de las {len(dff):,} plantas filtradas tienen año de operación registrado."
                   .replace(",", "."))

# ------------------------------------------------------------------ VALIDACIÓN ESTADÍSTICA
with tab_val:
    st.subheader("¿Las plantas de carbón son realmente más grandes que las de gas?")
    carbon = dff.loc[dff["combustible"] == "Carbón", "capacity_mw"]
    gas = dff.loc[dff["combustible"] == "Gas", "capacity_mw"]
    if len(carbon) >= 2 and len(gas) >= 2:
        t_stat, p_val = stats.ttest_ind(carbon, gas, equal_var=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("Carbón – tamaño promedio", f"{carbon.mean():,.0f} MW", f"{len(carbon)} plantas", delta_color="off")
        c2.metric("Gas – tamaño promedio", f"{gas.mean():,.0f} MW", f"{len(gas)} plantas", delta_color="off")
        c3.metric("Probabilidad de que sea casualidad", "< 0,1 %" if p_val < 0.001 else f"{p_val * 100:.1f} %")
        if p_val < 0.05:
            st.success(f"Con estos filtros, las plantas de carbón son en promedio **{carbon.mean() / gas.mean():.1f} veces** "
                       "más grandes que las de gas, y la diferencia es demasiado grande para ser casualidad.")
        else:
            st.info("Con estos filtros no hay evidencia suficiente para decir que el tamaño sea distinto.")
        st.markdown("**¿Cómo se comprobó?** Se usó una prueba estadística (prueba t de Welch) que compara los dos "
                    "promedios y calcula qué tan probable es ver una diferencia así solo por azar. "
                    "Si esa probabilidad es menor al 5 %, se considera que la diferencia es real.")
        with st.expander("Detalle técnico"):
            st.write(f"t = {t_stat:.2f} | p-value = {p_val:.2e} | α = 0,05 | prueba t de Welch (varianzas distintas)")
    else:
        st.info("Para hacer la comparación, los filtros deben incluir plantas de carbón y de gas.")

# ------------------------------------------------------------------ HALLAZGOS
with tab_hal:
    st.markdown(leer_hallazgos())
    st.info("Nota: los gráficos de esta sección muestran **todo el mundo** y no cambian con los filtros, "
            "porque resumen las conclusiones generales del análisis.")
    part, comp = datos_hallazgos(df)
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.barplot(x=part.values, y=part.index, hue=part.index, palette="rocket", legend=False, ax=ax)
        ax.set_title("¿De dónde sale la capacidad eléctrica del mundo?")
        ax.set_xlabel("% de toda la capacidad instalada")
        ax.set_ylabel("")
        st.pyplot(fig, clear_figure=True)
    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        comp.plot(kind="barh", stacked=True, color=["#2a9d8f", "#6c757d"], ax=ax)
        ax.set_title("Las renovables son muchas plantas, pero pequeñas")
        ax.set_xlabel("% del total")
        ax.set_ylabel("")
        ax.legend(title="", loc="lower right")
        st.pyplot(fig, clear_figure=True)

st.divider()
st.caption("Fuente: World Resources Institute (2021), Global Power Plant Database v1.3.0. "
           "Elaborado por Cristian Olarte – Programación para el análisis de datos, UNAD, 2026.")

