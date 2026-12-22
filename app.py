"""Altiplano Pronostica: ARMA vs ARIMA. Ejecutar: streamlit run app.py"""
import streamlit as st
import plotly.graph_objects as go
from motor import *
import informe

st.set_page_config(page_title="Altiplano Pronostica", page_icon="🌄", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=Figtree:wght@400;600&display=swap');
.stApp{background:#F2F3FA;color:#1A1D33;font-family:'Figtree',sans-serif}
h1,h2,h3{font-family:'Bricolage Grotesque',sans-serif;color:#1F2A6B}
[data-testid="stSidebar"]{background:#fff}
.portada{background:#1F2A6B;color:#fff;border-radius:24px 24px 0 0;padding:28px 32px}
.portada h1{color:#fff;margin:0;font-size:2.6rem}
.aguayo{height:16px;margin-bottom:20px;border-radius:0 0 24px 24px;background:repeating-linear-gradient(90deg,
#C2306E 0 34px,#F2B134 34px 48px,#00808A 48px 82px,#fff 82px 88px,#E4572E 88px 110px)}
.stButton button,.stDownloadButton button{border-radius:999px;font-weight:600;min-height:3rem;border:2px solid #1F2A6B}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"]{background:#A8235F;border-color:#A8235F;color:#fff}
[data-testid="stMetric"]{background:#fff;border-radius:20px;padding:16px;border-bottom:6px solid #F2B134}
.nota{background:#fff;border:2px dashed #00808A;border-radius:18px;padding:14px 20px;margin-bottom:22px}
</style><div class="portada"><h1>Altiplano Pronostica</h1>Ventas de la distribuidora, de Juliaca hacia los próximos meses</div>
<div class="aguayo"></div>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("pagina", "Inicio")
ss.setdefault("fuente", "original")
def poner(clave, valor):
    ss[clave] = valor
def restablecer():
    for k in ("p1", "q1", "p2", "d2", "q2", "h", "cte", "reg"):
        ss.pop(k, None)

paginas = {"Inicio": "🏠", "Datos": "🗂️", "ARMA": "🌊", "ARIMA": "⛰️", "Comparación": "⚖️",
           "Diagnóstico": "🩺", "Informe": "📕"}
for col, (nombre, icono) in zip(st.columns(len(paginas)), paginas.items()):
    col.button(f"{icono} {nombre}", on_click=poner, args=("pagina", nombre), width="stretch",
               type="primary" if ss.pagina == nombre else "secondary")
pag = ss.pagina

with st.sidebar:
    st.header("Tu base de datos")
    archivo = st.file_uploader("Excel o CSV (fecha, valor)", type=["csv", "xlsx"],
                               on_change=poner, args=("fuente", "archivo"))
    unidad = st.text_input("Unidad", "miles de S/")
    st.header("Parámetros")
    st.caption("ARMA")
    a, b = st.columns(2)
    p1 = a.number_input("p", 0, 5, 2, key="p1")
    q1 = b.number_input("q", 0, 5, 1, key="q1")
    st.caption("ARIMA")
    a, b, c = st.columns(3)
    p2 = a.number_input("p ", 0, 5, 1, key="p2")
    d2 = b.number_input("d", 1, 2, 1, key="d2")
    q2 = c.number_input("q ", 0, 5, 1, key="q2")

try:
    if ss.fuente in ("estacionaria", "raiz_unitaria"):
        serie = simular_serie(ss.fuente, 84, 2026)
    elif ss.fuente == "archivo" and archivo:
        archivo.seek(0)
        serie = leer_archivo(archivo)
    else:
        serie = leer_csv(RUTA_DATOS)
except ErrorDatos as exc:
    st.error(f"{exc} Quite el archivo para volver a la base original.")
    st.stop()

with st.sidebar:
    hmax = min(24, len(serie) // 4)
    h = st.slider("Horizonte h", 1, hmax, min(12, hmax), key="h")
    cte = st.checkbox("Constante / deriva", True, key="cte")
    reg = st.radio("Prueba ADF", ["c", "ct"], key="reg", horizontal=True,
                   format_func=lambda v: "Constante" if v == "c" else "Con tendencia")
    st.button("↺ Restablecer parámetros", on_click=restablecer, width="stretch")

try:
    comp = comparar_modelos(serie, p1, q1, p2, d2, q2, h, cte)
    adf = diagnostico_estacionariedad(serie, reg)
except Exception as exc:
    st.error(f"No se pudo estimar: {exc}. Pruebe otros órdenes.")
    st.stop()

nombres, tabla = list(comp["futuro"]), comp["tabla"]
hay = bool(estacionalidad(serie)[3])
dictamen = ("Hay señales de estacionalidad: conviene evaluar un SARIMA." if hay
            else "No hay evidencia clara de estacionalidad mensual.")
conclusion = interpretar(tabla, adf, h, unidad)
rec = re.findall(r"[Ss]e recomienda (ARI?MA\([\d,]+\))", conclusion)
ganador = rec[0] if rec else tabla.loc[tabla["RMSE validación"].idxmin(), "Modelo"]
idx = pd.date_range(serie.index[-1], periods=h + 1, freq=pd.infer_freq(serie.index) or "MS")[1:] \
    if isinstance(serie.index, pd.DatetimeIndex) else pd.RangeIndex(len(serie) + 1, len(serie) + h + 1)
resid = {}
for n, d in zip(nombres, (0, d2)):
    r = np.asarray(comp["resultados"][n].resid)[max(d, 1):]
    k = min(24, len(r) // 3)
    resid[n] = {"valores": r, "x": serie.index[max(d, 1):], "ACF": acf(r, nlags=k), "PACF": pacf(r, nlags=k)}
D = dict(serie=serie, unidad=unidad, h=h, nombres=nombres, tabla=tabla, adf=adf, val=comp["validacion"],
         val_pron=comp["val_pron"], resid=resid, ganador=ganador, conclusion=conclusion,
         fut={n: f.set_axis(idx) for n, f in comp["futuro"].items()}, dictamen=dictamen, estacional=hay)

def nota(texto):
    st.markdown(f'<div class="nota">{texto}</div>', unsafe_allow_html=True)

def dibujar(items, *claves):
    for titulo, trazas, banda, texto in items:
        if not titulo.startswith(claves):
            continue
        fig = go.Figure()
        if banda:
            x, lo, hi, _ = banda
            fig.add_scatter(x=x, y=hi, line_width=0, showlegend=False)
            fig.add_scatter(x=x, y=lo, line_width=0, fill="tonexty", fillcolor="rgba(242,177,52,.3)", name="IC 95 %")
        for x, y, nom, color, tipo in trazas:
            if tipo == "bar":
                fig.add_bar(x=x, y=y, name=nom, marker_color=color)
            else:
                fig.add_scatter(x=x, y=y, name=nom, mode="lines",
                                line=dict(color=color, width=3, dash="dash" if tipo == "dash" else "solid"))
        fig.update_layout(title=titulo, template="plotly_white", height=380, font_color="#1A1D33",
                          hovermode="x unified", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, theme=None, key=titulo)
        nota(texto)

def kpis(n):
    f = tabla.set_index("Modelo").loc[n]
    for col, (t, v) in zip(st.columns(4), [("Modelo", n),
            ("Venta promedio esperada", f"{D['fut'][n]['pronostico'].mean():,.1f}"),
            ("RMSE", f"{f['RMSE validación']:,.2f}"), ("MAPE", f"{f['MAPE validación (%)']:.1f} %")]):
        col.metric(t, v)

if pag == "Inicio":
    st.subheader(f"Recomendación: {ganador}")
    kpis(ganador)
    nota(conclusion + " " + dictamen)
    dibujar(informe.graficos(D, [ganador]), "Ventas", "Pronóstico")
elif pag == "Datos":
    for col, (texto, valor) in zip(st.columns(3), [("📦 Mis ventas originales", "original"),
            ("🎲 Simular serie estable", "estacionaria"), ("📈 Simular serie con tendencia", "raiz_unitaria")]):
        col.button(texto, on_click=poner, args=("fuente", valor), width="stretch")
    st.caption(f"{len(serie)} observaciones activas")
    dibujar(informe.graficos(D, []), "Ventas", "Cambio")
    st.dataframe(serie.rename("valor"), width="stretch")
elif pag in ("ARMA", "ARIMA"):
    i = int(pag == "ARIMA")
    n = nombres[i]
    kpis(n)
    st.latex(r"(1-\phi(B))(1-B)^dY_t=c+(1+\theta(B))\varepsilon_t" if i else
             r"Y_t=c+\sum_{i=1}^{p}\phi_iY_{t-i}+\varepsilon_t+\sum_{j=1}^{q}\theta_j\varepsilon_{t-j}")
    dibujar(informe.graficos(D, [n]), "Pronóstico", "Validación")
    st.dataframe(tabla_parametros(comp["resultados"][n]), width="stretch")
    a, b = st.columns(2)
    a.download_button("⬇️ Pronóstico en CSV", D["fut"][n].to_csv(), f"pronostico_{pag.lower()}.csv", width="stretch")
    if b.button("🔎 Buscar mejores p y q", width="stretch"):
        st.dataframe(buscar_orden(serie, d2 if i else 0, con_constante=cte).head(5), hide_index=True)
elif pag == "Comparación":
    for n in nombres:
        if n == ganador:
            st.subheader(f"🏆 {n}, recomendado")
        else:
            st.subheader(n)
        kpis(n)
    st.dataframe(tabla, hide_index=True, width="stretch")
    nota(conclusion)
    dibujar(informe.graficos(D, nombres), "Pronóstico", "Validación")
elif pag == "Diagnóstico":
    f = informe.diagnostico(D)
    st.dataframe(pd.DataFrame(f[1:], columns=f[0]), hide_index=True, width="stretch")
    st.dataframe(adf, hide_index=True, width="stretch")
    elegido = st.segmented_control("Modelo", nombres, default=ganador) or ganador
    items = informe.graficos(D, [elegido])
    for tab, claves in zip(st.tabs(["Residuos", "Distribución", "ACF y PACF", "Estacionalidad"]),
                           [("Residuos",), ("Distribución",), ("ACF", "PACF"), ("Cambio",)]):
        with tab:
            dibujar(items, *claves)
else:
    st.subheader("Informe gerencial")
    nota("Incluye resumen, comparación, diagnóstico, ecuaciones, pronóstico y todos los gráficos interpretados.")
    st.download_button("📕 Exportar PDF Completo", informe.crear_pdf(D), "informe_gerencial.pdf",
                       "application/pdf", type="primary", width="stretch")
    st.download_button("📝 Resumen en texto", conclusion.replace("**", "") + " " + dictamen,
                       "resumen.txt", width="stretch")
