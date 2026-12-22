"""Gráficos, interpretaciones dinámicas, diagnóstico e informe PDF."""
import io, re
from datetime import date
from html import escape
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from scipy.stats import jarque_bera
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, KeepTogether

NAVY, TEAL, CORAL, GRIS = "#1F2A6B", "#00808A", "#C2306E", "#7A7F99"

def graficos(D, nombres):
    """Lista de (título, trazas, banda, interpretación). Traza = (x, y, nombre, color, tipo)."""
    s, u, h = D["serie"], D["unidad"], D["h"]
    col = dict(zip(D["nombres"], (TEAL, CORAL)))
    x, n12 = s.index, min(12, len(s) // 2)
    ini, fin = s.iloc[:n12].mean(), s.iloc[-n12:].mean()
    out = [("Ventas históricas", [(x, s.values, "Ventas", NAVY, "line")], None,
            f"El promedio de los últimos {n12} períodos ({fin:,.1f} {u}) es {abs(fin/ini-1):.1%} "
            f"{'mayor' if fin >= ini else 'menor'} que el de los primeros {n12} ({ini:,.1f}). "
            f"El mínimo fue {s.min():,.1f} y el máximo {s.max():,.1f}.")]
    for n in nombres:
        f, c, val, res = D["fut"][n], col[n], D["val"], D["resid"][n]
        xf, p = f.index, f["pronostico"]
        ancho = f["ls_95"] - f["li_95"]
        out.append((f"Pronóstico {n} con banda del 95 %",
            [(x, s.values, "Ventas", NAVY, "line"), (xf, p.values, n, c, "line")],
            (xf, f["li_95"].values, f["ls_95"].values, c),
            f"{n} proyecta un promedio de {p.mean():,.1f} {u} en {h} períodos y termina en {p.iloc[-1]:,.1f}. "
            f"El intervalo final va de {f['li_95'].iloc[-1]:,.1f} a {f['ls_95'].iloc[-1]:,.1f}; "
            f"su amplitud pasa de {ancho.iloc[0]:,.1f} a {ancho.iloc[-1]:,.1f}, "
            "por lo que conviene planificar con escenarios, sobre todo en los meses lejanos."))
        real, pr = val.values, D["val_pron"][n]
        sesgo = float(np.mean(real - pr))
        out.append((f"Validación {n}: real frente a pronóstico",
            [(val.index, real, "Real", NAVY, "line"), (val.index, pr, n, c, "dash")], None,
            f"El error porcentual medio es {np.mean(np.abs((real-pr)/real)):.1%}. En promedio el modelo "
            f"{'subestimó' if sesgo > 0 else 'sobrestimó'} las ventas en {abs(sesgo):,.1f} {u}."))
        r = res["valores"]
        lim = 1.96 / np.sqrt(len(r))
        atip = int(np.sum(np.abs(r - r.mean()) > 2 * r.std()))
        out.append((f"Residuos en el tiempo, {n}", [(res["x"], r, "Residuo", c, "line")], None,
            f"Media de {r.mean():,.2f} y desviación de {r.std():,.2f} {u}. Hay {atip} residuos a más de "
            f"2 desviaciones{': revise qué pasó en esas fechas.' if atip else '.'}"))
        frec, bordes = np.histogram(r, bins=12)
        pj = float(jarque_bera(r).pvalue)
        out.append((f"Distribución de residuos, {n}",
            [((bordes[:-1] + bordes[1:]) / 2, frec, "Frecuencia", c, "bar")], None,
            f"Jarque-Bera p = {pj:.3f}: " + ("compatible con normalidad." if pj >= .05 else
            "se aleja de la normalidad, así que la banda del 95 % es solo aproximada.")))
        for clave in ("ACF", "PACF"):
            v = res[clave][1:]
            k = np.arange(1, len(v) + 1)
            fuera = [int(i) for i in k[np.abs(v) > lim]]
            out.append((f"{clave} de residuos, {n}",
                [(k, v, clave, c, "bar"), (k, [lim]*len(k), "+ límite", GRIS, "dash"),
                 (k, [-lim]*len(k), "- límite", GRIS, "dash")], None,
                (f"Superan el límite (±{lim:.2f}) los rezagos {fuera}: queda información sin modelar; "
                 "pruebe otros p y q." if fuera else
                 f"Ningún rezago supera ±{lim:.2f}: no se observa estructura pendiente.")))
    if isinstance(x, pd.DatetimeIndex):
        d = s.diff().dropna()
        m = d.groupby(d.index.month).mean()
        mes = "Ene Feb Mar Abr May Jun Jul Ago Set Oct Nov Dic".split()
        et = [mes[i-1] for i in m.index]
        out.append(("Cambio promedio por mes", [(et, m.values, "Cambio", NAVY, "bar")], None,
            f"La mayor subida media ocurre en {mes[m.idxmax()-1]} ({m.max():+,.1f} {u}) y la mayor caída "
            f"o menor alza en {mes[m.idxmin()-1]} ({m.min():+,.1f}). {D['dictamen']}"))
    return out

def diagnostico(D):
    filas = [["Aspecto", "Resultado", "Qué hacer"]]
    ok = D["adf"].iloc[0]["Valor p"] < .05
    filas.append(["Estacionariedad", "Estable en niveles" if ok else "No estable en niveles",
                  "ARMA es admisible" if ok else "Preferir ARIMA (diferenciar)"])
    for _, f in D["tabla"].iterrows():
        n, p, m = f["Modelo"], f["Ljung-Box (valor p)"], f["MAPE validación (%)"]
        filas.append([f"Residuos {n}", f"Ljung-Box p = {p:.3f}",
                      "Sin autocorrelación relevante" if p >= .05 else "Cambiar p o q"])
        filas.append([f"Precisión {n}", f"MAPE = {m:.1f} %",
                      "Alta" if m < 5 else "Aceptable" if m < 10 else "Baja: usar con cautela"])
    filas.append(["Estacionalidad", "Detectada" if D["estacional"] else "No detectada",
                  "Evaluar SARIMA" if D["estacional"] else "No se requiere SARIMA"])
    return filas

def figura_pdf(trazas, banda):
    fig = Figure(figsize=(7, 2.6), dpi=150)
    ax = fig.subplots()
    for x, y, nom, c, tipo in trazas:
        if tipo == "bar":
            ancho = 0.8 * (x[1] - x[0]) if np.issubdtype(np.asarray(x).dtype, np.floating) else 0.8
            ax.bar(x, y, width=ancho, color=c, label=nom)
        else:
            ax.plot(x, y, color=c, label=nom, ls="--" if tipo == "dash" else "-")
    if banda:
        ax.fill_between(*banda[:3], color=banda[3], alpha=.2, label="IC 95 %")
    ax.grid(alpha=.25); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
    return imagen(fig)

def imagen(fig, ancho=500):
    b = io.BytesIO()
    fig.savefig(b, format="png", bbox_inches="tight")
    w, h = fig.get_size_inches()
    b.seek(0)
    return Image(b, width=ancho, height=ancho * h / w)

def crear_pdf(D):
    ruta = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdfmetrics.registerFont(TTFont("DV", str(ruta / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVB", str(ruta / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
    st = getSampleStyleSheet()
    for k in ("Title", "Heading2", "BodyText"):
        st[k].fontName = "DV" if k == "BodyText" else "DVB"
        st[k].textColor = colors.HexColor(NAVY)
    P = lambda t, k="BodyText": Paragraph(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(str(t))), st[k])
    def tabla(filas, anchos):
        return Table([[P(c) for c in f] for f in filas], colWidths=anchos, repeatRows=1,
                     style=[("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#C5CDD9")),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE5F0")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP")])
    g = D["ganador"]
    f = D["fut"][g]
    cols = ["Modelo", "RMSE validación", "MAE validación", "MAPE validación (%)", "AIC"]
    comp = [["Modelo", "RMSE", "MAE", "MAPE %", "AIC"]] + [
        [r[0]] + [f"{v:,.2f}" for v in r[1:]] for r in D["tabla"][cols].values]
    eq = Figure(figsize=(7, 1.3), dpi=150)
    eq.text(0, .72, r"ARMA(p,q): $Y_t=c+\sum_{i=1}^{p}\phi_i Y_{t-i}+\varepsilon_t+\sum_{j=1}^{q}\theta_j\varepsilon_{t-j}$", fontsize=11)
    eq.text(0, .15, r"ARIMA(p,d,q): $\phi(B)(1-B)^d Y_t=c+\theta(B)\varepsilon_t$", fontsize=11)
    fechas = [x.strftime("%Y-%m") if hasattr(x, "strftime") else str(x) for x in f.index]
    doc = [P("Informe gerencial de pronóstico de ventas", "Title"),
           P(f"Distribuidora Altiplano S.A.C. Emitido el {date.today():%d/%m/%Y}. Unidad: {D['unidad']}."),
           P("Resumen ejecutivo", "Heading2"),
           P(f"Modelo recomendado: **{g}**. Ventas promedio esperadas: **{f['pronostico'].mean():,.1f}** "
             f"{D['unidad']} por período en los próximos {D['h']}."),
           P(D["conclusion"]), P("Comparación de modelos", "Heading2"), tabla(comp, [150, 85, 85, 85, 85]),
           P("Diagnóstico", "Heading2"), tabla(diagnostico(D), [140, 170, 180]),
           P("Ecuaciones", "Heading2"), imagen(eq), P(f"Pronóstico de {g}", "Heading2"),
           tabla([["Período", "Pronóstico", "Límite inferior", "Límite superior"]] +
                 [[a] + [f"{v:,.1f}" for v in r] for a, r in zip(fechas, f.values)], [120]*4),
           P("Gráficos e interpretación", "Heading2")]
    for titulo, trazas, banda, texto in graficos(D, D["nombres"]):
        doc.append(KeepTogether([P(titulo, "Heading2"), figura_pdf(trazas, banda), P(texto)]))
    b = io.BytesIO()
    SimpleDocTemplate(b, leftMargin=45, rightMargin=45).build(doc)
    return b.getvalue()
