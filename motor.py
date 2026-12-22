"""
Simulador ARMA vs ARIMA  -  Métodos Cuantitativos para los Negocios (CON314), UNAP 2026-II

Herramienta web en Streamlit que:
  1. recibe una serie (CSV con columnas 'fecha' y 'valor') o simula una,
  2. aplica la prueba de Dickey-Fuller aumentada al nivel y a la primera diferencia,
  3. estima un ARMA(p, q) (d = 0) y un ARIMA(p, d, q) (d >= 1),
  4. los compara con un criterio común: el error de pronóstico (RMSE) sobre los
     últimos h datos reservados para validación, más la prueba de Ljung-Box,
  5. reajusta con toda la serie y pronostica h períodos con IC del 95 %,
  6. redacta una interpretación en lenguaje gerencial.

Ejecutar:  streamlit run app.py
"""

import io
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")  # statsmodels avisa por frecuencia/convergencia

N_MINIMO = 50  # requisito del trabajo: al menos 50 observaciones
RUTA_DATOS = Path(__file__).resolve().parent / "datos.csv"  # funciona desde cualquier carpeta


# ---------------------------------------------------------------------------
# 1. Datos: lectura, validación y simulación
# ---------------------------------------------------------------------------
class ErrorDatos(ValueError):
    """Error de validación con un mensaje claro para el usuario."""


def leer_csv(archivo) -> pd.Series:
    """Lee un CSV con columnas 'fecha' y 'valor' y devuelve una serie validada.

    Acepta separador coma o punto y coma (Excel en español), decimales con punto o coma,
    archivos guardados en UTF-8 o ANSI y fechas AAAA-MM-DD o DD/MM/AAAA.
    """
    try:
        crudo = archivo.read() if hasattr(archivo, "read") else Path(archivo).read_bytes()
    except FileNotFoundError:
        raise ErrorDatos("No se encontró el archivo datos.csv junto a app.py.")
    if not crudo.strip():
        raise ErrorDatos("El archivo está vacío.")
    texto = None
    for codif in ("utf-8-sig", "latin-1"):
        try:
            texto = crudo.decode(codif)
            break
        except UnicodeDecodeError:
            continue
    primera = texto.splitlines()[0]
    sep = ";" if primera.count(";") > primera.count(",") else ","
    try:
        df = pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, skip_blank_lines=True)
    except Exception as exc:
        raise ErrorDatos(f"No se pudo leer el archivo CSV ({exc}).") from exc

    df.columns = [str(c).strip().strip("\ufeff").lower() for c in df.columns]
    if "valor" not in df.columns:
        raise ErrorDatos("El CSV debe tener una columna llamada 'valor' (y, de preferencia, 'fecha'). "
                         f"Columnas encontradas: {list(df.columns)}.")
    df = df.dropna(how="all")

    txt = df["valor"].astype(str).str.strip().str.replace(" ", "", regex=False)
    if sep == ";":  # Excel en español: 1.234,56 -> 1234.56
        txt = txt.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        txt = txt.str.replace(",", ".", regex=False)
    valores = pd.to_numeric(txt, errors="coerce")
    if valores.isna().any():
        filas = (np.where(valores.isna())[0] + 2)[:5].tolist()  # +2: encabezado y base 1
        raise ErrorDatos(f"La columna 'valor' tiene datos vacíos o no numéricos (filas {filas}).")

    if "fecha" in df.columns:
        f = df["fecha"].astype(str).str.strip()
        iso = f.str.match(r"^\d{4}-\d{1,2}(-\d{1,2})?$")
        fechas = pd.to_datetime(f, errors="coerce", format="mixed", dayfirst=not iso.all())
        if fechas.isna().any():
            filas = (np.where(fechas.isna())[0] + 2)[:5].tolist()
            raise ErrorDatos(f"La columna 'fecha' tiene valores que no son fechas (filas {filas}). "
                             "Use el formato AAAA-MM-DD, por ejemplo 2019-01-01.")
        if fechas.duplicated().any():
            raise ErrorDatos("Hay fechas repetidas en la columna 'fecha'.")
        orden = np.argsort(fechas.values)
        indice = pd.DatetimeIndex(fechas.values[orden])
        valores = valores.iloc[orden]
    else:
        indice = pd.RangeIndex(1, len(valores) + 1)

    serie = pd.Series(valores.values, index=indice, name="valor")
    validar_serie(serie)
    return serie


def validar_serie(serie: pd.Series) -> None:
    """Rechaza series demasiado cortas o constantes."""
    if len(serie) < N_MINIMO:
        raise ErrorDatos(
            f"La serie tiene {len(serie)} observaciones; se requieren al menos {N_MINIMO}. "
            "Agregue más períodos (por ejemplo, más meses de historia)."
        )
    if np.isclose(serie.std(), 0):
        raise ErrorDatos("La serie es constante: no hay variación que modelar.")


def simular_serie(tipo: str, n: int, semilla: int) -> pd.Series:
    """Simula una serie mensual de ventas (miles de S/).

    tipo = 'estacionaria'  -> ARMA(1,1) alrededor de una media fija (revierte a la media).
    tipo = 'raiz_unitaria' -> ARIMA(1,1,1) con deriva (los shocks son permanentes).
    """
    rng = np.random.default_rng(semilla)
    e = rng.normal(0, 4, n + 100)
    x = np.zeros(n + 100)
    for t in range(1, n + 100):
        x[t] = 0.6 * x[t - 1] + e[t] + 0.3 * e[t - 1]
    x = x[100:]
    if tipo == "estacionaria":
        y = 200 + x
    else:
        y = 180 + np.cumsum(1.5 + 0.5 * x)
    fechas = pd.date_range("2019-01-01", periods=n, freq="MS")
    return pd.Series(np.round(y, 2), index=fechas, name="valor")


# ---------------------------------------------------------------------------
# 2. Diagnóstico de estacionariedad
# ---------------------------------------------------------------------------
def prueba_adf(serie: pd.Series, regresion: str = "c") -> dict:
    """Dickey-Fuller aumentada. H0: la serie tiene raíz unitaria (no estacionaria)."""
    est, p, rezagos, nobs, criticos, _ = adfuller(serie.dropna(), regression=regresion, autolag="AIC")
    return {
        "estadistico": est,
        "p_valor": p,
        "rezagos": rezagos,
        "nobs": nobs,
        "critico_5": criticos["5%"],
        "estacionaria": p < 0.05,
    }


def diagnostico_estacionariedad(serie: pd.Series, regresion: str = "c") -> pd.DataFrame:
    """ADF al nivel y a la primera diferencia."""
    filas = []
    for nombre, datos in [("Nivel (Y_t)", serie), ("Primera diferencia (ΔY_t)", serie.diff().dropna())]:
        r = prueba_adf(datos, regresion)
        filas.append({
            "Serie": nombre,
            "Estadístico ADF": r["estadistico"],
            "Valor crítico 5 %": r["critico_5"],
            "Valor p": r["p_valor"],
            "Rezagos": r["rezagos"],
            "Conclusión (α = 5 %)": "Estacionaria (se rechaza raíz unitaria)" if r["estacionaria"]
            else "No estacionaria (no se rechaza raíz unitaria)",
        })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 3. Estimación de modelos
# ---------------------------------------------------------------------------
def tendencia_para(d: int, con_constante: bool) -> str:
    """Término determinístico coherente con d.

    d = 0 -> 'c'  : constante = media del proceso (ARMA).
    d = 1 -> 't'  : en statsmodels equivale a una DERIVA (constante en ΔY_t).
    d = 2 -> 'n'  : no se incluye término (una constante en Δ²Y_t implicaría tendencia cuadrática).
    """
    if not con_constante:
        return "n"
    return {0: "c", 1: "t"}.get(d, "n")


def ajustar(serie: pd.Series, p: int, d: int, q: int, con_constante: bool = True):
    """Estima un ARIMA(p,d,q) por máxima verosimilitud (statsmodels)."""
    y = pd.Series(serie.values)  # índice entero: evita avisos de frecuencia
    modelo = ARIMA(y, order=(p, d, q), trend=tendencia_para(d, con_constante))
    return modelo.fit()


def rmse(real, pronostico) -> float:
    return float(np.sqrt(np.mean((np.asarray(real) - np.asarray(pronostico)) ** 2)))


def mae(real, pronostico) -> float:
    return float(np.mean(np.abs(np.asarray(real) - np.asarray(pronostico))))


def mape(real, pronostico) -> float:
    real = np.asarray(real)
    return float(np.mean(np.abs((real - np.asarray(pronostico)) / real)) * 100)


def ljung_box(resultado, d: int, rezagos: int = 12) -> float:
    """Valor p de Ljung-Box sobre los residuos (se omiten los d primeros, que no son informativos)."""
    resid = pd.Series(resultado.resid).iloc[max(d, 1):]
    rezagos = int(min(rezagos, len(resid) // 5))
    gl = resultado.model.k_ar_params + resultado.model.k_ma_params
    tabla = acorr_ljungbox(resid, lags=[rezagos], model_df=gl if rezagos > gl else 0)
    return float(tabla["lb_pvalue"].iloc[0])


def comparar_modelos(serie: pd.Series, p_arma: int, q_arma: int, p_arima: int, d_arima: int,
                     q_arima: int, h: int, con_constante: bool = True) -> dict:
    """Validación fuera de muestra + reajuste con toda la serie y pronóstico."""
    if d_arima < 1:
        raise ErrorDatos("El modelo ARIMA debe tener d ≥ 1 (si d = 0, sería un ARMA).")
    if not 1 <= h <= len(serie) // 4:
        raise ErrorDatos(f"El horizonte h debe estar entre 1 y {len(serie) // 4} (25 % de la serie).")

    entrenamiento, validacion = serie.iloc[:-h], serie.iloc[-h:]
    specs = {
        f"ARMA({p_arma},{q_arma})": (p_arma, 0, q_arma),
        f"ARIMA({p_arima},{d_arima},{q_arima})": (p_arima, d_arima, q_arima),
    }

    filas, val_pron, fut, ajustados, resultados = [], {}, {}, {}, {}
    for nombre, (p, d, q) in specs.items():
        # (a) Validación: se estima SIN los últimos h datos y se pronostican esos h datos
        res_ent = ajustar(entrenamiento, p, d, q, con_constante)
        pr = res_ent.get_forecast(h).predicted_mean.values
        val_pron[nombre] = pr

        # (b) Reajuste con toda la serie y pronóstico futuro con IC 95 %
        res = ajustar(serie, p, d, q, con_constante)
        f = res.get_forecast(h)
        ic = f.conf_int(alpha=0.05).values
        fut[nombre] = pd.DataFrame({"pronostico": f.predicted_mean.values,
                                    "li_95": ic[:, 0], "ls_95": ic[:, 1]})
        aj = pd.Series(res.fittedvalues.values, index=serie.index)
        aj.iloc[:max(d, 1)] = np.nan  # los primeros valores ajustados no son informativos
        ajustados[nombre] = aj
        resultados[nombre] = res

        filas.append({
            "Modelo": nombre,
            "d": d,
            "Serie estimada": "Niveles (Y_t)" if d == 0 else ("ΔY_t" if d == 1 else f"Δ^{d} Y_t"),
            "RMSE validación": rmse(validacion, pr),
            "MAE validación": mae(validacion, pr),
            "MAPE validación (%)": mape(validacion, pr),
            "Ljung-Box (valor p)": ljung_box(res, d),
            "AIC": res.aic,
            "BIC": res.bic,
            "Raíz AR más cercana a 1": raiz_ar_minima(res),
        })

    tabla = pd.DataFrame(filas)
    return {"tabla": tabla, "validacion": validacion, "val_pron": val_pron,
            "futuro": fut, "ajustados": ajustados, "resultados": resultados,
            "entrenamiento": entrenamiento}


def raiz_ar_minima(res) -> float:
    """Módulo mínimo de las raíces del polinomio AR (≈1 indica casi raíz unitaria)."""
    raices = res.arroots
    return float(np.min(np.abs(raices))) if len(raices) else np.nan


def tabla_parametros(res) -> pd.DataFrame:
    """Coeficientes estimados con error estándar y valor p."""
    t = pd.DataFrame({"Coeficiente": res.params, "Error est.": res.bse,
                      "z": res.tvalues, "Valor p": res.pvalues})
    nombres = {"const": "constante (media)", "x1": "deriva (drift)", "sigma2": "σ² (varianza del error)"}
    t.index = [nombres.get(i, i) for i in t.index]
    return t


def buscar_orden(serie: pd.Series, d: int, max_p: int = 3, max_q: int = 3,
                 con_constante: bool = True) -> pd.DataFrame:
    """Rejilla de órdenes con d FIJO: aquí sí es válido comparar por AIC/BIC."""
    filas = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                r = ajustar(serie, p, d, q, con_constante)
                filas.append({"p": p, "q": q, "AIC": r.aic, "BIC": r.bic})
            except Exception:
                continue
    return pd.DataFrame(filas).sort_values("AIC").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Interpretación automática (lenguaje gerencial)
# ---------------------------------------------------------------------------
def interpretar(tabla: pd.DataFrame, adf: pd.DataFrame, h: int, unidad: str) -> str:
    arma, arima = tabla.iloc[0], tabla.iloc[1]
    nivel_estacionario = adf.iloc[0]["Valor p"] < 0.05
    dif_estacionaria = adf.iloc[1]["Valor p"] < 0.05

    if nivel_estacionario:
        diag = ("La prueba de Dickey-Fuller indica que la serie **ya es estable** en su nivel: "
                "tiende a regresar a un promedio, por lo que un ARMA es teóricamente adecuado.")
    elif dif_estacionaria:
        diag = ("La prueba de Dickey-Fuller indica que la serie **no es estable en su nivel** "
                "(tiene tendencia estocástica), pero sí lo es su variación mes a mes; por eso "
                "la teoría favorece un ARIMA con d = 1.")
    else:
        diag = ("Ni el nivel ni la primera diferencia resultan estables; conviene revisar d = 2, "
                "una transformación logarítmica o quiebres en los datos.")

    mejor, otro = (arma, arima) if arma["RMSE validación"] <= arima["RMSE validación"] else (arima, arma)
    mejora = (otro["RMSE validación"] - mejor["RMSE validación"]) / otro["RMSE validación"] * 100
    teorico = arma if nivel_estacionario else arima  # modelo que respalda la prueba ADF
    prueba = (f"Al probar los modelos con los últimos {h} períodos que no se usaron para estimarlos, "
              f"**{mejor['Modelo']}** se equivocó en promedio {mejor['RMSE validación']:,.2f} {unidad} "
              f"frente a {otro['RMSE validación']:,.2f} {unidad} del {otro['Modelo']} "
              f"(un error {mejora:.0f} % menor).")

    if mejora < 5:
        # Empate práctico: decide la teoría
        decision = (f"En los últimos {h} períodos de prueba, ambos modelos fallaron en magnitudes "
                    f"parecidas (diferencia de {mejora:.1f} % en el RMSE). Ante un empate práctico, "
                    f"**se recomienda {teorico['Modelo']}**, que es el que respalda la prueba de Dickey-Fuller.")
    elif mejor["Modelo"] == teorico["Modelo"]:
        # La validación y la prueba ADF coinciden: recomendación firme
        decision = prueba + (f" La validación coincide con la prueba de Dickey-Fuller: "
                             f"**se recomienda {mejor['Modelo']}** para planificar.")
    elif mejora >= 25 and h >= 12:
        # Conflicto, pero la ventaja en validación es amplia y con un tramo largo
        decision = prueba + (f" Aunque la prueba de Dickey-Fuller favorecía al {teorico['Modelo']}, la ventaja "
                             f"en validación es amplia: **se recomienda {mejor['Modelo']}**, con cautela, "
                             "y revisar el resultado con otro horizonte h.")
    else:
        # Conflicto con ventaja moderada o tramo corto: se prioriza el respaldo teórico
        decision = prueba + (f" Sin embargo, la prueba de Dickey-Fuller respalda al {teorico['Modelo']} y "
                             f"{'el tramo de prueba es corto' if h < 12 else 'la ventaja es moderada'}, por lo que el resultado "
                             f"puede deberse a lo ocurrido en esos meses. **Se recomienda {teorico['Modelo']}** y "
                             "confirmar con otro horizonte h.")

    resid = []
    for _, fila in tabla.iterrows():
        if fila["Ljung-Box (valor p)"] < 0.05:
            resid.append(f"los residuos del {fila['Modelo']} aún muestran patrones (Ljung-Box p < 0,05): "
                         "conviene probar otros órdenes p y q")
    resid_txt = ("Ambos modelos dejan residuos sin patrón (ruido blanco), lo que respalda su uso."
                 if not resid else "Cautela: " + "; ".join(resid) + ".")

    return " ".join([diag, decision, resid_txt,
                     "Recuerde: el AIC/BIC de ambos modelos **no** se comparan entre sí porque se "
                     "calculan sobre series distintas (niveles vs. diferencias)."])


# 5. Interfaz Streamlit y estacionalidad
def estacionalidad(serie):
    """ACF en el rezago 12 y prueba F de diferencias por mes."""
    from scipy.stats import f_oneway
    d = serie.diff().dropna()
    r12 = float(acf(d, nlags=12)[12])
    banda = 1.96 / np.sqrt(len(d))
    mes = d.index.month if isinstance(d.index, pd.DatetimeIndex) else d.index % 12
    p = float(f_oneway(*[g.values for _, g in d.groupby(mes)]).pvalue)
    return r12, banda, p, (abs(r12) > banda or p < 0.05)


def leer_archivo(archivo):
    """CSV o Excel (hoja 'datos' o la primera), con la misma validación."""
    if archivo.name.lower().endswith(".xlsx"):
        try:
            libro = pd.ExcelFile(archivo)
            df = libro.parse("datos" if "datos" in libro.sheet_names else 0)
        except Exception as exc:
            raise ErrorDatos(f"No se pudo leer el Excel ({exc}).") from exc
        return leer_csv(io.BytesIO(df.to_csv(index=False).encode("utf-8")))
    return leer_csv(archivo)


