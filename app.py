import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ==========================================
# 1. CONFIGURACIÓN DE PÁGINA
# ==========================================
st.set_page_config(
    page_title="Santander Stock Projection | Monte Carlo & IA",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. ESTILOS CSS (Tema oscuro + Header gris con brillo rojo)
# ==========================================
st.markdown(
    """
    <style>
    .san-header {
        background-color: #2b2d30;
        border: 1px solid #3c3f41;
        border-radius: 12px;
        padding: 18px 28px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 16px;
    }
    .san-header-link {
        display: flex;
        align-items: center;
        justify-content: space-between;
        width: 100%;
        text-decoration: none !important;
        color: #f3f4f6 !important;
        transition: all 0.25s ease-in-out;
    }
    .san-title-group {
        display: flex;
        flex-direction: column;
    }
    .san-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #f9fafb;
        transition: color 0.25s ease, text-shadow 0.25s ease;
        line-height: 1.1;
    }
    .san-subtitle {
        font-size: 0.9rem;
        color: #9ca3af;
        margin-top: 4px;
    }
    .san-logo svg {
        height: 46px;
        width: auto;
        transition: filter 0.25s ease, transform 0.25s ease;
    }
    .san-header-link:hover .san-title {
        color: #EC0000;
        text-shadow: 0 0 14px rgba(236, 0, 0, 0.75);
    }
    .san-header-link:hover .san-logo svg {
        filter: drop-shadow(0 0 10px rgba(236, 0, 0, 0.9));
        transform: scale(1.06);
    }
    .modebar-btn svg {
        width: 18px !important;
        height: 18px !important;
    }
    .disclaimer-box {
        background-color: #1e2024;
        border: 1px solid #3c3f41;
        border-left: 4px solid #EC0000;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 32px;
        font-size: 0.88rem;
        color: #d1d5db;
    }
    .disclaimer-title {
        font-weight: 700;
        color: #f9fafb;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 3. PANEL LATERAL (CONTROLES)
# ==========================================
st.sidebar.header("⚙️ Parámetros de Simulación")

ticker_option = st.sidebar.selectbox(
    "Bolsa / Ticker",
    options=["SAN (NYSE - USD)", "SAN.MC (Madrid - EUR)"],
    index=0,
)
ticker_symbol = ticker_option.split(" ")[0]
currency_symbol = "$" if ticker_symbol == "SAN" else "€"
gfinance_url = (
    "https://www.google.com/finance/quote/SAN:NYSE"
    if ticker_symbol == "SAN"
    else "https://www.google.com/finance/quote/SAN:BME"
)

lookback_period = st.sidebar.selectbox(
    "Histórico para calibrar modelo",
    options=["1y", "2y", "5y"],
    index=1,
    format_func=lambda x: {"1y": "1 Año", "2y": "2 Años", "5y": "5 Años"}[x],
)

forecast_days = st.sidebar.slider("Horizonte de proyección (días hábiles)", 30, 252, 90, step=15)
num_simulations = st.sidebar.slider("Número de simulaciones", 500, 5000, 2000, step=500)
confidence_level = st.sidebar.select_slider(
    "Intervalo de confianza",
    options=[90, 95, 99],
    value=90,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "Desarrollado por **Jorge Isaac Barrantes** · "
    "[GitHub](https://github.com/YORSH16) · "
    "[LinkedIn](https://www.linkedin.com/in/jorge-isaac-barrantes-data/)"
)

# ==========================================
# 4. ENCABEZADO PERSONALIZADO
# ==========================================
st.markdown(
    f"""
    <div class="san-header">
        <a href="{gfinance_url}" target="_blank" class="san-header-link" title="Ver en Google Finance">
            <div class="san-title-group">
                <span class="san-title">SANTANDER ({ticker_symbol})</span>
                <span class="san-subtitle">Proyección de Precio con Simulación de Monte Carlo · Clic para abrir Google Finance ↗</span>
            </div>
            <div class="san-logo">
                <svg viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
                    <ellipse cx="60" cy="82" rx="44" ry="22" fill="#EC0000"/>
                    <path d="M60 12 C62 28, 76 36, 76 52 C76 62, 68 70, 60 76 C65 66, 67 57, 65 48 C63 40, 55 32, 60 12 Z" fill="#FFFFFF"/>
                    <path d="M47 26 C49 38, 60 44, 60 58 C60 66, 54 73, 47 78 C51 69, 53 62, 51 54 C49 46, 43 40, 47 26 Z" fill="#FFFFFF"/>
                    <path d="M73 30 C75 40, 84 46, 84 58 C84 65, 79 71, 73 76 C76 68, 78 62, 76 55 C74 48, 69 42, 73 30 Z" fill="#FFFFFF"/>
                </svg>
            </div>
        </a>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 5. CARGA DE DATOS Y MODELO MONTE CARLO
# ==========================================
@st.cache_data(ttl=3600)
def load_stock_data(symbol: str, period: str) -> pd.DataFrame:
    df = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def run_monte_carlo(prices: pd.Series, days: int, simulations: int, conf: int):
    log_returns = np.log(prices / prices.shift(1)).dropna()
    mu = float(log_returns.mean())
    sigma = float(log_returns.std())
    last_price = float(prices.iloc[-1])

    np.random.seed(42)
    z = np.random.normal(0, 1, size=(days, simulations))
    drift = mu - 0.5 * (sigma ** 2)
    daily_returns = np.exp(drift + sigma * z)

    paths = np.zeros((days + 1, simulations))
    paths[0] = last_price
    for t in range(1, days + 1):
        paths[t] = paths[t - 1] * daily_returns[t - 1]

    lower_pct = (100 - conf) / 2
    upper_pct = 100 - lower_pct

    p_low = np.percentile(paths, lower_pct, axis=1)
    p_mid = np.percentile(paths, 50, axis=1)
    p_high = np.percentile(paths, upper_pct, axis=1)

    return paths, p_low, p_mid, p_high, sigma * np.sqrt(252)


try:
    df = load_stock_data(ticker_symbol, lookback_period)
except Exception as e:
    st.error(f"Error al descargar datos de Yahoo Finance: {e}")
    st.stop()

if df.empty:
    st.warning("No se encontraron datos para el ticker seleccionado.")
    st.stop()

close_prices = df["Close"]
paths, p_low, p_mid, p_high, annual_vol = run_monte_carlo(
    close_prices, forecast_days, num_simulations, confidence_level
)

current_price = float(close_prices.iloc[-1])
expected_price = float(p_mid[-1])
max_price = float(p_high[-1])
min_price = float(p_low[-1])

# ==========================================
# 6. KPIs PRINCIPALES
# ==========================================
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Precio Actual", f"{currency_symbol}{current_price:.2f}")
col2.metric(
    "Más Probable (P50)",
    f"{currency_symbol}{expected_price:.2f}",
    f"{((expected_price / current_price) - 1) * 100:+.1f}%",
)
col3.metric(
    "Escenario Máximo",
    f"{currency_symbol}{max_price:.2f}",
    f"{((max_price / current_price) - 1) * 100:+.1f}%",
)
col4.metric(
    "Escenario Mínimo",
    f"{currency_symbol}{min_price:.2f}",
    f"{((min_price / current_price) - 1) * 100:+.1f}%",
)
col5.metric("Volatilidad Anual", f"{annual_vol * 100:.1f}%")

# ==========================================
# 7. GRÁFICA DE PROYECCIÓN (PLOTLY DARK)
# ==========================================
future_dates = pd.bdate_range(start=df.index[-1], periods=forecast_days + 1)
hist_tail = close_prices.tail(90)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=future_dates,
        y=p_high,
        mode="lines",
        line=dict(width=1, color="rgba(34, 197, 94, 0.7)", dash="dash"),
        name=f"Escenario Máximo ({100 - (100-confidence_level)/2:.1f}%)",
    )
)
fig.add_trace(
    go.Scatter(
        x=future_dates,
        y=p_low,
        mode="lines",
        line=dict(width=1, color="rgba(239, 68, 68, 0.7)", dash="dash"),
        fill="tonexty",
        fillcolor="rgba(236, 0, 0, 0.12)",
        name=f"Escenario Mínimo ({(100-confidence_level)/2:.1f}%)",
    )
)

fig.add_trace(
    go.Scatter(
        x=hist_tail.index,
        y=hist_tail.values,
        mode="lines",
        line=dict(color="#9ca3af", width=2),
        name="Histórico (últimos 90 días)",
    )
)

fig.add_trace(
    go.Scatter(
        x=future_dates,
        y=p_mid,
        mode="lines",
        line=dict(color="#EC0000", width=3),
        name="Trayectoria más probable (Mediana)",
    )
)

fig.update_layout(
    template="plotly_dark",
    title=f"Proyección de {ticker_symbol} a {forecast_days} días hábiles ({num_simulations:,} simulaciones)",
    xaxis_title="Fecha",
    yaxis_title=f"Precio ({currency_symbol})",
    hovermode="x unified",
    height=480,
    margin=dict(l=20, r=20, t=50, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 8. DISTRIBUCIÓN FINAL + ANÁLISIS IA
# ==========================================
left_col, right_col = st.columns([1.15, 1])

with left_col:
    st.subheader("Distribución de precios finales simulados")
    final_prices = paths[-1]
    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Histogram(
            x=final_prices,
            nbinsx=45,
            marker_color="#EC0000",
            opacity=0.75,
            name="Frecuencia",
        )
    )
    fig_hist.add_vline(
        x=current_price,
        line_dash="dot",
        line_color="#ffffff",
        annotation_text="Actual",
    )
    fig_hist.add_vline(
        x=expected_price,
        line_dash="solid",
        line_color="#22c55e",
        annotation_text="Mediana",
    )
    fig_hist.update_layout(
        template="plotly_dark",
        xaxis_title=f"Precio final ({currency_symbol})",
        yaxis_title="Número de simulaciones",
        height=340,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with right_col:
    st.subheader("Consenso y Notas de Mercado (IA)")
    insights_path = Path("data/ai_insights.json")
    if insights_path.exists():
        insights = json.loads(insights_path.read_text(encoding="utf-8"))
        st.caption(f"Última actualización automática: **{insights.get('last_updated', 'N/A')}**")
        st.info(f"**Consenso de analistas:** {insights.get('consensus', 'N/D')}")
        st.write(insights.get("summary", ""))

        st.markdown("**Factores alcistas / a favor:**")
        for p in insights.get("bullish_points", []):
            st.markdown(f"- {p}")

        st.markdown("**Riesgos / puntos a vigilar:**")
        for r in insights.get("risk_points", []):
            st.markdown(f"- {r}")
    else:
        st.warning("Aún no existe el archivo `data/ai_insights.json`.")

# ==========================================
# 9. METODOLOGÍA (EXPANDER)
# ==========================================
with st.expander("📐 Ver metodología matemática (Movimiento Browniano Geométrico)"):
    st.latex(r"S_t = S_{t-1} \cdot \exp\left(\left(\mu - \frac{1}{2}\sigma^2\right) + \sigma Z\right)")
    st.markdown(
        """
        - **$S_t$**: Precio simulado en el día $t$.
        - **$\mu$**: Media histórica de los retornos logarítmicos diarios.
        - **$\sigma$**: Volatilidad histórica diaria (desviación estándar).
        - **$Z$**: Variable aleatoria con distribución normal estándar $\mathcal{N}(0, 1)$.
        """
    )

# ==========================================
# 10. AVISO LEGAL / EDUCATIVO
# ==========================================
st.markdown(
    """
    <div class="disclaimer-box">
        <div class="disclaimer-title">🛡️ Aviso Legal / Descargo de responsabilidad</div>
        Esta aplicación y sus proyecciones han sido desarrolladas exclusivamente con <strong>fines educativos y de portafolio</strong>.
        Los resultados generados por la Simulación de Monte Carlo y el resumen de notas de mercado basado en IA no constituyen
        asesoramiento financiero, recomendación de inversión ni solicitud de compra o venta de activos. Rendimientos pasados no
        garantizan resultados futuros.
    </div>
    """,
    unsafe_allow_html=True,
)