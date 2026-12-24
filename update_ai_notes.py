import datetime
import json
import os
from pathlib import Path
import yfinance as yf
from google import genai

TICKER = "SAN"
OUTPUT_PATH = Path("data/ai_insights.json")


def fetch_market_context(symbol: str) -> str:
    t = yf.Ticker(symbol)
    info = t.info or {}
    rec = info.get("recommendationKey", "N/A")
    target_mean = info.get("targetMeanPrice", "N/A")
    news_items = t.news[:5] if hasattr(t, "news") and t.news else []

    titles = []
    for n in news_items:
        content = n.get("content", {})
        title = content.get("title") or n.get("title")
        if title:
            titles.append(f"- {title}")

    return (
        f"Ticker: {symbol}\n"
        f"Consenso Yahoo Finance: {rec}\n"
        f"Precio objetivo medio analistas: {target_mean}\n"
        f"Titulares recientes:\n" + "\n".join(titles)
    )


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Falta la variable de entorno GEMINI_API_KEY")

    context = fetch_market_context(TICKER)
    client = genai.Client(api_key=api_key)

    prompt = f"""
    Actúa como analista financiero educativo. Con base en este contexto de {TICKER}:
    {context}

    Devuelve ÚNICAMENTE un JSON válido (sin markdown ni comillas triples) con esta estructura exacta en español:
    {{
      "ticker": "{TICKER}",
      "last_updated": "{datetime.date.today().isoformat()}",
      "consensus": "Etiqueta breve (ej. Compra moderada / Mantener / Precaución)",
      "summary": "Resumen objetivo de 2 a 3 líneas sobre la situación actual y sentimiento de mercado.",
      "bullish_points": ["Punto alcista 1", "Punto alcista 2", "Punto alcista 3"],
      "risk_points": ["Riesgo 1", "Riesgo 2", "Riesgo 3"]
    }}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    raw = response.text.strip().removeprefix("```json").removesuffix("```").strip()
    data = json.loads(raw)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Actualizado correctamente: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
