"""Cached-model forecast bands plus optional news sentiment from VADER and Ollama."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import N_FORECAST_DAYS, OLLAMA_MODEL, OLLAMA_URL, TOP_NEWS, WINDOW_SIZE
from src.baselines import drift_returns, persistence_returns, predict_sklearn_returns
from src.calendar import next_trading_days
from src.data import OHLCV_COLS, engineer_features
from src.features import append_close_bar, currency_symbol
from src.uncertainty import conformal_quantile, return_band, widen_residual_band

logger = logging.getLogger("cnn_lstm.sentiment")
_vader = SentimentIntensityAnalyzer()
INDIA_NEWS_NAMES = {
    "RELIANCE": "Reliance Industries",
    "TCS": "Tata Consultancy Services",
    "INFY": "Infosys",
    "HDFCBANK": "HDFC Bank",
    "ICICIBANK": "ICICI Bank",
    "SBIN": "State Bank of India",
}


def build_current_window(df, scaler, feature_cols, window_size=WINDOW_SIZE):
    recent = df[feature_cols].tail(window_size).copy()
    scaled = scaler.transform(recent.values)
    return scaled.reshape(1, window_size, len(feature_cols))


def predict_window_return(champion: str, model, window: np.ndarray, train_returns=None) -> float:
    """Return the champion's next-day log-return forecast for one window."""
    if champion == "persistence":
        return float(persistence_returns(1)[0])
    if champion == "drift":
        return float(drift_returns(train_returns if train_returns is not None else [0.0], 1)[0])
    if champion in {"ridge", "gbdt"}:
        return float(predict_sklearn_returns(model, window)[0])
    if champion == "cnn_lstm":
        from src.model import predict_cnn_returns

        return float(predict_cnn_returns(model, window)[0])
    raise ValueError(f"Unknown champion model: {champion}")


def predict_next_days(
    champion,
    model,
    df,
    scaler,
    feature_cols,
    residuals,
    ticker: str,
    n_days=N_FORECAST_DAYS,
    window_size=WINDOW_SIZE,
    train_returns=None,
):
    """Forecast the next n closes with widening residual bands. No fake candles."""
    work_ohlcv = df[OHLCV_COLS].copy()
    work_df = df.copy()
    last_known_close = float(df["Close"].iloc[-1])
    previous_close = last_known_close
    future_dates = next_trading_days(df.index[-1], n_days, ticker=ticker)
    quantile = conformal_quantile(residuals)
    predictions = []

    for i, future_date in enumerate(future_dates):
        window = build_current_window(work_df, scaler, feature_cols, window_size)
        predicted_return = predict_window_return(champion, model, window, train_returns=train_returns)
        band = return_band(previous_close, predicted_return, widen_residual_band(quantile, i + 1))
        dollar_price = band["price"]
        change = dollar_price - previous_close
        change_pct = (change / previous_close) * 100
        predictions.append(
            {
                "day": i + 1,
                "date": future_date.strftime("%Y-%m-%d"),
                "weekday": future_date.strftime("%A"),
                "price": round(dollar_price, 2),
                "low": round(band["low"], 2),
                "high": round(band["high"], 2),
                "last_close": round(last_known_close, 2),
                "previous_close": round(previous_close, 2),
                "change": round(change, 2),
                "change_pct": round(change_pct, 2),
            }
        )
        previous_close = dollar_price
        if i < n_days - 1:
            work_ohlcv = append_close_bar(work_ohlcv, future_date, dollar_price)
            work_df = engineer_features(work_ohlcv)
    return predictions


def _normalize_title(title: str) -> str:
    return " ".join(title.lower().split())


def _parse_rss_date(raw: str) -> str:
    if not raw:
        return "today"
    try:
        return parsedate_to_datetime(raw).astimezone(timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, IndexError):
        return "today"


def parse_google_news_rss(xml_text: str | bytes, max_articles: int = 10) -> list[dict]:
    """Parse Google News RSS XML into headline records."""
    root = ElementTree.fromstring(xml_text)
    articles = []
    for item in root.findall("./channel/item"):
        raw_title = (item.findtext("title") or "").strip()
        if not raw_title:
            continue
        publisher = (item.findtext("source") or "").strip()
        title = raw_title
        if publisher and raw_title.endswith(f" - {publisher}"):
            title = raw_title[: -(len(publisher) + 3)].strip()
        elif " - " in raw_title and not publisher:
            title, publisher = raw_title.rsplit(" - ", 1)
        articles.append(
            {
                "title": title,
                "published": _parse_rss_date(item.findtext("pubDate") or ""),
                "publisher": publisher,
                "source": "Google News",
                "link": (item.findtext("link") or "").strip(),
            }
        )
        if len(articles) >= max_articles:
            break
    return articles


def fetch_yahoo_news(ticker, max_articles=10) -> tuple[list[dict], str]:
    logger.info("Fetching news for %s from Yahoo Finance", ticker)
    try:
        raw = yf_news(ticker)
        articles = []
        for item in raw[:max_articles]:
            title = item.get("title") or item.get("content", {}).get("title", "")
            pub_ts = item.get("providerPublishTime") or item.get("pubDate", 0)
            pub_dt = (
                datetime.fromtimestamp(pub_ts, tz=timezone.utc).strftime("%Y-%m-%d")
                if isinstance(pub_ts, (int, float)) and pub_ts > 0
                else "today"
            )
            if title:
                articles.append(
                    {
                        "title": title,
                        "published": pub_dt,
                        "publisher": item.get("publisher", ""),
                        "source": "Yahoo Finance",
                        "link": item.get("link") or item.get("url") or "",
                    }
                )
        logger.info("Yahoo Finance returned %s headline(s) for %s", len(articles), ticker)
        return articles, f"Yahoo Finance returned {len(articles)} headline(s)."
    except Exception as exc:
        logger.warning("Yahoo Finance unavailable for %s: %s", ticker, exc)
        return [], f"Yahoo Finance unavailable: {exc}"


def fetch_google_news(ticker, max_articles=10) -> tuple[list[dict], str]:
    """Fetch free Google News RSS headlines. No API key is required."""
    logger.info("Fetching news for %s from Google News RSS", ticker)
    symbol = ticker.upper().strip()
    if symbol.endswith(".NS") or symbol.endswith(".BO"):
        base = symbol.rsplit(".", 1)[0]
        company = INDIA_NEWS_NAMES.get(base, base)
        query = f'"{company}" stock'
        url = (
            "https://news.google.com/rss/search?"
            f"q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
        )
    else:
        query = f"{symbol} stock"
        url = (
            "https://news.google.com/rss/search?"
            f"q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        )
    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; cnn-lstm-dashboard/1.0)"},
        )
        response.raise_for_status()
        articles = parse_google_news_rss(response.content, max_articles=max_articles)
        logger.info("Google News returned %s headline(s) for %s", len(articles), ticker)
        return articles, f"Google News returned {len(articles)} headline(s)."
    except Exception as exc:
        logger.warning("Google News unavailable for %s: %s", ticker, exc)
        return [], f"Google News unavailable: {exc}"


def merge_news_articles(*article_lists: list[dict], max_articles: int = 10) -> list[dict]:
    """Keep headlines from every source, dropping exact title duplicates."""
    merged = []
    seen = set()
    for articles in article_lists:
        for article in articles:
            key = _normalize_title(article.get("title", ""))
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(article)
            if len(merged) >= max_articles:
                return merged
    return merged


def fetch_news_bundle(ticker, max_articles=10) -> dict:
    """Collect headlines from Yahoo Finance and Google News RSS."""
    yahoo_articles, yahoo_status = fetch_yahoo_news(ticker, max_articles=max_articles)
    google_articles, google_status = fetch_google_news(ticker, max_articles=max_articles)
    articles = merge_news_articles(yahoo_articles, google_articles, max_articles=max_articles * 2)
    return {
        "articles": articles,
        "sources": {
            "yahoo": yahoo_status,
            "google": google_status,
        },
    }


def fetch_current_news(ticker, max_articles=10):
    return fetch_news_bundle(ticker, max_articles=max_articles)["articles"]


def yf_news(ticker):
    import yfinance as yf

    return yf.Ticker(ticker).news or []


def _vader_score(title):
    compound = _vader.polarity_scores(title)["compound"]
    if compound >= 0.05:
        label = "POSITIVE"
    elif compound <= -0.05:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"
    return {"compound": round(compound, 3), "label": label}


def _ask_ollama_context(articles: list, ticker: str) -> str:
    if not articles:
        return "UNCERTAIN — no headlines available to analyse."

    headlines_text = "\n".join(
        f"{i + 1}. [{article.get('published', 'unknown')}] {article['title']}" for i, article in enumerate(articles)
    )
    prompt = f"""You are a news desk assistant. You will be given dated headlines about {ticker}.

Summarize the news context and risk tone. Do not forecast the stock price, do not say the price will go up or down, and do not give a buy or sell view.

Headlines:
{headlines_text}

Instructions:
- Respond with exactly one line
- Start with CONTEXT
- Then write ONE sentence (max 25 words) about the dated headlines
- Do not write anything else
- Example: CONTEXT — Dated headlines focus on product news and mixed analyst comments.

Your context:"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 60},
            },
            timeout=60,
        )
        raw = response.json().get("response", "").strip()
        first_line = raw.split("\n")[0].strip()
        return first_line if first_line else "UNCERTAIN — model returned empty response."
    except requests.exceptions.ConnectionError:
        return "UNCERTAIN — Ollama not running. Start with: ollama serve"
    except Exception as exc:
        logger.warning("Ollama unavailable for %s: %s", ticker, exc)
        return f"UNCERTAIN — could not reach Ollama: {exc}"


def build_sentiment_report(
    champion,
    model,
    df,
    scaler,
    feature_cols,
    residuals,
    ticker,
    n_days=N_FORECAST_DAYS,
    top_news=TOP_NEWS,
    window_size=WINDOW_SIZE,
    fetch_news: bool = True,
    train_returns=None,
) -> dict:
    """Return the multi-day forecast bands and a dated news context sidecar."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last_close = float(df["Close"].iloc[-1])
    last_date = df.index[-1].strftime("%Y-%m-%d")
    predictions = predict_next_days(
        champion,
        model,
        df,
        scaler,
        feature_cols,
        residuals,
        ticker,
        n_days,
        window_size,
        train_returns=train_returns,
    )

    news_bundle = fetch_news_bundle(ticker, max_articles=top_news) if fetch_news else {"articles": [], "sources": {}}
    articles = news_bundle["articles"]
    scored_articles = [{**article, "vader": _vader_score(article["title"])} for article in articles]
    llm_verdict = _ask_ollama_context(articles, ticker) if fetch_news else "UNCERTAIN — news lookup skipped."

    if scored_articles:
        avg = float(np.mean([article["vader"]["compound"] for article in scored_articles]))
        if avg >= 0.05:
            vader_overall = "POSITIVE"
        elif avg <= -0.05:
            vader_overall = "NEGATIVE"
        else:
            vader_overall = "NEUTRAL"
    else:
        avg = 0.0
        vader_overall = "NEUTRAL"

    history = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "close": round(float(close), 2),
        }
        for idx, close in df["Close"].tail(90).items()
    ]
    return {
        "run_date": today,
        "last_close": round(last_close, 2),
        "last_date": last_date,
        "predictions": predictions,
        "history": history,
        "articles": scored_articles,
        "news_sources": news_bundle.get("sources", {}),
        "vader_overall": vader_overall,
        "vader_average": round(avg, 3),
        "llm_verdict": llm_verdict,
        "agreement": "sidecar",
        "sidecar": True,
        "news_role": "dated context and risk tone, not a second price forecast",
    }


def print_sentiment_report(ticker: str, report: dict) -> None:
    """Log the forecast bands and news sidecar in the CLI layout."""
    symbol = currency_symbol(ticker)
    logger.info("%s forward bands + dated news context", ticker)
    logger.info("Run date: %s", report["run_date"])
    logger.info("Last known close: %s%.2f (%s)", symbol, report["last_close"], report["last_date"])
    logger.info("Predicting next %s trading day(s)", len(report["predictions"]))

    for prediction in report["predictions"]:
        sign = "+" if prediction["change"] >= 0 else ""
        logger.info(
            "Day %s %s (%s): %s%.2f  band %s%.2f–%s%.2f  (%s%.2f / %s%.2f%%)",
            prediction["day"],
            prediction["date"],
            prediction["weekday"],
            symbol,
            prediction["price"],
            symbol,
            prediction["low"],
            symbol,
            prediction["high"],
            sign,
            prediction["change"],
            sign,
            prediction["change_pct"],
        )

    logger.info("News sidecar is context only, not a price forecast: %s", report["llm_verdict"])
    if not report["articles"]:
        logger.info("No news available for %s", ticker)
        return

    for i, article in enumerate(report["articles"], 1):
        vader = article["vader"]
        logger.info(
            "%s. %s | %s | VADER %s (%.3f)",
            i,
            article["title"],
            article.get("published", "today"),
            vader["label"],
            vader["compound"],
        )
    logger.info("VADER overall: %s (%.3f) — reference only", report["vader_overall"], report["vader_average"])
