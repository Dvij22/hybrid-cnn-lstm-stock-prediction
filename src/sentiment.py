"""Next-day forecast plus optional news sentiment from VADER and Ollama."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import N_FORECAST_DAYS, OLLAMA_MODEL, OLLAMA_URL, TOP_NEWS, WINDOW_SIZE
from src.data import OHLCV_COLS, engineer_features
from src.preprocess import invert_close

_vader = SentimentIntensityAnalyzer()
INDIA_NEWS_NAMES = {
    "RELIANCE": "Reliance Industries",
    "TCS": "Tata Consultancy Services",
    "INFY": "Infosys",
    "HDFCBANK": "HDFC Bank",
    "ICICIBANK": "ICICI Bank",
    "SBIN": "State Bank of India",
}


def next_trading_days(from_date, n: int) -> list[pd.Timestamp]:
    """Return the next n weekdays after from_date."""
    dates, cursor = [], pd.Timestamp(from_date)
    while len(dates) < n:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            dates.append(cursor)
    return dates


def append_forecast_bar(ohlcv: pd.DataFrame, date, close: float) -> pd.DataFrame:
    """Append a synthetic OHLCV bar so the next window can be rebuilt."""
    prev_close = float(ohlcv["Close"].iloc[-1])
    typical_range = float((ohlcv["High"] - ohlcv["Low"]).tail(14).mean())
    if not np.isfinite(typical_range) or typical_range <= 0:
        typical_range = max(abs(close) * 0.01, 0.01)

    high = max(prev_close, close) + 0.15 * typical_range
    low = min(prev_close, close) - 0.15 * typical_range
    volume = float(ohlcv["Volume"].tail(20).median())
    row = pd.DataFrame(
        {
            "Open": [prev_close],
            "High": [high],
            "Low": [low],
            "Close": [float(close)],
            "Volume": [volume],
        },
        index=[pd.Timestamp(date)],
    )
    return pd.concat([ohlcv[OHLCV_COLS], row])


def build_current_window(df, scaler, feature_cols, window_size=WINDOW_SIZE):
    recent = df[feature_cols].tail(window_size).copy()
    scaled = scaler.transform(recent.values)
    return scaled.reshape(1, window_size, len(feature_cols))


def predict_next_days(model, df, scaler, feature_cols, target_idx, n_days=N_FORECAST_DAYS, window_size=WINDOW_SIZE):
    """Forecast the next n closes, rolling a synthetic bar forward after each day."""
    work_ohlcv = df[OHLCV_COLS].copy()
    work_df = df.copy()
    last_known_close = float(df["Close"].iloc[-1])
    previous_close = last_known_close
    future_dates = next_trading_days(df.index[-1], n_days)
    predictions = []

    for i, future_date in enumerate(future_dates):
        window = build_current_window(work_df, scaler, feature_cols, window_size)
        scaled_pred = float(model.predict(window, verbose=0)[0][0])
        dollar_price = float(invert_close([scaled_pred], scaler, feature_cols, target_idx)[0])
        change = dollar_price - previous_close
        change_pct = (change / previous_close) * 100
        predictions.append(
            {
                "day": i + 1,
                "date": future_date.strftime("%Y-%m-%d"),
                "weekday": future_date.strftime("%A"),
                "price": round(dollar_price, 2),
                "last_close": round(last_known_close, 2),
                "previous_close": round(previous_close, 2),
                "change": round(change, 2),
                "change_pct": round(change_pct, 2),
            }
        )
        previous_close = dollar_price
        if i < n_days - 1:
            work_ohlcv = append_forecast_bar(work_ohlcv, future_date, dollar_price)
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
    print(f"  Fetching news for {ticker} from Yahoo Finance...", end=" ", flush=True)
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
        print(f"found {len(articles)} articles.")
        return articles, f"Yahoo Finance returned {len(articles)} headline(s)."
    except Exception as exc:
        print(f"failed ({exc}).")
        return [], f"Yahoo Finance unavailable: {exc}"


def fetch_google_news(ticker, max_articles=10) -> tuple[list[dict], str]:
    """Fetch free Google News RSS headlines. No API key is required."""
    print(f"  Fetching news for {ticker} from Google News RSS...", end=" ", flush=True)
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
        print(f"found {len(articles)} articles.")
        return articles, f"Google News returned {len(articles)} headline(s)."
    except Exception as exc:
        print(f"failed ({exc}).")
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


def _ask_ollama_verdict(articles: list, ticker: str) -> str:
    if not articles:
        return "UNCERTAIN — no headlines available to analyse."

    headlines_text = "\n".join(f"{i + 1}. {a['title']}" for i, a in enumerate(articles))
    prompt = f"""You are a financial analyst. You will be given a list of recent news headlines about {ticker} stock.

Read all the headlines carefully and decide whether the overall news sentiment suggests the stock price will go UP or DOWN in the near term.

Headlines:
{headlines_text}

Instructions:
- Respond with exactly ONE of these three words first: UP, DOWN, or UNCERTAIN
- Then write ONE sentence (max 20 words) explaining the main reason
- Do not write anything else
- Do not use bullet points or lists
- Example format: UP — Strong earnings beat and positive analyst upgrades suggest buying momentum.

Your verdict:"""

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
        return f"UNCERTAIN — could not reach Ollama: {exc}"


def build_sentiment_report(
    model,
    df,
    scaler,
    feature_cols,
    target_idx,
    ticker,
    n_days=N_FORECAST_DAYS,
    top_news=TOP_NEWS,
    window_size=WINDOW_SIZE,
    fetch_news: bool = True,
) -> dict:
    """Return the multi-day forecast and optional news commentary."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last_close = float(df["Close"].iloc[-1])
    last_date = df.index[-1].strftime("%Y-%m-%d")
    predictions = predict_next_days(model, df, scaler, feature_cols, target_idx, n_days, window_size)

    news_bundle = fetch_news_bundle(ticker, max_articles=top_news) if fetch_news else {"articles": [], "sources": {}}
    articles = news_bundle["articles"]
    scored_articles = [{**article, "vader": _vader_score(article["title"])} for article in articles]
    llm_verdict = _ask_ollama_verdict(articles, ticker) if fetch_news else "UNCERTAIN — news lookup skipped."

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

    first = predictions[0] if predictions else None
    agreement = "uncertain"
    if first is not None:
        pred_up = first["change"] >= 0
        verdict_upper = llm_verdict.upper()
        news_up = verdict_upper.startswith("UP")
        news_down = verdict_upper.startswith("DOWN")
        if pred_up and news_up:
            agreement = "agree_up"
        elif (not pred_up) and news_down:
            agreement = "agree_down"
        elif pred_up and news_down:
            agreement = "conflict_model_up"
        elif (not pred_up) and news_up:
            agreement = "conflict_model_down"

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
        "agreement": agreement,
    }


def print_sentiment_report(ticker: str, report: dict) -> None:
    """Print the forecast and news commentary in the original CLI layout."""
    print(f"\n  {ticker}  —  FORWARD PREDICTION + NEWS SENTIMENT")
    print(f"  Run date         : {report['run_date']}")
    print(f"  Last known close : ${report['last_close']:.2f}  ({report['last_date']})")
    print(f"  Predicting       : next {len(report['predictions'])} trading day(s)")
    print("\n  Computing model predictions...")

    for prediction in report["predictions"]:
        sign = "+" if prediction["change"] >= 0 else ""
        print(f"\n  DAY {prediction['day']}  —  {prediction['date']} ({prediction['weekday']})")
        print(f"  Predicted close  : ${prediction['price']:.2f}")
        print(
            f"  Previous close   : ${prediction['previous_close']:.2f}  "
            f"({sign}{prediction['change']:.2f} / {sign}{prediction['change_pct']:.2f}%)"
        )

    first = report["predictions"][0] if report["predictions"] else None
    if first is not None:
        pred_up = first["change"] >= 0
        print()
        print(f"  Model prediction : {'UP' if pred_up else 'DOWN'}")
        print(f"  News verdict     : {report['llm_verdict']}")
        print()
        agreement = report["agreement"]
        if agreement == "agree_up":
            print("  Both model and news agree the price will go UP")
        elif agreement == "agree_down":
            print("  Both model and news agree the price will go DOWN")
        elif agreement == "conflict_model_up":
            print("  Model says UP but news suggests DOWN — signals conflict")
        elif agreement == "conflict_model_down":
            print("  Model says DOWN but news suggests UP — signals conflict")
        else:
            print("  News is UNCERTAIN — no strong directional signal from headlines")

    print(f"\n  CURRENT HEADLINES FOR {ticker}  —  {report['run_date']}")
    print("  VADER scores shown as reference only.")
    print("  Ollama read all headlines independently above.")

    if not report["articles"]:
        print(f"  No news available for {ticker}.")
        return

    for i, article in enumerate(report["articles"], 1):
        vader = article["vader"]
        title = article["title"]
        title = title[:54] + "…" if len(title) > 54 else title
        print(f"  {i}. {title}")
        meta = []
        if article.get("source"):
            meta.append(article["source"])
        if article.get("publisher"):
            meta.append(article["publisher"])
        if article.get("published"):
            meta.append(article["published"])
        if meta:
            print(f"     {' · '.join(meta)}")
        print(f"     VADER: {vader['label']}  ({vader['compound']:+.3f})")
        print()

    print(f"  VADER overall  : {report['vader_overall']}  ({report['vader_average']:+.3f})  — reference only")
    print(f"  Ollama verdict : {report['llm_verdict']}\n")


def predict_with_sentiment(
    model,
    df,
    scaler,
    feature_cols,
    target_idx,
    ticker,
    n_days=N_FORECAST_DAYS,
    top_news=TOP_NEWS,
    window_size=WINDOW_SIZE,
):
    report = build_sentiment_report(
        model=model,
        df=df,
        scaler=scaler,
        feature_cols=feature_cols,
        target_idx=target_idx,
        ticker=ticker,
        n_days=n_days,
        top_news=top_news,
        window_size=window_size,
        fetch_news=True,
    )
    print_sentiment_report(ticker, report)
    return report["predictions"]
