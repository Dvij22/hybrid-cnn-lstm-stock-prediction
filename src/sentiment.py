"""Next-day forecast plus optional news sentiment from VADER and Ollama."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import N_FORECAST_DAYS, OLLAMA_MODEL, OLLAMA_URL, TOP_NEWS, WINDOW_SIZE
from src.preprocess import invert_close

_vader = SentimentIntensityAnalyzer()


def build_current_window(df, scaler, feature_cols, window_size=WINDOW_SIZE):
    recent = df[feature_cols].tail(window_size).copy()
    scaled = scaler.transform(recent.values)
    return scaled.reshape(1, window_size, len(feature_cols))


def predict_next_days(model, df, scaler, feature_cols, target_idx, n_days=N_FORECAST_DAYS, window_size=WINDOW_SIZE):
    def next_trading_days(from_date, n):
        dates, cursor = [], pd.Timestamp(from_date)
        while len(dates) < n:
            cursor += timedelta(days=1)
            if cursor.weekday() < 5:
                dates.append(cursor)
        return dates

    window = build_current_window(df, scaler, feature_cols, window_size)
    last_close = float(df["Close"].iloc[-1])
    last_date = df.index[-1]
    future_dates = next_trading_days(last_date, n_days)
    predictions = []

    for i, future_date in enumerate(future_dates):
        scaled_pred = float(model.predict(window, verbose=0)[0][0])
        dollar_price = float(invert_close([scaled_pred], scaler, feature_cols, target_idx)[0])
        change = dollar_price - last_close
        change_pct = (change / last_close) * 100
        predictions.append(
            {
                "day": i + 1,
                "date": future_date.strftime("%Y-%m-%d"),
                "weekday": future_date.strftime("%A"),
                "price": round(dollar_price, 2),
                "last_close": round(last_close, 2),
                "change": round(change, 2),
                "change_pct": round(change_pct, 2),
            }
        )
    return predictions


def fetch_current_news(ticker, max_articles=10):
    print(f"  Fetching news for {ticker} from yfinance...", end=" ", flush=True)
    try:
        raw = yf.Ticker(ticker).news or []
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
                    }
                )
        print(f"found {len(articles)} articles.")
        return articles
    except Exception as exc:
        print(f"failed ({exc}).")
        return []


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
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last_close = float(df["Close"].iloc[-1])
    last_date = df.index[-1].strftime("%Y-%m-%d")

    print(f"\n  {ticker}  —  FORWARD PREDICTION + NEWS SENTIMENT")
    print(f"  Run date         : {today}")
    print(f"  Last known close : ${last_close:.2f}  ({last_date})")
    print(f"  Predicting       : next {n_days} trading day(s)")

    print("\n  Computing model predictions...")
    predictions = predict_next_days(model, df, scaler, feature_cols, target_idx, n_days, window_size)

    print()
    articles = fetch_current_news(ticker, max_articles=top_news)
    scored_articles = [{**article, "vader": _vader_score(article["title"])} for article in articles]

    print(f"\n  Asking Ollama to read all {len(articles)} headlines...", end=" ", flush=True)
    llm_verdict = _ask_ollama_verdict(articles, ticker)
    print("done.")

    for prediction in predictions:
        sign = "+" if prediction["change"] >= 0 else ""
        print(f"\n  DAY {prediction['day']}  —  {prediction['date']} ({prediction['weekday']})")
        print(f"  Predicted close  : ${prediction['price']:.2f}")
        print(
            f"  Last known close : ${prediction['last_close']:.2f}  "
            f"({sign}{prediction['change']:.2f} / {sign}{prediction['change_pct']:.2f}%)"
        )
        print()

        pred_up = prediction["change"] >= 0
        verdict_upper = llm_verdict.upper()
        news_up = verdict_upper.startswith("UP")
        news_down = verdict_upper.startswith("DOWN")
        print(f"  Model prediction : {'UP' if pred_up else 'DOWN'}")
        print(f"  News verdict     : {llm_verdict}")
        print()

        if pred_up and news_up:
            print("  Both model and news agree the price will go UP")
        elif (not pred_up) and news_down:
            print("  Both model and news agree the price will go DOWN")
        elif pred_up and news_down:
            print("  Model says UP but news suggests DOWN — signals conflict")
        elif (not pred_up) and news_up:
            print("  Model says DOWN but news suggests UP — signals conflict")
        else:
            print("  News is UNCERTAIN — no strong directional signal from headlines")

    print(f"\n  CURRENT HEADLINES FOR {ticker}  —  {today}")
    print("  VADER scores shown as reference only.")
    print("  Ollama read all headlines independently above.")

    if not scored_articles:
        print(f"  No news available for {ticker}.")
        return predictions

    for i, article in enumerate(scored_articles, 1):
        vader = article["vader"]
        title = article["title"]
        title = title[:54] + "…" if len(title) > 54 else title
        print(f"  {i}. {title}")
        meta = []
        if article.get("publisher"):
            meta.append(article["publisher"])
        if article.get("published"):
            meta.append(article["published"])
        if meta:
            print(f"     {' · '.join(meta)}")
        print(f"     VADER: {vader['label']}  ({vader['compound']:+.3f})")
        print()

    avg = float(np.mean([article["vader"]["compound"] for article in scored_articles]))
    if avg >= 0.05:
        vader_overall = "POSITIVE"
    elif avg <= -0.05:
        vader_overall = "NEGATIVE"
    else:
        vader_overall = "NEUTRAL"

    print(f"  VADER overall  : {vader_overall}  ({avg:+.3f})  — reference only")
    print(f"  Ollama verdict : {llm_verdict}\n")
    return predictions
