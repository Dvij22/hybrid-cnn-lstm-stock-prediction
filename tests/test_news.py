"""News helpers that do not need network access or TensorFlow."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sentiment import merge_news_articles, parse_google_news_rss

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <item>
      <title>Apple shares rise after product event - Reuters</title>
      <link>https://news.google.com/example-1</link>
      <pubDate>Tue, 23 Dec 2026 12:00:00 GMT</pubDate>
      <source url="https://www.reuters.com">Reuters</source>
    </item>
    <item>
      <title>Analysts lift AAPL target</title>
      <link>https://news.google.com/example-2</link>
      <pubDate>Tue, 23 Dec 2026 09:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""


def test_parse_google_news_rss_reads_title_publisher_and_date():
    articles = parse_google_news_rss(SAMPLE_RSS, max_articles=5)
    assert len(articles) == 2
    assert articles[0]["title"] == "Apple shares rise after product event"
    assert articles[0]["publisher"] == "Reuters"
    assert articles[0]["source"] == "Google News"
    assert articles[0]["published"] == "2026-12-23"


def test_merge_news_articles_keeps_both_sources_and_drops_duplicates():
    yahoo = [{"title": "Same headline", "source": "Yahoo Finance"}]
    google = [
        {"title": "Same headline", "source": "Google News"},
        {"title": "Different headline", "source": "Google News"},
    ]
    merged = merge_news_articles(yahoo, google, max_articles=10)
    assert [item["title"] for item in merged] == ["Same headline", "Different headline"]
    assert merged[0]["source"] == "Yahoo Finance"
