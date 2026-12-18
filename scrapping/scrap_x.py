#!/usr/bin/env python3
"""Scraper script for X (Twitter) using Apify (Keywords/Context and Post URLs)."""

from __future__ import annotations

from typing import Any

from apify_common import (
    DEFAULT_OUTPUT_CSV,
    clean_targets,
    execute_scraper,
    first_present,
)

ACTOR_ID = "apidojo/tweet-scraper"

# Target scraping: Kata Kunci / Konteks Pencarian dan URL Postingan
KEYWORDS: list[str] = [
    # "Timnas Indonesia FIFA ASEAN Cup",
]
POST_URLS: list[str] = [
    # "https://x.com/username/status/1234567890",
]

MAX_ITEMS = 50
SORT = "Latest"
TWEET_LANGUAGE: str | None = None

OUTPUT_CSV = DEFAULT_OUTPUT_CSV
OVERWRITE_CSV = False  # Set True to overwrite output/all_data.csv instead of appending


def normalize_x_item(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single tweet/reply item from apidojo/tweet-scraper into CSV format."""
    author = item.get("author") if isinstance(item.get("author"), dict) else {}
    record_id = first_present(item, "id")
    is_reply = bool(item.get("isReply") or first_present(item, "inReplyToId", default=None))
    return {
        "record_id": record_id,
        "text": first_present(item, "text", "fullText"),
        "post_id": first_present(item, "conversationId", "inReplyToId", default=record_id) or record_id,
        "platform": "X",
        "record_type": "comment" if is_reply else "post",
        "original_language": first_present(item, "lang", "language"),
        "language_changed": False,
        "username": first_present(author, "userName") or first_present(item, "userName"),
        "created_at": first_present(item, "createdAt"),
        "url": first_present(item, "url", "twitterUrl"),
    }


def build_x_run_input() -> dict[str, Any]:
    """Build the run_input dictionary from Keywords and Post URLs."""
    if MAX_ITEMS <= 0:
        raise ValueError("MAX_ITEMS must be greater than 0.")

    keywords = clean_targets(KEYWORDS)
    post_urls = clean_targets(POST_URLS)

    if not (keywords or post_urls):
        raise ValueError(
            "Isi minimal salah satu target di scrap_x.py (KEYWORDS atau POST_URLS)."
        )

    run_input: dict[str, Any] = {"maxItems": MAX_ITEMS, "sort": SORT}
    if keywords:
        run_input["searchTerms"] = keywords
    if post_urls:
        run_input["startUrls"] = post_urls
    if TWEET_LANGUAGE:
        run_input["tweetLanguage"] = TWEET_LANGUAGE
    return run_input


def main() -> int:
    """Run the X scraper using the configuration defined at the top of this file."""
    try:
        run_input = build_x_run_input()
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    return execute_scraper(
        platform_name="X",
        actor_id=ACTOR_ID,
        run_input=run_input,
        normalizer=normalize_x_item,
        output_csv_path=OUTPUT_CSV,
        overwrite=OVERWRITE_CSV,
    )


if __name__ == "__main__":
    raise SystemExit(main())
