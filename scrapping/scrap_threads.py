#!/usr/bin/env python3
"""Scraper script for Meta Threads using Apify (Keywords/Context filter and Post URLs)."""

from __future__ import annotations

from typing import Any

from apify_common import (
    DEFAULT_OUTPUT_CSV,
    clean_targets,
    execute_scraper,
    filter_items_by_keywords,
    first_present,
)

ACTOR_ID = "ivanvs/threads-scraper"

# Target scraping: Kata Kunci / Konteks penyaring dan URL Postingan
# Catatan: ivanvs/threads-scraper mengambil data dari POST_URLS, lalu hasilnya disaring dengan KEYWORDS jika diisi.
KEYWORDS: list[str] = [
    # "Timnas Indonesia",
    # "Piala AFF",
]
POST_URLS: list[str] = [
    "https://www.threads.com/share/EvczQtzhP",
]

OUTPUT_CSV = DEFAULT_OUTPUT_CSV
OVERWRITE_CSV = False  # Set True to overwrite output/all_data.csv instead of appending


def _extract_threads_text(item: dict[str, Any]) -> str:
    """Extract raw text from a Threads item for keyword filtering."""
    return str(first_present(item, "text", "caption", "content"))


def normalize_threads_item(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single Threads post/reply item into a consistent CSV row."""
    user = item.get("user") if isinstance(item.get("user"), dict) else {}
    author = item.get("author") if isinstance(item.get("author"), dict) else {}

    record_id = first_present(item, "id", "pk", "code")
    username = (
        first_present(user, "username")
        or first_present(author, "username")
        or first_present(item, "username", "userName")
    )
    is_reply = bool(
        first_present(
            item,
            "is_reply",
            "isReply",
            "parent_post_id",
            "reply_to_id",
            "in_reply_to",
            default=False,
        )
    )
    record_type = first_present(item, "record_type", default="comment" if is_reply else "post")
    return {
        "record_id": record_id,
        "text": _extract_threads_text(item),
        "post_id": first_present(item, "post_id", "parent_post_id", "thread_id", "reply_to_id", default=record_id) or record_id,
        "platform": "Threads",
        "record_type": record_type,
        "original_language": first_present(item, "lang", "language"),
        "language_changed": False,
        "username": username,
        "created_at": first_present(item, "taken_at", "createdAt", "publishedAt"),
        "url": first_present(item, "url", "threadUrl"),
    }


def build_threads_run_input() -> dict[str, Any]:
    """Build the run_input dictionary from POST_URLS (ivanvs/threads-scraper)."""
    post_urls = clean_targets(POST_URLS)
    if not post_urls:
        raise ValueError(
            "Isi minimal satu URL postingan di POST_URLS pada scrap_threads.py "
            "(ivanvs/threads-scraper mengambil data dari URL postingan lalu menyaringnya dengan KEYWORDS)."
        )
    return {"threads": post_urls}


def main() -> int:
    """Run the Threads scraper using the configuration defined at the top of this file."""
    try:
        run_input = build_threads_run_input()
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1

    return execute_scraper(
        platform_name="Threads",
        actor_id=ACTOR_ID,
        run_input=run_input,
        normalizer=normalize_threads_item,
        output_csv_path=OUTPUT_CSV,
        overwrite=OVERWRITE_CSV,
        item_filter=lambda items: filter_items_by_keywords(
            items, _extract_threads_text, KEYWORDS
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
