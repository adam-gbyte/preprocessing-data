"""Shared utilities for running Apify Actors and saving CSV outputs."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Callable, Sequence

from apify_client import ApifyClient
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_OUTPUT_CSV = BASE_DIR / "output" / "all_data.csv"
UNIFIED_CSV_FIELDNAMES: tuple[str, ...] = (
    "record_id",
    "text",
    "post_id",
    "platform",
    "record_type",
    "original_language",
    "language_changed",
    "username",
    "created_at",
    "url",
)


def first_present(mapping: dict[str, Any], *keys: str, default: Any = "") -> Any:
    """Return the first non-None value found for the given keys in mapping."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def clean_targets(values: Sequence[str]) -> list[str]:
    """Trim whitespace and drop empty entries while preserving order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in values:
        val = str(raw).strip()
        if val and val not in seen:
            cleaned.append(val)
            seen.add(val)
    return cleaned


def _contains_all_tokens(text_lower: str, phrase: str) -> bool:
    tokens = phrase.lower().split()
    return bool(tokens) and all(tok in text_lower for tok in tokens)


def matches_keywords(text: str, keywords: Sequence[str]) -> bool:
    """Check whether text matches at least one keyword/context phrase (if set)."""
    cleaned_keywords = clean_targets(keywords)
    if not cleaned_keywords:
        return True
    text_lower = str(text or "").lower()
    return any(_contains_all_tokens(text_lower, kw) for kw in cleaned_keywords)


def filter_items_by_keywords(
    items: list[dict[str, Any]],
    text_extractor: Callable[[dict[str, Any]], str],
    keywords: Sequence[str],
) -> list[dict[str, Any]]:
    """Filter scraped items using keyword/context criteria."""
    if not clean_targets(keywords):
        return items
    return [item for item in items if matches_keywords(text_extractor(item), keywords)]


def load_apify_token(env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Load APIFY_TOKEN from .env or environment variables."""
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    token = os.getenv("APIFY_TOKEN", "").strip()
    if not token:
        raise RuntimeError(f"APIFY_TOKEN was not found. Make sure APIFY_TOKEN is set in {env_path}")
    return token


def run_actor_and_fetch(
    token: str,
    actor_id: str,
    run_input: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run an Apify Actor until completion and fetch all dataset items."""
    client = ApifyClient(token)
    run_info = client.actor(actor_id).call(run_input=run_input)
    if run_info is None:
        raise RuntimeError(f"Actor '{actor_id}' did not return run metadata.")

    if isinstance(run_info, dict):
        run_meta = run_info
        dataset_id = first_present(run_info, "defaultDatasetId", "default_dataset_id", default=None)
    else:
        run_meta = run_info.model_dump() if hasattr(run_info, "model_dump") else {"id": getattr(run_info, "id", "")}
        dataset_id = getattr(run_info, "default_dataset_id", None) or getattr(run_info, "defaultDatasetId", None)

    if not dataset_id:
        raise RuntimeError(f"Actor '{actor_id}' did not return a default dataset ID.")

    return run_meta, list(client.dataset(dataset_id).iterate_items())


def save_csv(
    items: list[dict[str, Any]],
    normalizer: Callable[[dict[str, Any]], dict[str, Any]],
    fieldnames: Sequence[str] = UNIFIED_CSV_FIELDNAMES,
    output_csv_path: Path = DEFAULT_OUTPUT_CSV,
    overwrite: bool = False,
) -> Path:
    """Save normalized rows to a CSV file (appends by default if file exists)."""
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    append_mode = (not overwrite) and output_csv_path.exists() and output_csv_path.stat().st_size > 0
    mode = "a" if append_mode else "w"
    encoding = "utf-8" if append_mode else "utf-8-sig"

    with output_csv_path.open(mode, encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        if not append_mode:
            writer.writeheader()
        writer.writerows(normalizer(item) for item in items)

    return output_csv_path


def execute_scraper(
    platform_name: str,
    actor_id: str,
    run_input: dict[str, Any],
    normalizer: Callable[[dict[str, Any]], dict[str, Any]],
    output_csv_path: Path = DEFAULT_OUTPUT_CSV,
    overwrite: bool = False,
    env_path: Path = DEFAULT_ENV_PATH,
    item_filter: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> int:
    """Run the Apify scraper with in-code configuration and save results to CSV."""
    try:
        token = load_apify_token(env_path)
        print(f"Running Apify Actor '{actor_id}' for {platform_name}...")
        run_info, items = run_actor_and_fetch(token, actor_id, run_input)
        fetched_count = len(items)
        if item_filter is not None:
            items = item_filter(items)
            print(f"Filtered {platform_name} items: {fetched_count} -> {len(items)}")
        csv_path = save_csv(
            items=items,
            normalizer=normalizer,
            output_csv_path=output_csv_path,
            overwrite=overwrite,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to scrape {platform_name}: {exc}")
        return 1

    print(f"Done! Run ID: {run_info.get('id', '-')}")
    print(f"Total items fetched: {fetched_count}")
    if item_filter is not None:
        print(f"Total items saved  : {len(items)}")
    print(f"CSV file           : {csv_path}")
    return 0
