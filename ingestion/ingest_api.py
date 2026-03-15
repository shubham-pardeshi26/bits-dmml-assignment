"""
ingest_api.py — REST API ingestion with retry logic.
Fetches from JSONPlaceholder and maps to product review / user schema.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_log,
    after_log,
)

from ingestion.ingest_csv import setup_logging

BASE_URL = "https://jsonplaceholder.typicode.com"
logger = logging.getLogger("ingest_api")


@retry(
    retry=retry_if_exception_type(
        (requests.exceptions.ConnectionError, requests.exceptions.Timeout, requests.exceptions.HTTPError)
    ),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    before=before_log(logger, logging.DEBUG),
    after=after_log(logger, logging.DEBUG),
    reraise=True,
)
def fetch_with_retry(url: str, params: dict = None) -> list:
    """Fetch JSON from a URL with retry on transient errors."""
    log = logging.getLogger("ingest_api")
    log.debug(f"GET {url} params={params}")
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    log.info(f"Fetched {len(data)} records from {url}")
    return data


def fetch_posts(limit: int = 100) -> list:
    """
    Fetch posts from JSONPlaceholder and map to product review schema.
    Adds review_length and word_count fields.
    """
    log = logging.getLogger("ingest_api")
    data = fetch_with_retry(f"{BASE_URL}/posts", params={"_limit": limit})

    reviews = []
    for item in data:
        body = item.get("body", "")
        reviews.append({
            "review_id": f"REV{item['id']:04d}",
            "user_id": f"U{item['userId']:04d}",
            "product_id": f"P{(item['id'] % 200) + 1:04d}",
            "title": item.get("title", "")[:100],
            "body": body,
            "review_length": len(body),
            "word_count": len(body.split()),
            "fetched_at": datetime.now().isoformat(),
        })

    log.info(f"Mapped {len(reviews)} posts to review schema")
    return reviews


def fetch_users_api(limit: int = 10) -> list:
    """Fetch users from JSONPlaceholder /users endpoint."""
    log = logging.getLogger("ingest_api")
    data = fetch_with_retry(f"{BASE_URL}/users", params={"_limit": limit})

    users = []
    for item in data:
        users.append({
            "api_user_id": item["id"],
            "name": item.get("name", ""),
            "email": item.get("email", ""),
            "city": item.get("address", {}).get("city", ""),
            "company": item.get("company", {}).get("name", ""),
            "fetched_at": datetime.now().isoformat(),
        })

    log.info(f"Mapped {len(users)} API users")
    return users


def ingest_api_source() -> dict:
    """
    Fetch API data, save to partitioned data lake, return metadata dict.
    """
    log = logging.getLogger("ingest_api")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"data/raw/api/json/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fetch data
    reviews = fetch_posts(limit=100)
    api_users = fetch_users_api(limit=10)

    # Save to JSON files
    reviews_path = output_dir / "reviews.json"
    users_path = output_dir / "api_users.json"

    with open(reviews_path, "w") as f:
        json.dump(reviews, f, indent=2)

    with open(users_path, "w") as f:
        json.dump(api_users, f, indent=2)

    log.info(f"Saved API data to {output_dir}")

    metadata = {
        "source": "api",
        "type": "json",
        "endpoint": BASE_URL,
        "reviews_count": len(reviews),
        "api_users_count": len(api_users),
        "output_dir": str(output_dir),
        "reviews_path": str(reviews_path),
        "api_users_path": str(users_path),
        "ingested_at": datetime.now().isoformat(),
    }

    return metadata


if __name__ == "__main__":
    setup_logging()
    meta = ingest_api_source()
    print(json.dumps(meta, indent=2))
