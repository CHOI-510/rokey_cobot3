#!/usr/bin/env python3
"""Natural-language USD asset search via NVIDIA Omniverse USD Search.

Queries the hosted USD Search demo (search.simready.omniverse.nvidia.com)
by default, so it needs no local install, GPU, or API key. See:
https://github.com/NVIDIA-Omniverse/usd-search

Usage:
    python3 tools/usd_search.py "yellow forklift"
    python3 tools/usd_search.py "office chair" --limit 10 --save-thumbnails

To point at your own deployment instead of the hosted demo, set
USD_SEARCH_API_URL (and, if it requires auth, USD_SEARCH_API_TOKEN or
USD_SEARCH_API_USERNAME/USD_SEARCH_API_PASSWORD).
"""
import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "https://search.simready.omniverse.nvidia.com"


def build_request(url: str, query: str, limit: int, file_extension: str) -> urllib.request.Request:
    body = {
        "hybrid_text_query": query,
        "vector_queries": [
            {
                "field_name": "siglip2-embedding.embedding",
                "query_type": "text",
                "query": query,
            }
        ],
        "file_extension_include": file_extension,
        "limit": limit,
        "scoring_config": {
            "rrf_config": {"rank_constant": 60},
            "hybrid_text": {
                "enabled": True,
                "weight": 1.0,
                "cross_field_operator": "or",
                "fields": [
                    {"field": "name", "weight": 2, "match_type": "fuzzy", "wildcard": True},
                    {"field": "path", "weight": 1, "match_type": "fuzzy", "wildcard": True},
                ],
            },
            "vector_fields": {
                "siglip2-embedding.embedding": {
                    "enabled": True,
                    "weight": 1,
                    "field_name": "siglip2-embedding.embedding",
                    "dimension": 1536,
                }
            },
        },
    }

    headers = {"content-type": "application/json"}
    token = os.environ.get("USD_SEARCH_API_TOKEN")
    username = os.environ.get("USD_SEARCH_API_USERNAME")
    password = os.environ.get("USD_SEARCH_API_PASSWORD")
    if token:
        headers["authorization"] = f"Bearer {token}"
    elif username and password:
        basic = base64.b64encode(f"{username}:{password}".encode()).decode()
        headers["authorization"] = f"Basic {basic}"

    return urllib.request.Request(
        url.rstrip("/") + "/search_hybrid",
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )


def hit_field(hit: dict, *names, default=""):
    source = hit.get("source", {})
    for name in names:
        if name in source:
            return source[name]
    return default


def search(url: str, query: str, limit: int, file_extension: str) -> dict:
    """Run a search against a USD Search API instance and return the parsed JSON payload."""
    request = build_request(url, query, limit, file_extension)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", help="natural-language description of the asset to find")
    parser.add_argument("--limit", type=int, default=5, help="max results (default: 5)")
    parser.add_argument("--ext", default="usd*", help="file extension filter (default: usd*)")
    parser.add_argument(
        "--url",
        default=os.environ.get("USD_SEARCH_API_URL", DEFAULT_URL),
        help="USD Search API base URL (default: hosted demo, or $USD_SEARCH_API_URL)",
    )
    parser.add_argument("--json", action="store_true", help="print the raw JSON response")
    args = parser.parse_args()

    try:
        payload = search(args.url, args.query, args.limit, args.ext)
    except urllib.error.URLError as exc:
        print(f"Request to {args.url} failed: {exc}", file=sys.stderr)
        print("The hosted endpoint may be down or require a VPN.", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    hits = payload.get("hits", [])
    if not hits:
        print("No results (the index may still be warming up, or try a different query).")
        return 0

    for rank, hit in enumerate(hits, start=1):
        score = hit.get("rrf_score", hit.get("score", ""))
        name = hit_field(hit, "name")
        path = hit_field(hit, "path")
        url = hit_field(hit, "base_key")
        score_str = f"{score:.4f}" if isinstance(score, float) else str(score)
        print(f"{rank}. [{score_str}] {name}  ({path})")
        if url:
            print(f"   {url}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
