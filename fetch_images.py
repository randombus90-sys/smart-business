import argparse
import os
import sys

import requests
from dotenv import load_dotenv


PIXABAY_API_URL = "https://pixabay.com/api/"
MAX_RESULTS_PER_REQUEST = 200


def main():
    parser = argparse.ArgumentParser(
        description="Fetch high-resolution image URLs from Pixabay."
    )
    parser.add_argument("topic", help="Image topic to search for")
    parser.add_argument("count", type=int, help="Number of image URLs to print")
    args = parser.parse_args()

    if args.count < 1 or args.count > MAX_RESULTS_PER_REQUEST:
        parser.error("count must be between 1 and 200")

    load_dotenv()
    api_key = os.getenv("PIXABAY_API_KEY")
    if not api_key:
        parser.error("PIXABAY_API_KEY is missing from the environment or .env file")

    try:
        response = requests.get(
            PIXABAY_API_URL,
            params={
                "key": api_key,
                "q": args.topic,
                "image_type": "photo",
                "per_page": args.count,
                "safesearch": "true",
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        print(
            "Pixabay request failed. Check your connection and API settings.",
            file=sys.stderr,
        )
        return 1

    hits = data.get("hits")
    if not isinstance(hits, list):
        print("Pixabay returned an unexpected response.", file=sys.stderr)
        return 1

    for hit in hits:
        image_url = hit.get("largeImageURL") if isinstance(hit, dict) else None
        if image_url:
            print(image_url)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
