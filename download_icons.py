"""
Download all Noita spell icons from the Noita Wiki using MediaWiki API.
More reliable than HTML scraping.
"""

import json
import os
import time
from pathlib import Path
from urllib.parse import unquote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

WIKI_API = "https://noita.wiki.gg/api.php"
OUTPUT_DIR = Path("data/raw_icons")
MANIFEST_PATH = Path("data/icon_manifest.json")

HEADERS = {
    "User-Agent": "NoitaSpellCNN/1.0 (spell icon downloader)",
}


def create_session() -> requests.Session:
    """Create a requests session with retry logic."""
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HEADERS)
    return session


def get_all_file_titles(session: requests.Session):
    """Use MediaWiki API to list all files in Category:Spell_icons."""
    titles = []
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": "Category:Spell_icons",
        "cmtype": "file",
        "cmlimit": "500",  # max per request
        "format": "json",
    }

    while True:
        print(f"  Querying API... (got {len(titles)} so far)")
        resp = session.get(WIKI_API, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        for member in data["query"]["categorymembers"]:
            titles.append(member["title"])  # e.g. "File:Spell arrow.png"

        # Handle pagination
        if "continue" in data:
            params["cmcontinue"] = data["continue"]["cmcontinue"]
        else:
            break

        time.sleep(0.5)

    return titles


def get_image_urls(session: requests.Session, file_titles: list[str]) -> dict[str, str]:
    """Batch-query direct image URLs for a list of File: titles."""
    url_map = {}  # title -> direct URL

    # API accepts up to 50 titles per request
    batch_size = 50
    for i in range(0, len(file_titles), batch_size):
        batch = file_titles[i:i + batch_size]
        params = {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url",
            "format": "json",
        }

        resp = session.get(WIKI_API, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        for page_id, page_data in data["query"]["pages"].items():
            title = page_data["title"]
            if "imageinfo" in page_data and page_data["imageinfo"]:
                url_map[title] = page_data["imageinfo"][0]["url"]

        time.sleep(0.5)

    return url_map


def title_to_filename(title: str) -> str:
    """Convert 'File:Spell arrow.png' to 'Spell_arrow.png'."""
    name = title.replace("File:", "").replace(" ", "_")
    return name


def title_to_spell_name(title: str) -> str:
    """Convert 'File:Spell arrow.png' to 'arrow'."""
    name = title.replace("File:", "").replace(".png", "")
    # Remove 'Spell ' or 'Spell_' prefix if present
    for prefix in ["Spell ", "Spell_"]:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name.replace("_", " ").strip()


def download_file(session: requests.Session, url: str, save_path: Path) -> bool:
    """Download a single file."""
    try:
        resp = session.get(url, timeout=60)
        resp.raise_for_status()
        save_path.write_bytes(resp.content)
        return True
    except Exception as e:
        print(f"    FAILED: {e}")
        return False


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session = create_session()

    print("=== Step 1: Getting file list from Wiki API ===")
    file_titles = get_all_file_titles(session)
    print(f"Found {len(file_titles)} spell icon files\n")

    print("=== Step 2: Getting direct image URLs ===")
    url_map = get_image_urls(session, file_titles)
    print(f"Got URLs for {len(url_map)} files\n")

    print("=== Step 3: Downloading icons ===")
    manifest = {}
    downloaded = 0
    skipped = 0
    failed = 0

    for i, title in enumerate(sorted(file_titles)):
        filename = title_to_filename(title)
        spell_name = title_to_spell_name(title)
        save_path = OUTPUT_DIR / filename

        # Skip if already downloaded
        if save_path.exists() and save_path.stat().st_size > 0:
            manifest[filename] = {"spell_name_en": spell_name}
            skipped += 1
            continue

        if title not in url_map:
            print(f"  [{i+1}/{len(file_titles)}] NO URL: {filename}")
            failed += 1
            continue

        print(f"  [{i+1}/{len(file_titles)}] {filename} ...", end=" ")
        if download_file(session, url_map[title], save_path):
            manifest[filename] = {"spell_name_en": spell_name}
            downloaded += 1
            print("OK")
        else:
            failed += 1

        time.sleep(0.2)

    # Save manifest
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n=== Done ===")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped (existed): {skipped}")
    print(f"Failed: {failed}")
    print(f"Total in manifest: {len(manifest)}")
    print(f"Icons saved to: {OUTPUT_DIR}")
    print(f"Manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
