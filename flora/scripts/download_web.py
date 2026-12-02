"""Download the web (source-domain) images for the selected species.

Sources
  * iNaturalist: research-grade observations, Creative Commons photos only, outside Lebanon,
    first photo of each observation, "medium" size (about 500 px).
  * Pl@ntNet: GBIF occurrences from the "Pl@ntNet observations" dataset, outside Lebanon,
    first image of each occurrence, "m" size.
Images are resized so the longer side is 384 px (the Lebanon images are 384 x 384) and saved
as JPEG under ../flora_data/web/<source>/<species>/. A metadata CSV keeps URL, license and
attribution for every image. Already-downloaded images are skipped, so the script can resume.

Usage: python flora/scripts/download_web.py [per_species]   (default 100 per species per source)
"""
import csv
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parents[1]  # the flora/ folder (this script is in flora/scripts/)
DATA = HERE.parents[1] / "flora_data" / "web"
SELECTED = HERE / "data" / "species_selected.csv"  # the 20 species, with their iNaturalist and GBIF ids
PLANTNET_DATASET = "7a3679ef-5582-4aaa-81f0-8c2545cafc81"  # GBIF "Pl@ntNet observations"
HEADERS = {"User-Agent": "EECE648-course-project/1.0"}
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa,cc-by-nd,cc-by-nc-nd"
MAX_SIDE = 384  # pixels, longer side


def get(url, tries=4, as_json=True):
    """GET url with retries; return parsed JSON (raw bytes if as_json is False), or None if all tries fail."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
                data = r.read()
                return json.loads(data) if as_json else data
        except Exception:  # rate limit or network hiccup: back off and retry
            time.sleep(2 + 4 * attempt)
    return None


def inat_items(taxon_id, lebanon_place, wanted):
    """Up to `wanted` iNaturalist photos of one taxon (outside Lebanon), as dicts with URL and license."""
    items, page = [], 1
    while len(items) < wanted and page <= 10:  # at most 10 pages of 200 observations
        data = get("https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode({
            "taxon_id": taxon_id, "quality_grade": "research", "photos": "true",
            "photo_license": LICENSES, "not_in_place": lebanon_place,
            "per_page": 200, "page": page, "order_by": "id", "order": "desc"}))
        time.sleep(1.0)  # iNaturalist asks for about one request per second
        if not data or not data["results"]:
            break
        for obs in data["results"]:
            photo = obs["photos"][0]
            if photo.get("license_code"):  # keep only photos that carry a license
                # The API returns the "square" thumbnail URL; swap in the "medium" size.
                items.append(dict(id=f"inat_{photo['id']}", url=photo["url"].replace("square", "medium"),
                                  license=photo["license_code"], attribution=photo.get("attribution", ""),
                                  country=(obs.get("place_guess") or "")[-40:], observed=obs.get("observed_on")))
        page += 1
    return items[:wanted]


def plantnet_items(gbif_key, wanted):
    """Up to `wanted` Pl@ntNet images of one GBIF taxon (outside Lebanon), as dicts with URL and license."""
    items, offset = [], 0
    while len(items) < wanted and offset < 3000:  # pages of 300 records, at most 3000 records read
        data = get("https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode({
            "taxonKey": gbif_key, "datasetKey": PLANTNET_DATASET, "mediaType": "StillImage",
            "limit": 300, "offset": offset}))
        if not data or not data["results"]:
            break
        for occ in data["results"]:
            if occ.get("countryCode") == "LB":  # web photos come from outside Lebanon only
                continue
            media = [m for m in occ.get("media", []) if m.get("identifier")]
            if media:
                # Ask for the "m" size of the image instead of the "o" size.
                url = media[0]["identifier"].replace("/image/o/", "/image/m/")
                items.append(dict(id=f"plantnet_{url.rsplit('/', 1)[-1]}", url=url,
                                  license=media[0].get("license", ""), attribution="",
                                  country=occ.get("countryCode", ""), observed=occ.get("eventDate", "")))
        offset += 300
        if data.get("endOfRecords"):
            break
    return items[:wanted]


def fetch(item, folder):
    """Download one image, shrink it to MAX_SIDE and save it as JPEG; return (item, success)."""
    path = folder / f"{item['id']}.jpg"
    if path.exists():  # downloaded in an earlier run
        return item, True
    raw = get(item["url"], as_json=False)
    if raw is None:
        return item, False
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))  # keeps the aspect ratio; never enlarges
        image.save(path, quality=90)
        return item, True
    except Exception:  # not a readable image
        return item, False


def main():
    """Download `wanted` images per species from each source and write web/metadata.csv."""
    wanted = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    species = list(csv.DictReader(open(SELECTED, encoding="utf-8")))
    # iNaturalist filters by place id, so look up the id of Lebanon once.
    place = get("https://api.inaturalist.org/v1/places/autocomplete?q=Lebanon")
    lebanon_place = next(p["id"] for p in place["results"] if p["display_name"].startswith("Lebanon"))
    meta_path = DATA / "metadata.csv"
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, sp in enumerate(species, 1):
        for source in ("inaturalist", "plantnet"):
            folder = DATA / source / sp["folder"]
            folder.mkdir(parents=True, exist_ok=True)
            items = (inat_items(sp["inat_taxon_id"], lebanon_place, wanted) if source == "inaturalist"
                     else plantnet_items(sp["gbif_key"], wanted))
            with ThreadPoolExecutor(4) as pool:  # 4 downloads at a time
                results = list(pool.map(lambda it: fetch(it, folder), items))
            ok = 0
            for item, success in results:
                if success:
                    ok += 1
                    rows.append({"source": source, "species": sp["folder"], **item,
                                 "file": f"{source}/{sp['folder']}/{item['id']}.jpg"})
            print(f"{k:2d}/{len(species)} {sp['folder']:35s} {source:12s} {ok:4d} images", flush=True)
    # One row per saved image (new or already on disk); the file is rewritten in full.
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", meta_path, len(rows), "images")


if __name__ == "__main__":
    main()
