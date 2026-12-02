"""Count available web images per species, to choose the 20 species for the flora study.

For each species folder in the professor's Lebanon dataset (zip), this script looks up:
  * Lebanon images: train / test counts from the zip listing
  * iNaturalist: research-grade observations with photos, outside Lebanon
  * Pl@ntNet: GBIF occurrences with images in the "Pl@ntNet observations" dataset,
    outside Lebanon
It writes flora/data/species_counts.csv. Only species names are sent to the two APIs.
"""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ZIP = Path(__file__).resolve().parents[3] / "wetransfer_data_dany_2026-11-20_1347.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "species_counts.csv"
PLANTNET_DATASET = "7a3679ef-5582-4aaa-81f0-8c2545cafc81"  # GBIF "Pl@ntNet observations"
HEADERS = {"User-Agent": "EECE648-course-project/1.0"}

# Folder names that need a cleaned or accepted name for the web lookups.
SYNONYMS = {
    "Conzya (Erigeron) canadense": "Erigeron canadensis",
    "Inula viscosa": "Dittrichia viscosa",
    "Lapsana communis L": "Lapsana communis",
    "Sambucus ebulus L": "Sambucus ebulus",
    "Picris echioides": "Helminthotheca echioides",
    "Mentha sylvestris": "Mentha longifolia",
    "Rhamnus catharticus": "Rhamnus cathartica",
    "Robinia pseudo-acacia": "Robinia pseudoacacia",
    "Ptilostemon diacantha diacantha": "Ptilostemon diacantha",
    "Bupleurum linearifolium irregulare": "Bupleurum linearifolium",
    "Acer tauricolum": "Acer tauricola",
}


def get_json(url, tries=4):
    """GET url with retries; return the parsed JSON, or None if all tries fail."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                return json.load(r)
        except Exception:  # network hiccup or rate limit: back off and retry
            time.sleep(2 + 3 * attempt)
    return None


def query_name(folder):
    """Name to search for a Lebanon folder: its accepted name, or the folder name with spaces cleaned."""
    if folder in SYNONYMS:
        return SYNONYMS[folder]
    if "intermedia" in folder and folder.startswith("Lavandula"):  # any Lavandula ... intermedia folder
        return "Lavandula intermedia"
    return re.sub(r"\s+", " ", folder).strip()


def inat_counts(name, lebanon_place):
    """Return (iNaturalist taxon id, taxon name, research-grade observations with photos outside Lebanon)."""
    taxa = get_json("https://api.inaturalist.org/v1/taxa?" + urllib.parse.urlencode(
        {"q": name, "rank": "species,hybrid", "per_page": 5}))
    time.sleep(1.0)  # about one request per second
    if not taxa or not taxa["results"]:
        return None, None, 0
    # Prefer an exact name match; otherwise take the first search result.
    exact = [t for t in taxa["results"] if t["name"].lower() == name.lower()]
    taxon = (exact or taxa["results"])[0]
    # per_page = 0: only the total count is needed.
    obs = get_json("https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(
        {"taxon_id": taxon["id"], "quality_grade": "research", "photos": "true",
         "not_in_place": lebanon_place, "per_page": 0}))
    time.sleep(1.0)
    return taxon["id"], taxon["name"], (obs or {}).get("total_results", 0)


def plantnet_counts(name):
    """Return (GBIF taxon key, Pl@ntNet occurrences with images outside Lebanon, same inside Lebanon)."""
    match = get_json("https://api.gbif.org/v1/species/match?" + urllib.parse.urlencode({"name": name}))
    if not match or "usageKey" not in match:
        return None, 0, 0
    key = match.get("acceptedUsageKey", match["usageKey"])  # use the accepted taxon if name is a synonym
    base = {"taxonKey": key, "datasetKey": PLANTNET_DATASET, "mediaType": "StillImage", "limit": 0}  # counts only
    total = (get_json("https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode(base)) or {}).get("count", 0)
    lebanon = (get_json("https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode(
        {**base, "country": "LB"})) or {}).get("count", 0)
    return key, total - lebanon, lebanon


def main():
    """Count Lebanon, iNaturalist and Pl@ntNet images for every species folder; write species_counts.csv."""
    names = zipfile.ZipFile(ZIP).namelist()
    # Zip entries look like "train_.../<species>/<file>" or "test_.../<species>/<file>".
    lebanon = Counter()  # (split, species folder) -> number of images
    for n in names:
        parts = n.split("/")
        if len(parts) == 3 and parts[2]:
            lebanon[(parts[0].split("_")[0], parts[1])] += 1
    folders = sorted({f for _, f in lebanon})

    # iNaturalist filters by place id, so look up the id of Lebanon once.
    place = get_json("https://api.inaturalist.org/v1/places/autocomplete?q=Lebanon")
    lebanon_place = next(p["id"] for p in place["results"] if p["display_name"].startswith("Lebanon"))
    print("iNaturalist place id for Lebanon:", lebanon_place, flush=True)

    rows = []
    for k, folder in enumerate(folders, 1):
        name = query_name(folder)
        taxon_id, inat_name, inat_n = inat_counts(name, lebanon_place)
        gbif_key, plantnet_n, plantnet_lb = plantnet_counts(name)
        rows.append(dict(folder=folder, query_name=name, lebanon_train=lebanon[("train", folder)],
                         lebanon_test=lebanon[("test", folder)], inat_taxon_id=taxon_id,
                         inat_name=inat_name, inat_obs=inat_n, gbif_key=gbif_key,
                         plantnet_obs=plantnet_n, plantnet_in_lebanon=plantnet_lb))
        print(f"{k:3d}/{len(folders)} {folder:40s} inat={inat_n:>7} plantnet={plantnet_n:>7}", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
