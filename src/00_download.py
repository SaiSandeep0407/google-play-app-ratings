"""Step 0: download and extract the Google Play Store apps dataset from Kaggle API."""
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

URL = "https://www.kaggle.com/api/v1/datasets/download/lava18/google-play-store-apps"
OUT = RAW / "a6_play.zip"
CSV_OUT = RAW / "googleplaystore.csv"

if CSV_OUT.exists():
    print("Raw CSV already present, skipping download.")
    raise SystemExit(0)

print(f"Downloading from {URL} ...")
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=600) as resp:
    print(f"HTTP {resp.status}: {resp.headers.get('Content-Type', 'unknown')}")
    data = resp.read()

print(f"Writing {len(data)} bytes to {OUT}...")
with open(OUT, "wb") as f:
    f.write(data)

print("Extracting googleplaystore.csv...")
with zipfile.ZipFile(OUT, "r") as zf:
    names = zf.namelist()
    print(f"Zip contents: {names}")
    if "googleplaystore.csv" not in names:
        raise FileNotFoundError("googleplaystore.csv not found in zip")
    with zf.open("googleplaystore.csv") as src, open(CSV_OUT, "wb") as dst:
        dst.write(src.read())

OUT.unlink(missing_ok=True)
print(f"Wrote {CSV_OUT} ({CSV_OUT.stat().st_size / 1e6:.1f} MB)")
print("Download and extraction complete.")
