import pandas as pd
import requests
import os
import time

# ==============================
# CONFIG
# ==============================

# Get FREE API key from:
# https://www.geoapify.com/

API_KEY = "1ee988bb8d1a4ac68838331dcc3d16bc"

# Faster + safer delay
REQUEST_DELAY = 0.1

# Save every N rows
SAVE_EVERY = 20

# ==============================
# FILE PATH
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "facilities_main.csv")

print("🔍 Loading dataset...")

df = pd.read_csv(CSV_PATH)

# ==============================
# CREATE COLUMNS IF MISSING
# ==============================

if "lat" not in df.columns:
    df["lat"] = None

if "lng" not in df.columns:
    df["lng"] = None

# ==============================
# CACHE TO AVOID DUPLICATE API CALLS
# ==============================

location_cache = {}

# ==============================
# STATS
# ==============================

success_count = 0
failed_count = 0
skipped_count = 0

print(f"\n🌍 Starting coordinate lookup for {len(df)} facilities...")
print("⚡ Using Geoapify Fast Geocoding API\n")

# ==============================
# MAIN LOOP
# ==============================

for index, row in df.iterrows():

    # --------------------------------
    # Skip rows that already have coords
    # --------------------------------

    if pd.notna(row.get("lat")) and pd.notna(row.get("lng")):
        skipped_count += 1
        continue

    # --------------------------------
    # Build safer/faster query
    # --------------------------------

    city = str(row.get("address_city", "")).strip()
    region = str(row.get("address_stateorregion", "")).strip()

    # Only use city + region
    # MUCH faster + more reliable
    query = f"{city}, {region}, Ghana"

    query = (
        query.replace("nan", "")
        .replace(",,", ",")
        .strip(", ")
    )

    # --------------------------------
    # Skip empty queries
    # --------------------------------

    if query == "":
        print(f"⚠️ Empty query at row {index}")
        failed_count += 1
        continue

    # --------------------------------
    # USE CACHE
    # --------------------------------

    if query in location_cache:

        lat, lng = location_cache[query]

        df.at[index, "lat"] = lat
        df.at[index, "lng"] = lng

        success_count += 1

        print(f"⚡ Cached: {query} -> {lat:.4f}, {lng:.4f}")

        continue

    # --------------------------------
    # API REQUEST
    # --------------------------------

    try:

        url = (
            f"https://api.geoapify.com/v1/geocode/search"
            f"?text={query}"
            f"&apiKey={API_KEY}"
        )

        response = requests.get(url, timeout=10)

        # Handle bad response
        if response.status_code != 200:

            print(
                f"❌ API Error {response.status_code} for: {query}"
            )

            failed_count += 1

            time.sleep(2)

            continue

        data = response.json()

        features = data.get("features", [])

        # --------------------------------
        # If location found
        # --------------------------------

        if len(features) > 0:

            coords = features[0]["geometry"]["coordinates"]

            lng = coords[0]
            lat = coords[1]

            # Save in dataframe
            df.at[index, "lat"] = lat
            df.at[index, "lng"] = lng

            # Save in cache
            location_cache[query] = (lat, lng)

            success_count += 1

            print(
                f"✅ Found: {query} -> "
                f"{lat:.4f}, {lng:.4f}"
            )

        else:

            failed_count += 1

            print(f"❌ Not found: {query}")

    except Exception as e:

        failed_count += 1

        print(f"⚠️ Error for {query}: {e}")

        # Wait slightly longer after error
        time.sleep(2)

    # --------------------------------
    # SAVE PROGRESS
    # --------------------------------

    if index % SAVE_EVERY == 0:

        df.to_csv(CSV_PATH, index=False)

        print(f"💾 Progress saved at row {index}")

    # --------------------------------
    # SMALL DELAY
    # --------------------------------

    time.sleep(REQUEST_DELAY)

# ==============================
# FINAL SAVE
# ==============================

df.to_csv(CSV_PATH, index=False)

# ==============================
# SUMMARY
# ==============================

print("\n🎉 DONE!")

print(f"✅ Success: {success_count}")
print(f"❌ Failed: {failed_count}")
print(f"⏭️ Skipped Existing: {skipped_count}")

print("\n💾 facilities_main.csv updated successfully.")