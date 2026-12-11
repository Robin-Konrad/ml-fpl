"""fetches raw  historical player and fixture data csv files in "data/raw" folder"""

import os
import requests
from config import SEASONS, RAW_PLAYER_DIR, RAW_FIXTURE_DIR


def fetch_historical_data():
    if not os.path.exists(RAW_PLAYER_DIR):  
        os.makedirs(RAW_PLAYER_DIR)
    if not os.path.exists(RAW_FIXTURE_DIR):
        os.makedirs(RAW_FIXTURE_DIR)

    # fetch historical data and create csv for each season
    for season in SEASONS:
        # get player data
        url = f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/gws/merged_gw.csv"

        season_path = os.path.join(RAW_PLAYER_DIR, f"{season}.csv")
        response = requests.get(url)

        with open(season_path, "w", encoding="utf-8") as f:
            f.write(response.text)

        # get fixture data so we can add fixture difficulties
        fixtures_url = f"https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/fixtures.csv"

        fixtures_path = os.path.join(RAW_FIXTURE_DIR, f"{season}_fixtures.csv")
        fixtures_response = requests.get(fixtures_url)

        with open(fixtures_path, "w", encoding="utf-8") as f:
            f.write(fixtures_response.text)