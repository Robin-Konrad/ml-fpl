"""fetches raw  historical player, fixture, and defensive data csv files in "data/raw" folder"""

import os
import io
import requests
import pandas as pd
from config import SEASONS, DEFENSIVE_SEASONS, RAW_PLAYER_DIR, RAW_FIXTURE_DIR, RAW_DEFENSIVE_DIR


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

    # the vaastav github repo does not have defensive CBIT stats which are needed for the new 25/26 defcon points rules so will fetch this from a different github repo
    # (defenders with with at least 10 CBIT get 2 extra points,  midfielders with at least 12 CBIRT get 2 extra points)            
    # CBIT - clearances blocks interecpetions tackles
    # CBIRT - clearances blocks interceptions recoveries tackles

    if not os.path.exists(RAW_DEFENSIVE_DIR):
        os.makedirs(RAW_DEFENSIVE_DIR)

    for season in DEFENSIVE_SEASONS:
        # first get player df with team codes as we will need this to know if they are home or away later
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/refs/heads/main/data/{season}/players/players.csv"
        response = requests.get(url)
        players_df = pd.read_csv(io.StringIO(response.text))  # io.StringIO allows pandas to immediatley read the text without saving to file first

        players_df = players_df[["player_id", "team_code", "position"]]

        # get player match stats and add team code onto it
        url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/refs/heads/main/data/{season}/playermatchstats/playermatchstats.csv"

        response = requests.get(url)

        stats_df = pd.read_csv(io.StringIO(response.text))
        stats_df = stats_df.merge(players_df, left_on="player_id", right_on="player_id", how="left")

        season_path = os.path.join(RAW_DEFENSIVE_DIR, f"{season}_defensive.csv")
        stats_df.to_csv(season_path, index=False)