"""Builds the current season dataset used for predictions, from the FPL API"""

import pandas as pd
import requests
import os
import time
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from config import REFRESH_CACHE, LIVE_DIR, PLAYER_CACHE_DIR, MASTER_CSV

def run_pipeline():
    # rate limiter for parallel api requests
    rate_lock = Lock()
    last_request_time = [0]

    # BUILD ONE MASTER CSV OF CURRENT SEASON DATA FROM THE OFFICIAL FPL API

    if not os.path.exists(LIVE_DIR):
        os.makedirs(LIVE_DIR)
    if not os.path.exists(PLAYER_CACHE_DIR):
        os.makedirs(PLAYER_CACHE_DIR)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; ml_fpl/1.0; +https://github.com/Robin3880/ml-fpl)"})

    # get static fpl api data for players and current gw
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    fpl_static = session.get(url).json()

    players_dict = {}   
    for player in fpl_static["elements"]:
        players_dict[player["id"]] = {
            "name": player["web_name"],
            "team_id": player["team"],
            "position": player["element_type"],
        }

    # get fpl fixtures data for team strengths and context
    fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"
    fixtures = session.get(fixtures_url).json()

    fixture_dict = {}
    for fixture in fixtures:
        fixture_dict[fixture["id"]] = {
            "h_team": fixture["team_h"],
            "a_team": fixture["team_a"],
            "h_diff": fixture["team_h_difficulty"],
            "a_diff": fixture["team_a_difficulty"],
            "gw": fixture["event"]
        }

    def fetch_player_data(player_id, cache_folder):
        cache_file = os.path.join(cache_folder, f"player_{player_id}.json")
        
        if not REFRESH_CACHE and os.path.exists(cache_file):
            with open(cache_file, "r") as f:
                return player_id, json.load(f)
        else:
            with rate_lock:  # only one thread can access at time
                time_since_last = time.time() - last_request_time[0]
                if time_since_last < 0.01:  # limit to request every 0.01s
                    time.sleep(0.01 - time_since_last)  # wait remaining time
                last_request_time[0] = time.time()  

            response = session.get(f"https://fantasy.premierleague.com/api/element-summary/{player_id}/")
            history_data = response.json()
            with open(cache_file, "w") as f:
                json.dump(history_data, f)
            return player_id, history_data

    # fetch players in parrallel
    rows = []
    with ThreadPoolExecutor(max_workers=10) as executor:

        # create futures dict:  {Future object (promise for async task) : player_id}
        futures = {executor.submit(fetch_player_data, pid, PLAYER_CACHE_DIR): pid 
                for pid in players_dict.keys()}   
        
        for future in futures:
            player_id, history_data = future.result()
            data = players_dict[player_id]
            
            for match in history_data["history"]:
                gameweek = match["round"]
                fixture_id = match["fixture"]
                opponent_id = match["opponent_team"]
                was_home = match["was_home"]
                
                row = {   # data needed from fpl api
                    "name": data["name"],
                    "player_id": player_id,
                    "team_id": data["team_id"],
                    "position": data["position"],
                    "gameweek": gameweek,
                    "kickoff_time": match["kickoff_time"],
                    "was_home": 1 if was_home else 0,
                    "opponent_id": opponent_id,
                    "value": match["value"],
                    "total_points": match["total_points"],
                    "defensive_contribution": match["defensive_contribution"],
                    "minutes": match["minutes"],
                    "goals_scored": match["goals_scored"],
                    "assists": match["assists"],
                    "clean_sheets": match["clean_sheets"],
                    "goals_conceded": match["goals_conceded"], 
                    "own_goals": match["own_goals"],
                    "penalties_saved": match["penalties_saved"],
                    "penalties_missed": match["penalties_missed"],
                    "yellow_cards": match["yellow_cards"],
                    "red_cards": match["red_cards"],
                    "saves": match["saves"],
                    "bonus": match["bonus"],
                    "bps": match["bps"],
                    "influence": match["influence"],
                    "creativity": match["creativity"],
                    "threat": match["threat"],
                    "ict_index": match["ict_index"],
                }
                
                # get strengths
                f_info = fixture_dict[fixture_id]
                if was_home:
                    # a_diff represents the difficulty for the away team, so the home teams strenght,  etc
                    row["team_strength"] = f_info["a_diff"]    
                    row["opponent_strength"] = f_info["h_diff"]
                else:
                    row["opponent_strength"] = f_info["a_diff"]
                    row["team_strength"] = f_info["h_diff"]

                # expected and defensive stats  (the api returns expected stats as strings)
                row["expected_goals"] = float(match["expected_goals"])
                row["expected_assists"] = float(match["expected_assists"])
                row["expected_goals_conceded"] = float(match["expected_goals_conceded"])
                row["clearances_blocks_interceptions"] = match["clearances_blocks_interceptions"]
                row["tackles"] = match["tackles"]
                row["recoveries"] = match["recoveries"]
                row["cbit"] = row["clearances_blocks_interceptions"] + row["tackles"]
                row["cbirt"] = row["cbit"] + row["recoveries"]

                rows.append(row)

    df_master = pd.DataFrame(rows)

    # remove defcon points
    threshold = df_master["position"].map({2: 10, 3: 12, 4: 12})
    df_master.loc[df_master["defensive_contribution"] >= threshold, "total_points"] -= 2

    # sort rows
    df_master["kickoff_time"] = pd.to_datetime(df_master["kickoff_time"])
    df_master = df_master.sort_values(by=["player_id", "gameweek", "kickoff_time"])

    # calculate rolling stats
    last_6_metrics = [
            "minutes", 
            "total_points", 
            "expected_goals", 
            "expected_assists", 
            "expected_goals_conceded",
            "goals_scored", 
            "assists", 
            "clean_sheets", 
            "goals_conceded",
            "own_goals", 
            "penalties_saved", 
            "penalties_missed",
            "yellow_cards", 
            "red_cards", 
            "saves", 
            "bonus", 
            "bps",
            "influence", 
            "threat", 
            "ict_index",
            "cbit",
            "cbirt",
            "clearances_blocks_interceptions",
            "tackles",
            "recoveries"
        ]

    last_3_metrics = [   
        "minutes",         
        "total_points",     
        "expected_goals",  
        "expected_assists", 
        "saves",           
        "bps",
        "cbit",
        "cbirt",
        "clearances_blocks_interceptions",
        "tackles",
        "recoveries",
    ]

    # Calculate Rolling 6
    for metric in last_6_metrics:
        df_master[f"last_6_{metric}"] = df_master.groupby("player_id")[metric].transform(
            lambda x: x.rolling(window=6, min_periods=1).sum()
        )

    # Calculate Rolling 3
    for metric in last_3_metrics:
        df_master[f"last_3_{metric}"] = df_master.groupby("player_id")[metric].transform(
            lambda x: x.rolling(window=3, min_periods=1).sum()
        )

    # save master data csv
    df_master.to_csv(MASTER_CSV, index=False)