"""Builds the current season dataset used for predictions, from the FPL API and the FPL Core Insights github repo"""

import pandas as pd
import numpy as np
import requests
import os
import io
import time
import json
import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

def run_pipeline(SEASON):
    # rate limiter for parallel api requests
    rate_lock = Lock()
    last_request_time = [0]

    REFRESH_CACHE = True   # true: overwrite cache,   false: read from players cache 

    # MERGE CURRENT SEASON DATA FROM OFFICIAL FPL API AND OLBAUDAY FPL CORE INSIGHTS GITHUB INTO ONE MASTER CSV TO USE SO I HAVE MAXIMUM DATA

    # cache path setup 
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    data_folder = os.path.join(root_dir, "data")
    cache_folder = os.path.join(root_dir, "player_cache")

    if not os.path.exists(data_folder):
        os.makedirs(data_folder)
    if not os.path.exists(cache_folder):
        os.makedirs(cache_folder)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; ml_fpl/1.0; +https://github.com/Robin3880/ml-fpl)"})

    # get static fpl api data for players and current gw
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    fpl_static = session.get(url).json()

    # get last finished gameweek
    last_finished_gw = 0
    for event in fpl_static["events"]:
        if event["finished"]:
            if event["id"] > last_finished_gw:
                last_finished_gw = event["id"]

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

    # get advanced data from github 
    github_url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data/{SEASON}"

    teams_df = pd.DataFrame(fpl_static["teams"])
    code_to_id_dict = dict(zip(teams_df["code"], teams_df["id"]))

    stats_dict = {} # player stats
    match_data_dict = {} # scores and elo etc

    for gw in range(1, last_finished_gw + 1):
        # 1. Get Matches for this GW
        response = session.get(f"{github_url}/By Gameweek/GW{gw}/matches.csv")    
        matches_records = pd.read_csv(io.StringIO(response.text)).to_dict("records")

        for m_row in matches_records:
            if m_row["tournament"] != "prem":    # skip if not a premier league game
                continue
            m_id = m_row.get("match_id")
            match_data_dict[m_id] = {
                "home_id": code_to_id_dict.get(m_row["home_team"]),
                "away_id": code_to_id_dict.get(m_row["away_team"]),
                "home_score": m_row["home_score"],
                "away_score": m_row["away_score"],
                "home_team_elo": m_row["home_team_elo"],
                "away_team_elo": m_row["away_team_elo"],
                "home_xgc": m_row["away_expected_goals_xg"],
                "away_xgc": m_row["home_expected_goals_xg"],
            }

        # get player match stats

        response = session.get(f"{github_url}/By Gameweek/GW{gw}/playermatchstats.csv")
        stats_df = pd.read_csv(io.StringIO(response.text))
        
        # add match stats to dict with triple key:  player id + gw + opponenet id (incase of double gameweek)
        for row in stats_df.to_dict("records"):
            if row["match_id"] not in match_data_dict:   # not a premier league game: skip
                continue

            team = int(players_dict[row["player_id"]]["team_id"])
            match_info = match_data_dict[row["match_id"]]

            h_id = int(match_info["home_id"])
            a_id = int(match_info["away_id"])
            if team == h_id:
                opponent_id = a_id
            else:
                opponent_id = h_id

            key = row["player_id"], gw, int(opponent_id)  
            stats_dict[key] = row
                
    # merge fpl and github data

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
        futures = {executor.submit(fetch_player_data, pid, cache_folder): pid 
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

                # add advanced stats from github
                key = (player_id, gameweek, int(opponent_id))
                adv = stats_dict.get(key, {})
                row["expected_goals"] = adv.get("xg", np.nan)
                row["expected_assists"] = adv.get("xa", np.nan)
                row["clearances"] = adv.get("clearances", np.nan)
                row["blocks"] = adv.get("blocks", np.nan)
                row["interceptions"] = adv.get("interceptions", np.nan)
                row["tackles"] = adv.get("tackles", np.nan)
                row["recoveries"] = adv.get("recoveries", np.nan)
                row["tackles_won"] = adv.get("tackles_won", np.nan)
                row["duels_won"] = adv.get("duels_won", np.nan)
                row["aerial_duels_won"] = adv.get("aerial_duels_won", np.nan)
                row["team_goals_conceded"] = adv.get("team_goals_conceded", np.nan)
                row["headed_clearances"] = adv.get("headed_clearances", np.nan)
                row["duels_lost"] = adv.get("duels_lost", np.nan)
                row["ground_duels_won"] = adv.get("ground_duels_won", np.nan)
                row["fouls_committed"] = adv.get("fouls_committed", np.nan)
                row["sweeper_actions"] = adv.get("sweeper_actions", np.nan)
                row["cbit"] = row["clearances"] + row["blocks"] + row["interceptions"] + row["tackles"]
                row["cbirt"] = row["cbit"] + row["recoveries"]   

                # get team elos and expected goals conceded
                m_info = match_data_dict.get(adv.get("match_id"), {})
                
                if was_home:
                    row["team_elo"] = m_info.get("home_team_elo")
                    row["opponent_elo"] = m_info.get("away_team_elo")
                    row["expected_goals_conceded"] = m_info.get("home_xgc")
                else:
                    row["team_elo"] = m_info.get("away_team_elo")
                    row["opponent_elo"] = m_info.get("home_team_elo")
                    row["expected_goals_conceded"] = m_info.get("away_xgc")

                rows.append(row)

    df_master = pd.DataFrame(rows)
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
            "clearances",
            "blocks",
            "interceptions",
            "tackles",
            "recoveries",           
            "tackles_won",       
            "headed_clearances", 
            "duels_won",          
            "duels_lost",        
            "ground_duels_won",  
            "aerial_duels_won",   
            "fouls_committed",   
            "sweeper_actions",    
            "team_goals_conceded"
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
        "clearances",
        "blocks",
        "interceptions",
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
    output_path = os.path.join(data_folder, f"master_{SEASON}_data.csv")
    df_master.to_csv(output_path, index=False)