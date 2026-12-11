"""generate predicitons for each player using the XGBoost models"""

import pandas as pd
import numpy as np
import requests
import os
import pickle
from app.classes.player import Player 
from app.classes.fixture import Fixture
from config import OFFSEASON_DEMO_MODE, MASTER_CSV, BASE_MODEL_PATH, DEFENSIVE_MODEL_PATH

def generate_predictions():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; ml_fpl/1.0; +https://github.com/Robin3880/ml-fpl)",
    })

    # set current gw
    current_gw = 0
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    data = session.get(url).json()
    for event in data["events"]:
        if event.get("is_current") is True:
            current_gw = event["id"]
            break
    
    # DEMO MODE OVERRIDE
    # set to GW 34 during the Premier League off season so there are always 5 fixtures left (up to last gamweek 38) to demo the models
    if OFFSEASON_DEMO_MODE:
        current_gw = 34

    # for each player, create Player class instance  
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    data = session.get(url).json()
    player_dict_by_team = {team["id"]: {} for team in data["teams"]}  # dict for storing players by team
    for player in data["elements"]:
        player_dict_by_team[player["team"]][player["id"]] = Player(player)

    # get next 5 gamweek fixtures,  for each fixture add to all players from that team
    url = "https://fantasy.premierleague.com/api/fixtures/"
    data = session.get(url).json()
    for f in data:
        if f["event"] and f["event"] >= current_gw and f["event"] - current_gw < 5:
            i = f["event"] - current_gw
            h_id = f["team_h"]
            a_id = f["team_a"]
            home_fixture = Fixture(f["team_a_difficulty"], f["team_h_difficulty"], 1)
            away_fixture = Fixture(f["team_h_difficulty"], f["team_a_difficulty"], 0)

            for player in player_dict_by_team[h_id]:
                player_dict_by_team[h_id][player].fixtures[i].append(home_fixture)

            for player in player_dict_by_team[a_id]:
                player_dict_by_team[a_id][player].fixtures[i].append(away_fixture)

    # load in master df
    df = pd.read_csv(MASTER_CSV) 

    # reduce dataframe to only current state of player 
    df = df.sort_values("kickoff_time").groupby("player_id").tail(1).set_index("player_id")

    # get models I created
    with open(BASE_MODEL_PATH, "rb") as f:
        base_model = pickle.load(f)

    with open(DEFENSIVE_MODEL_PATH, "rb") as f:
        defcon_model = pickle.load(f)

    # define metrics used for predictions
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

    # for each player"s fixture predict points
    player_list = []
    for team_id in player_dict_by_team:
        for p_id in player_dict_by_team[team_id]:
            player = player_dict_by_team[team_id][p_id]
            player_list.append(player)
            if p_id in df.index:
                stat_row = df.loc[p_id]
                player.last_6 = {m: float(stat_row[f"last_6_{m}"]) for m in last_6_metrics}
                player.last_3 = {m: float(stat_row[f"last_3_{m}"]) for m in last_3_metrics}
            else:
                # new player with no stats
                player.last_6 = {m: np.nan for m in last_6_metrics}
                player.last_3 = {m: np.nan for m in last_3_metrics}

            player.predict_points(base_model, defcon_model)
            player.gw_xp = [0.0 if pd.isna(x) or np.isinf(x) else float(x) for x in player.gw_xp]
    return player_list, current_gw