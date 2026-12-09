import pandas as pd
import numpy as np
import requests
import os
import pickle
import io
import gc
from classes.player import Player 
from classes.fixture import Fixture

def generate_predictions(SEASON="2026-2027", OFFSEASON_DEMO_MODE=False):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    data_folder = os.path.join(root_dir, "data")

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

    # make a dict converting team id to elo for current gameweek,  and a dict for storing players by team later
    current_team_elos = {}
    url = f"https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/refs/heads/main/data/{SEASON}/By Gameweek/GW{current_gw}/teams.csv"
    response = session.get(url)
    df = pd.read_csv(io.StringIO(response.text))
    current_team_elos = dict(zip(df["id"], df["elo"]))
    player_dict_by_team = {team_id: {} for team_id in df["id"]}
    del df  # free memory immediately
    gc.collect()

    # for each player, create Player class instance  
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    data = session.get(url).json()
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
            home_fixture = Fixture(f["team_a_difficulty"], f["team_h_difficulty"], current_team_elos[h_id], current_team_elos[a_id], 1)
            away_fixture = Fixture(f["team_h_difficulty"], f["team_a_difficulty"], current_team_elos[a_id], current_team_elos[h_id], 0)

            for player in player_dict_by_team[h_id]:
                player_dict_by_team[h_id][player].fixtures[i].append(home_fixture)

            for player in player_dict_by_team[a_id]:
                player_dict_by_team[a_id][player].fixtures[i].append(away_fixture)

    # load in master df
    df_path = os.path.join(data_folder, f"master_{SEASON}_data.csv")
    df = pd.read_csv(df_path) 

    # reduce dataframe to only current state of player 
    df = df.sort_values("gameweek").groupby("player_id").tail(1).set_index("player_id")

    # get models I created
    with open("models/fpl_xgboost.pkl", "rb") as f:
        base_model = pickle.load(f)

    with open("models/fpl_defcon_xgboost.pkl", "rb") as f:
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
                player.last_6 = {m: 0.0 for m in last_6_metrics}
                player.last_3 = {m: 0.0 for m in last_3_metrics}

            player.predict_points(base_model, defcon_model)
            player.gw_xp = [0.0 if pd.isna(x) or np.isinf(x) else float(x) for x in player.gw_xp]
    return player_list, current_gw