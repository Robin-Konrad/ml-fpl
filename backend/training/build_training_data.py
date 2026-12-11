"""Uses the raw historical data to builds the training datasets for the XGBoost base and defensive models."""

import pandas as pd
import os
import numpy as np
from config import RAW_PLAYER_DIR, RAW_FIXTURE_DIR, TRAINING_DIR, BASE_TRAINING_CSV, DEFENSIVE_TRAINING_CSV


def build_base_training_data():
    if not os.path.exists(TRAINING_DIR):
        os.makedirs(TRAINING_DIR)

    # add past seasons data to one dataframe
    df = pd.DataFrame()
    all_seasons = []

    for filename in os.listdir(RAW_PLAYER_DIR):
        # get season player data df and add season id
        file_path = os.path.join(RAW_PLAYER_DIR, filename)
        season_df = pd.read_csv(file_path, on_bad_lines="skip")
        season_id = filename.replace(".csv", "")
        season_df["season_id"] = season_id

        # add fixture difficulty
        file_path = os.path.join(RAW_FIXTURE_DIR, f"{season_id}_fixtures.csv")
        fixtures_df = pd.read_csv(file_path)
        fixtures_df = fixtures_df[["id", "team_h_difficulty", "team_a_difficulty"]]

        season_df = season_df.merge(fixtures_df, left_on="fixture", right_on="id", how="left")
        season_df["opponent_strength"] = np.where(season_df["was_home"] == True, season_df["team_h_difficulty"], season_df["team_a_difficulty"])
        season_df["team_strength"] = np.where(season_df["was_home"] == True, season_df["team_a_difficulty"], season_df["team_h_difficulty"])
        season_df.drop(columns=["id", "team_h_difficulty", "team_a_difficulty"], inplace=True)

        all_seasons.append(season_df)

    df = pd.concat(all_seasons, ignore_index=True)

    # clean up
    df = df.drop_duplicates(subset=["season_id", "element", "fixture"], keep="first")
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"])
    df["player_season_id"] = df["element"].astype(str) + "_" + df["season_id"]  # create unique player-season id for each season
    pos_map = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
    df["position_id"] = df["position"].map(pos_map)   # change position strings to int

    # remove the 2 defcon points from this base model training dataset
    threshold = df["position"].map({"DEF": 10, "MID": 12, "FWD": 12})
    df.loc[df["defensive_contribution"] >= threshold, "total_points"] -= 2

    # get rolling totals,   last 3  and last 6
    df = df.sort_values(by=["player_season_id", "kickoff_time"])
    grouped = df.groupby("player_season_id")

    metrics = [
        "minutes", "total_points", 
        "expected_goals", "expected_assists", "expected_goals_conceded",
        "goals_scored", "assists", "clean_sheets", "goals_conceded",
        "own_goals", "penalties_saved", "penalties_missed",
        "yellow_cards", "red_cards", "saves", "bonus", "bps",
        "influence", "creativity", "threat", "ict_index"
    ]

    key_metrics = [   # will be used to get recent form
        "minutes",         
        "total_points",     
        "expected_goals",  
        "expected_assists", 
        "saves",           
        "bps"
    ]

    for metric in metrics:
        rolling_df = grouped[metric].rolling(window=6, min_periods=1, closed="left").sum()    # closed left removes the current row from calculation so you only get average of past 6

        df[f"last_6_{metric}"] = rolling_df.droplevel(0)   # remove multi index

    for metric in key_metrics:
        rolling_df = grouped[metric].rolling(window=3, min_periods=1, closed="left").sum()    # closed left removes the current row from calculation so you only get average of past 6

        df[f"last_3_{metric}"] = rolling_df.droplevel(0)   # remove multi index

    df = df[df["minutes"] > 0] # remove rows with no minutes played

    df.to_csv(BASE_TRAINING_CSV, index=False)


def build_defensive_training_data():
    if not os.path.exists(TRAINING_DIR):
        os.makedirs(TRAINING_DIR)

    # prepare defensive contributions data for seperate model
    df = pd.DataFrame()
    all_seasons = []

    for filename in os.listdir(RAW_PLAYER_DIR):
        # get season player data df and add season id
        file_path = os.path.join(RAW_PLAYER_DIR, filename)
        season_df = pd.read_csv(file_path, on_bad_lines="skip")
        season_id = filename.replace(".csv", "")

        if season_id < "2025-26":   # defensive stats only exist from 2025-26 onwards in vaastavs repo
            continue

        season_df["season_id"] = season_id

        # add fixture difficulty
        file_path = os.path.join(RAW_FIXTURE_DIR, f"{season_id}_fixtures.csv")
        fixtures_df = pd.read_csv(file_path)
        fixtures_df = fixtures_df[["id", "team_h_difficulty", "team_a_difficulty"]]

        season_df = season_df.merge(fixtures_df, left_on="fixture", right_on="id", how="left")
        season_df["opponent_strength"] = np.where(season_df["was_home"] == True, season_df["team_h_difficulty"], season_df["team_a_difficulty"])
        season_df["team_strength"] = np.where(season_df["was_home"] == True, season_df["team_a_difficulty"], season_df["team_h_difficulty"])
        season_df.drop(columns=["id", "team_h_difficulty", "team_a_difficulty"], inplace=True)

        all_seasons.append(season_df)

    df = pd.concat(all_seasons, ignore_index=True)

    # clean up
    df = df.drop_duplicates(subset=["season_id", "element", "fixture"], keep="first")
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"])
    df["player_season_id"] = df["element"].astype(str) + "_" + df["season_id"]  # create unique player-season id for each season
    pos_map = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
    df["position_id"] = df["position"].map(pos_map)   # change position strings to int
    df = df[(df["position_id"] == 2) | (df["position_id"] == 3)]
    df = df.dropna(subset=["opponent_strength", "team_strength"])

    # add cbit (for defenders) and cbirt (for midfielders and forwards) as features
    df["cbit"] = (
        df["clearances_blocks_interceptions"] + 
        df["tackles"]
    )
    df["cbirt"] = df["cbit"] + df["recoveries"]

    # get rolling totals,   last 3  and last 6
    df = df.sort_values(by=["player_season_id", "kickoff_time"])
    grouped = df.groupby("player_season_id")

    metrics = [
        "cbit",
        "cbirt",
        "clearances_blocks_interceptions",
        "tackles",
        "recoveries",         
        "minutes",   
        "goals_conceded"
    ]

    key_metrics = [   # will be used to get recent form
        "cbit",
        "cbirt",
        "clearances_blocks_interceptions",
        "tackles",
        "recoveries",
        "minutes"
    ]

    for metric in metrics:
        rolling_df = grouped[metric].rolling(window=6, min_periods=1, closed="left").sum()    # closed left removes the current row from calculation so you only get average of past 6

        df[f"last_6_{metric}"] = rolling_df.droplevel(0)   # remove multi index

    for metric in key_metrics:
        rolling_df = grouped[metric].rolling(window=3, min_periods=1, closed="left").sum()    # closed left removes the current row from calculation so you only get average of past 6

        df[f"last_3_{metric}"] = rolling_df.droplevel(0)   # remove multi index

    df.to_csv(DEFENSIVE_TRAINING_CSV, index=False)