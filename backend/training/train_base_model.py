"""Trains the base XGBoost model for expected points"""

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from skopt import BayesSearchCV
from skopt.space import Real, Integer
import os
import pickle
from config import BASE_TRAINING_CSV, MODELS_DIR, BASE_MODEL_PATH


def train_base_model():
    training_df = pd.read_csv(BASE_TRAINING_CSV)
    training_df = training_df[training_df["minutes"] > 0].copy()

    # prepare data/features and split using scikitlearn
    features = [
        "opponent_difficulty",
        "team_strength",
        "was_home",
        "position_id",
        "last_6_minutes",
        "last_6_total_points",
        "last_6_expected_goals",
        "last_6_expected_assists",
        "last_6_expected_goals_conceded",
        "last_6_goals_scored",
        "last_6_assists",
        "last_6_clean_sheets",
        "last_6_goals_conceded",
        "last_6_own_goals",
        "last_6_penalties_saved",
        "last_6_penalties_missed",
        "last_6_yellow_cards",
        "last_6_red_cards",
        "last_6_saves",
        "last_6_bonus",
        "last_6_bps",
        "last_6_influence",
        "last_6_threat",
        "last_6_ict_index",
        "last_3_minutes",
        "last_3_total_points",
        "last_3_expected_goals",
        "last_3_expected_assists",
        "last_3_saves",
        "last_3_bps"
    ]

    target = "total_points"

    # give every (season, gameweek) a number where 0 = oldest, highest = newest
    # ngroup sorts by season_id then gameweek
    training_df["slot"] = training_df.groupby(["season_id", "GW"]).ngroup()
    training_df = training_df.sort_values("slot")

    N_TEST = 6  # test set - final 6 gameweeks
    N_VAL = 6   # validation set - the 6 gameweeks before the 6 test set gameweeks

    test_start = training_df["slot"].max() - N_TEST + 1
    val_start = test_start - N_VAL

    test_df = training_df[training_df["slot"] >= test_start]
    val_df = training_df[(training_df["slot"] >= val_start) & (training_df["slot"] < test_start)]

    train_df = training_df[training_df["slot"] < val_start]

    X_train, y_train = train_df[features], train_df[target]
    X_val, y_val = val_df[features], val_df[target]
    X_test, y_test = test_df[features], test_df[target]

    # use BayesSearchCV to find best hyper parameters for the model
    search_space = {
        "max_depth": Integer(3, 10),
        "learning_rate": Real(0.01, 1, "log-uniform"),
        "subsample": Real(0.5, 1.0),
        "colsample_bytree": Real(0.5, 1.0),
        "colsample_bylevel": Real(0.5, 1.0),
        "colsample_bynode": Real(0.5, 1.0),
        "reg_alpha": Real(1e-9, 100, "log-uniform"),
        "reg_lambda": Real(1e-9, 100, "log-uniform"),
        "n_estimators": Integer(50, 5000),
        "min_child_weight": Integer(1, 10),
    }

    xgb_reg = xgb.XGBRegressor(random_state=8, n_jobs=1)

    opt = BayesSearchCV(
        xgb_reg,
        search_space,
        cv=TimeSeriesSplit(n_splits=5),
        n_iter=50,
        scoring="neg_mean_squared_error",
        random_state=8,
        n_jobs=-1
    )

    opt.fit(X_train, y_train)

    # use the best params found along with early stopping rounds to get final model
    model = xgb.XGBRegressor(
        **opt.best_params_,
        random_state=8,
        n_jobs=-1,
        early_stopping_rounds=50
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"mae: {mae}")
    print(f"r2:  {r2}")

    # add the test split back in for the final model
    final_params = {**opt.best_params_, "n_estimators": model.best_iteration + 1}
    final_model = xgb.XGBRegressor(**final_params, random_state=8, n_jobs=-1)

    X_all = pd.concat([X_train, X_val, X_test])
    y_all = pd.concat([y_train, y_val, y_test])
    final_model.fit(X_all, y_all)

    # save model
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    with open(BASE_MODEL_PATH, "wb") as f:
        pickle.dump(final_model, f)