"""Trains the multi output XGBoost model for expected defensive contribution metrics"""

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.base import clone
from skopt import BayesSearchCV
from sklearn.multioutput import MultiOutputRegressor
from skopt.space import Real, Integer
import os
import pickle
from config import DEFENSIVE_TRAINING_CSV, MODELS_DIR, DEFENSIVE_MODEL_PATH


def train_defensive_model():
    training_df = pd.read_csv(DEFENSIVE_TRAINING_CSV)
    training_df = training_df[training_df["minutes"] > 0].copy()

    # prepare data/features and split using scikitlearn
    features = [
        "opponent_difficulty",
        "team_strength",
        "was_home",
        "position_id",
        "last_6_cbit",
        "last_6_cbirt",
        "last_6_clearances",
        "last_6_blocks",
        "last_6_interceptions",
        "last_6_tackles",
        "last_6_recoveries",
        "last_6_minutes",
        "last_6_tackles_won",
        "last_6_headed_clearances",
        "last_6_duels_won",
        "last_6_duels_lost",
        "last_6_ground_duels_won",
        "last_6_aerial_duels_won",
        "last_6_fouls_committed",
        "last_6_sweeper_actions",
        "last_6_goals_conceded",
        "last_6_team_goals_conceded",
        "last_3_cbit",
        "last_3_cbirt",
        "last_3_clearances",
        "last_3_blocks",
        "last_3_interceptions",
        "last_3_tackles",
        "last_3_recoveries",
        "last_3_minutes"
    ]

    targets = ["cbit", "recoveries"]

    # sort by kickoff time
    training_df["kickoff_dt"] = pd.to_datetime(training_df["kickoff_time"], errors="coerce")
    training_df = training_df.dropna(subset=["kickoff_dt"]).sort_values("kickoff_dt", kind="mergesort")

    TEST_WEEKS = 6  # test set - all kickoffs within final 6 weeks
    test_cutoff = training_df["kickoff_dt"].max() - pd.Timedelta(weeks=TEST_WEEKS)
    test_df = training_df[training_df["kickoff_dt"] >= test_cutoff]

    train_df = training_df[training_df["kickoff_dt"] < test_cutoff]

    X_train, y_train = train_df[features], train_df[targets]
    X_test, y_test = test_df[features], test_df[targets]

    # use BayesSearchCV to find best hyper parameters for the model
    search_space = {
        "estimator__max_depth": Integer(3, 10),
        "estimator__learning_rate": Real(0.01, 0.3, "log-uniform"),
        "estimator__subsample": Real(0.5, 1.0),
        "estimator__colsample_bytree": Real(0.5, 1.0),
        "estimator__colsample_bylevel": Real(0.5, 1.0),
        "estimator__colsample_bynode": Real(0.5, 1.0),
        "estimator__reg_alpha": Real(1e-9, 100, "log-uniform"),
        "estimator__reg_lambda": Real(1e-9, 100, "log-uniform"),
        "estimator__n_estimators": Integer(100, 5000),
        "estimator__min_child_weight": Integer(1, 10),
    }

    # use count poisson as its better for what we are predicitng (counts of tackles, clearences etc)
    xgb_reg = xgb.XGBRegressor(objective='count:poisson', random_state=8, n_jobs=1)  # handle multiple targets (cbit and recoveries)

    multi_output_model = MultiOutputRegressor(xgb_reg)

    opt = BayesSearchCV(
        multi_output_model,
        search_space,
        cv=TimeSeriesSplit(n_splits=5),
        n_iter=50,
        scoring="neg_mean_absolute_error",
        random_state=8,
        n_jobs=-1
    )

    opt.fit(X_train, y_train)

    # use the best params found to get model
    best_params = {k.replace('estimator__', ''): v for k, v in opt.best_params_.items()}

    model = xgb.XGBRegressor(
        **best_params,
        objective='count:poisson',
        random_state=8,
        n_jobs=-1,
    )

    model = MultiOutputRegressor(model)

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"mae: {mae}")
    print(f"r2:  {r2}")

    # add the test split back in for the final model
    final_model = clone(model)
    final_model.fit(pd.concat([X_train, X_test]), pd.concat([y_train, y_test]))

    # save model
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    with open(DEFENSIVE_MODEL_PATH, "wb") as f:
        pickle.dump(final_model, f)