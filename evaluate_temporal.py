# evaluate_temporal.py
"""Leakage-free, temporal evaluation of the NFL prediction models.

The repo's headline 65.6% accuracy comes from a *random* train/test split, which is
optimistic for a time-series problem. This script evaluates the same models the way
they would actually be used: train on past seasons, validate on the next, and test on
the most recent unseen seasons. It also fits the regression scaler on the training
data only (the original fit it on the full dataset).

Crucially, it reports the model against two baselines on the same test seasons:
  * always pick the home team (~57% historically), and
  * pick the Vegas favorite,
because the Vegas line is itself a model feature. Beating the favorite baseline is the
real bar; merely matching it means the model mostly reflects the market.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from data_loading import load_and_clean_data, load_teams_data
from feature_engineering import (
    compute_team_rolling_averages,
    compute_streaks_and_last5,
    calculate_head_to_head,
    add_rest_days_features,
    final_feature_engineering,
)
from elo_system import calculate_elo_ratings

TRAIN_END = 2019   # seasons < 2019 train
VAL_END = 2021     # 2019-2020 validate (early stopping)
# seasons >= 2021 are the held-out test set


def build_features() -> pd.DataFrame:
    """Run the full causal feature pipeline (same order as train_models.py)."""
    df = load_and_clean_data()
    teams = load_teams_data()
    df = compute_team_rolling_averages(df)
    df = compute_streaks_and_last5(df)
    df["head_to_head"] = calculate_head_to_head(df)
    df = add_rest_days_features(df)
    df = calculate_elo_ratings(df, teams)
    df = final_feature_engineering(df, teams)
    return df.reset_index(drop=True)


def temporal_masks(season: pd.Series):
    train = season < TRAIN_END
    val = (season >= TRAIN_END) & (season < VAL_END)
    test = season >= VAL_END
    return train, val, test


def evaluate_classification(df: pd.DataFrame) -> dict:
    season = df["schedule_season"]
    y = df["home_team_wins"]
    drop = ["home_team_wins", "spread_favorite", "over_under_line",
            "score_home", "score_away", "schedule_season"]
    X = df.drop(columns=[c for c in drop if c in df.columns]).select_dtypes(include=[np.number])

    train, val, test = temporal_masks(season)
    Xtr, ytr = X[train], y[train]
    Xval, yval = X[val], y[val]
    Xte, yte = X[test], y[test]

    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "max_depth": 3, "eta": 0.01, "subsample": 0.75,
        "colsample_bytree": 1.0, "random_state": 42, "scale_pos_weight": spw,
    }
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dval = xgb.DMatrix(Xval, label=yval)
    dte = xgb.DMatrix(Xte, label=yte)
    model = xgb.train(params, dtr, num_boost_round=600,
                      evals=[(dtr, "train"), (dval, "val")],
                      early_stopping_rounds=30, verbose_eval=False)

    prob = model.predict(dte)
    pred = (prob > 0.5).astype(int)

    # Baselines on the same test games.
    home_always = accuracy_score(yte, np.ones_like(yte))
    fav = df.loc[test, "home_is_favorite"]
    vegas_pred = (fav == 1).astype(int)  # PICK (-1) -> predict away
    vegas_acc = accuracy_score(yte, vegas_pred)

    return {
        "test_games": int(test.sum()),
        "test_seasons": f"{int(season[test].min())}-{int(season[test].max())}",
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "log_loss": round(float(log_loss(yte, prob)), 4),
        "brier": round(float(brier_score_loss(yte, prob)), 4),
        "roc_auc": round(float(roc_auc_score(yte, prob)), 4),
        "baseline_home_always": round(float(home_always), 4),
        "baseline_vegas_favorite": round(float(vegas_acc), 4),
        "best_iteration": int(model.best_iteration),
    }


def evaluate_regression(df: pd.DataFrame) -> dict:
    season = df["schedule_season"]
    targets = df[["score_home", "score_away"]]
    drop = ["home_team_wins", "score_home", "score_away", "schedule_season"]
    X = df.drop(columns=[c for c in drop if c in df.columns]).select_dtypes(include=[np.number])

    train, _, test = temporal_masks(season)
    # Scaler fit on TRAIN only (the original leaked by fitting on all rows).
    scaler = StandardScaler().fit(X[train])
    Xtr = scaler.transform(X[train])
    Xte = scaler.transform(X[test])

    out = {}
    for side in ("home", "away"):
        ytr = targets.loc[train, f"score_{side}"]
        yte = targets.loc[test, f"score_{side}"]
        model = xgb.XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.01,
                                 subsample=0.7, colsample_bytree=0.8 if side == "home" else 0.5,
                                 random_state=42)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        out[f"{side}_rmse"] = round(float(np.sqrt(mean_squared_error(yte, pred))), 2)
        out[f"{side}_mae"] = round(float(mean_absolute_error(yte, pred)), 2)
    return out


def main() -> dict:
    print("Building features (causal pipeline)...")
    df = build_features()
    print(f"  {len(df)} games, {df.shape[1]} columns, seasons "
          f"{int(df['schedule_season'].min())}-{int(df['schedule_season'].max())}")

    clf = evaluate_classification(df)
    reg = evaluate_regression(df)
    results = {"protocol": f"train<{TRAIN_END}, val {TRAIN_END}-{VAL_END-1}, test>={VAL_END}",
               "classification": clf, "regression": reg}

    print("\n=============== TEMPORAL EVALUATION (held-out seasons) ===============")
    print(f"  Test: {clf['test_games']} games, seasons {clf['test_seasons']}")
    print(f"  Model accuracy      : {clf['accuracy']:.3f}")
    print(f"    vs home-always    : {clf['baseline_home_always']:.3f}")
    print(f"    vs Vegas favorite : {clf['baseline_vegas_favorite']:.3f}")
    print(f"  Log-loss {clf['log_loss']} | Brier {clf['brier']} | ROC-AUC {clf['roc_auc']}")
    print(f"  Score RMSE  home {reg['home_rmse']} / away {reg['away_rmse']}  "
          f"(MAE {reg['home_mae']} / {reg['away_mae']})")
    print("=====================================================================")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "temporal_eval.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    return results


if __name__ == "__main__":
    main()
