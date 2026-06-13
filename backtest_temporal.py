# backtest_temporal.py
"""Leakage-free against-the-spread (ATS) backtest on held-out seasons.

The original `backtest.py` is not trustworthy: it sets each game's favorite/line from
the *actual final score* and bets against *randomly generated* odds, using a model
trained on the full dataset. This version fixes all three:
  * the model is trained only on seasons BEFORE the test window,
  * bets use the REAL closing point spread (`spread_favorite`), never the final score,
  * results are graded against the spread at standard -110 odds.

Expectation, stated up front: NFL closing lines are highly efficient, so an honest ATS
backtest near the 52.4% break-even win rate (and a small negative ROI after vig) is the
likely — and honest — outcome. The point is a correct measurement, not a profit claim.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from evaluate_temporal import build_features, temporal_masks, VAL_END

ODDS = -110           # standard ATS juice
STAKE = 100.0         # flat stake per bet
EDGE_POINTS = 1.0     # only bet when model margin disagrees with the line by > this


def main() -> dict:
    df = build_features()
    season = df["schedule_season"]
    targets = df[["score_home", "score_away"]]
    drop = ["home_team_wins", "score_home", "score_away", "schedule_season"]
    X = df.drop(columns=[c for c in drop if c in df.columns]).select_dtypes(include=[np.number])

    train, _, test = temporal_masks(season)
    scaler = StandardScaler().fit(X[train])
    Xtr, Xte = scaler.transform(X[train]), scaler.transform(X[test])

    models = {}
    for side in ("home", "away"):
        m = xgb.XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.01,
                             subsample=0.7, colsample_bytree=0.8 if side == "home" else 0.5,
                             random_state=42)
        m.fit(Xtr, targets.loc[train, f"score_{side}"])
        models[side] = m
    pred_margin = models["home"].predict(Xte) - models["away"].predict(Xte)

    test_df = df[test].reset_index(drop=True)
    # Home team's point spread: favorite's spread is negative; flip if away is favorite.
    home_spread = np.where(test_df["home_is_favorite"] == 1,
                           test_df["spread_favorite"],
                           -test_df["spread_favorite"]).astype(float)
    actual_margin = (test_df["score_home"] - test_df["score_away"]).to_numpy()

    wins = losses = pushes = 0
    pnl = 0.0
    for i in range(len(test_df)):
        model_edge = pred_margin[i] + home_spread[i]   # >0 => model likes home to cover
        if abs(model_edge) < EDGE_POINTS:
            continue
        bet_home = model_edge > 0
        cover_margin = actual_margin[i] + home_spread[i]
        if cover_margin == 0:
            pushes += 1
            continue
        home_covered = cover_margin > 0
        won = (home_covered == bet_home)
        if won:
            wins += 1
            pnl += STAKE * (100 / abs(ODDS))
        else:
            losses += 1
            pnl -= STAKE

    bets = wins + losses
    win_rate = wins / bets if bets else 0.0
    roi = pnl / (bets * STAKE) * 100 if bets else 0.0

    results = {
        "test_seasons": f"{int(season[test].min())}-{int(season[test].max())}",
        "bets": bets, "wins": wins, "losses": losses, "pushes": pushes,
        "ats_win_rate": round(win_rate, 4),
        "breakeven_win_rate": 0.5238,
        "roi_pct": round(roi, 2),
        "note": "ATS at -110 with a leakage-free, temporally-trained model and real spreads.",
    }

    print("\n=============== ATS BACKTEST (held-out, leakage-free) ===============")
    print(f"  Seasons {results['test_seasons']}: {bets} bets, {wins}-{losses}-{pushes}")
    print(f"  ATS win rate : {win_rate:.3f}  (break-even {results['breakeven_win_rate']})")
    print(f"  ROI          : {roi:.2f}%")
    print("  NFL lines are efficient; ~break-even is the honest, expected result.")
    print("====================================================================")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "ats_backtest.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    return results


if __name__ == "__main__":
    main()
