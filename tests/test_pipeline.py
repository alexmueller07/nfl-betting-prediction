# tests/test_pipeline.py
"""Tests that the feature pipeline is causal (no future leakage) and that the
temporal split is well-formed. Run with `pytest` from the repo root."""
import numpy as np
import pandas as pd

from feature_engineering import compute_team_rolling_averages, calculate_head_to_head
from evaluate_temporal import temporal_masks


def _frame(rows):
    return pd.DataFrame(
        rows, columns=["schedule_date", "team_home", "team_away", "score_home", "score_away"]
    )


def test_rolling_average_first_game_is_nan():
    df = _frame([
        ["2020-09-10", "A", "B", 21, 17],
        ["2020-09-17", "A", "C", 24, 20],
    ])
    out = compute_team_rolling_averages(df)
    # Neither team has prior games before the opener, so averages are undefined.
    assert np.isnan(out.loc[0, "home_avg_scored"])
    assert np.isnan(out.loc[0, "away_avg_scored"])
    # By game 2, team A has exactly one prior game (scored 21).
    assert out.loc[1, "home_avg_scored"] == 21


def test_rolling_average_uses_only_past_games():
    df = _frame([
        ["2020-09-10", "A", "B", 30, 10],
        ["2020-09-17", "C", "A", 14, 28],
    ])
    out = compute_team_rolling_averages(df)
    # A's away_avg in game 2 must reflect only game 1 (30), not game 2's 28.
    assert out.loc[1, "away_avg_scored"] == 30


def test_head_to_head_counts_only_prior_matchups():
    df = _frame([
        ["2019-09-10", "A", "B", 21, 14],  # A beats B
        ["2020-09-10", "A", "B", 20, 24],  # B beats A
        ["2021-09-10", "A", "B", 27, 10],  # current game
    ])
    h2h = calculate_head_to_head(df)
    assert h2h[0] == 0          # no prior matchups
    assert h2h[1] == 1          # one prior: home (A) won it
    assert h2h[2] == 0          # two priors: 1 home win, 1 home loss


def test_temporal_masks_are_disjoint_and_ordered():
    season = pd.Series([2017, 2018, 2019, 2020, 2021, 2022])
    train, val, test = temporal_masks(season)
    assert not (train & val).any() and not (val & test).any() and not (train & test).any()
    assert (train | val | test).all()
    assert season[train].max() < season[val].min() < season[test].min()
