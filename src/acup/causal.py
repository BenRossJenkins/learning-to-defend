"""Causal effect of passing-lane coverage on whether an option gets played.

Unit: one passing option (a teammate the carrier could pass to). Treatment: a
defender stands inside the passing lane shortly *before* the pass. Outcomes:
the option was targeted (deterrence) and the option was received.

SkillCorner's model outputs (``xpass_completion``, ``xthreat``, ``dangerous``,
``passing_option_score``) are deliberately not used as controls: they are likely
functions of defender positions, so adjusting for them would absorb the effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .data import load_match, load_passing_options, match_ids
from .geometry import defender_features

#: Pre-treatment context, all from the event file in attacking-direction space.
COVARIATES = [
    "x_start", "y_start",
    "player_in_possession_x_start", "player_in_possession_y_start",
    "interplayer_distance", "interplayer_angle", "pass_ahead",
    "n_simultaneous_passing_options", "team_in_possession_phase_type",
    "organised_defense", "last_defensive_line_height_start",
    "game_state", "score_diff", "minute_start", "period",
    # From tracking at the same pre-pass frame: pressure on carrier and receiver.
    "nearest_to_carrier", "nearest_to_receiver",
]


def build_option_table(ids: list[int] | None = None, root=None, frame_offset: int = -5,
                       lane_span: tuple[float, float] = (0.1, 0.9)) -> pd.DataFrame:
    """One row per passing option with pre-pass lane geometry and covariates.

    ``nearest_lane_distance`` is the closest defender to the lane among those
    between ``lane_span`` of the way from carrier to receiver; defenders right on
    top of the carrier or receiver are pressing or marking, not covering the lane.
    It is NaN when no defender stands in that span.
    """
    tables = []
    for match_id in ids or match_ids(root):
        geometry = defender_features(load_match(match_id, root), match_id, root, frame_offset)
        in_span = geometry["lane_t"].between(*lane_span)

        lane = (geometry[in_span].sort_values("lane_distance")
                .groupby("event_id").first()[["lane_distance", "defender_id", "defender_detected"]]
                .rename(columns={"lane_distance": "nearest_lane_distance",
                                 "defender_id": "lane_defender_id",
                                 "defender_detected": "lane_defender_detected"}))
        pressure = geometry.groupby("event_id").agg(
            nearest_to_carrier=("distance_to_carrier", "min"),
            nearest_to_receiver=("distance_to_receiver", "min"),
        )

        options = load_passing_options(match_id, root).set_index("event_id")
        tables.append(options.join(pressure, how="inner").join(lane))

    table = pd.concat(tables)
    table["score_diff"] = table["team_score"] - table["opponent_team_score"]
    table["possession_key"] = (table["match_id"].astype(str) + "_"
                               + table["associated_player_possession_event_id"].astype(str))
    return table


def design_matrix(table: pd.DataFrame, covariates: list[str] = COVARIATES) -> pd.DataFrame:
    X = table[covariates].copy()
    for column in X.columns:
        if X[column].dtype == object or X[column].dtype == bool:
            X[column] = X[column].astype("category")
    return X


def _classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, min_samples_leaf=50,
        categorical_features="from_dtype", random_state=0,
    )


def aipw(X: pd.DataFrame, treatment: np.ndarray, outcome: np.ndarray, groups: np.ndarray,
         n_splits: int = 5, clip: float = 0.02) -> dict:
    """Augmented inverse-propensity-weighted ATE with cross-fitting.

    Folds are split by ``groups`` (matches) so nuisance models never see the
    match they predict. The standard error is clustered on ``groups``.
    """
    T = np.asarray(treatment, dtype=int)
    Y = np.asarray(outcome, dtype=float)
    e, mu0, mu1 = (np.zeros(len(T)) for _ in range(3))

    for train, test in GroupKFold(n_splits=n_splits).split(X, T, groups):
        Xtr, Ttr, Ytr = X.iloc[train], T[train], Y[train]
        e[test] = _classifier().fit(Xtr, Ttr).predict_proba(X.iloc[test])[:, 1]
        for arm, mu in ((0, mu0), (1, mu1)):
            fitted = _classifier().fit(Xtr[Ttr == arm], Ytr[Ttr == arm])
            mu[test] = fitted.predict_proba(X.iloc[test])[:, 1]

    e_clipped = np.clip(e, clip, 1 - clip)
    psi = mu1 - mu0 + T * (Y - mu1) / e_clipped - (1 - T) * (Y - mu0) / (1 - e_clipped)
    ate = psi.mean()

    cluster_sums = pd.Series(psi - ate).groupby(np.asarray(groups)).sum()
    n_clusters = len(cluster_sums)
    se = np.sqrt((cluster_sums ** 2).sum() * n_clusters / (n_clusters - 1)) / len(psi)

    return {
        "ate": ate, "se": se, "ci_low": ate - 1.96 * se, "ci_high": ate + 1.96 * se,
        "naive": Y[T == 1].mean() - Y[T == 0].mean(),
        "n": len(T), "treated_share": T.mean(),
        "overlap_share": ((e > 0.05) & (e < 0.95)).mean(),
        "propensity": e, "mu0": mu0, "mu1": mu1,
    }
