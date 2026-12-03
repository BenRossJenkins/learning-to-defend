"""Shared evaluation pieces: the default held-out matches, real outcomes after a moment, clustered OLS."""

import numpy as np
import pandas as pd

from acup.data import load_events
from acup.sim import load_match_arrays, outcome_frames

EVAL_MATCHES = (1925299, 1996435, 2007721, 2011166)   # incl. both body-pose matches
WINDOW = 100  # frames = 10 s


def outcomes(eps, match_of: np.ndarray) -> pd.DataFrame:
    """Real events in the 10 s after each episode start, for the attacking team."""
    rows = []
    for match_id in np.unique(match_of):
        frame0 = load_match_arrays(match_id).frame0
        poss = load_events(match_id, "player_possession")
        danger = outcome_frames(match_id, "danger_pass_3s")
        for i in np.flatnonzero(match_of == match_id):
            team = int(eps.phase_key[i].split("_")[0])
            t0 = int(eps.start_f[i]) + frame0
            mine = poss[(poss["team_id"] == team) & (poss["frame_end"] > t0) & (poss["frame_end"] <= t0 + WINDOW)]
            started = poss[(poss["team_id"] == team) & (poss["frame_start"] > t0)
                           & (poss["frame_start"] <= t0 + WINDOW)]
            d = danger.get(team, np.array([]))
            rows.append({
                "danger_pass_3s": int(((d > t0) & (d <= t0 + 30)).any()),
                "shot": int((mine["end_type"] == "shot").any()),
                "lost": int((mine["end_type"] == "possession_loss").any()),
                "max_epv": started["possession_epv_for_start"].max() if len(started) else np.nan,
            })
    return pd.DataFrame(rows)


def cluster_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients with cluster-robust (CR1) standard errors."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        s = X[groups == g].T @ resid[groups == g]
        meat += np.outer(s, s)
    G, n, k = len(np.unique(groups)), len(y), X.shape[1]
    V = XtX_inv @ meat @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
    return beta, np.sqrt(np.diag(V))
