"""Decision Transformer for defending: offline RL as sequence modelling.

Learns directly from recorded A-League defending, with no simulator in training.
Each defender's last 4 s are a sequence of (return-to-go, state, action) tokens
at 0.5 s steps; a causal transformer predicts each action from everything up to
that step's state. Return-to-go is minus the number of real dangerous or
line-breaking passes the opponent completes in the next 3 s (SkillCorner events).
At inference, conditioning on return-to-go = 0 asks: "how do defenders move when
they concede nothing?"

Evaluation on 4 held-out matches:
  1. imitation accuracy, and whether the return conditioning carries information
  2. how movement changes between "concede nothing" and "concede 2"
  3. score inside the danger simulator (comparison only; the DT never trains there)
  4. external check: does deviating from the DT predict real danger?

Usage: python scripts/experiments/decision_transformer.py [--epochs 6]
"""

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from train_marl import EVAL_MATCHES  # noqa: E402
from validate_marl import cluster_ols, outcomes  # noqa: E402

from acup.data import match_ids  # noqa: E402
from acup.mappo import VEL_SCALE, agent_obs, constant, rollout  # noqa: E402
from acup.sim import (DT, DefendingEnv, Episodes, features, fit_danger, load_match_arrays,  # noqa: E402
                      outcome_frames, split_teams)

K_STEPS, STEP, AGENTS, STRIDE = 8, 5, 5, 10   # 8 x 0.5 s context, sequences start every 1 s
RTG_WINDOW, RTG_SCALE = 30, 2.0               # danger events in the next 3 s
TIME_COL = 72                                  # agent_obs time feature; the DT uses its own positions
OUT = Path("outputs/decision_transformer")


# --------------------------------------------------------------------------- data

def match_sequences(match_id: int) -> dict:
    """Real defending sequences for one match, as per-agent (rtg, obs, action) arrays."""
    m = load_match_arrays(match_id)
    danger = outcome_frames(match_id, "danger_pass_3s")
    span = K_STEPS * STEP
    keep = {k: [] for k in ("att", "dfn", "ball", "ctrl", "rtg")}
    for f in range(STEP, len(m.ball) - span - STEP, STRIDE):
        team = int(m.possession[f])
        if team == 0 or not m.ball_detected[f] or (m.possession[f:f + span + 1] != team).any():
            continue
        if m.period[f - STEP] != m.period[f + span + STEP]:
            continue
        teams = split_teams(m, f, team)
        if teams is None:
            continue
        att, dfn = teams
        frames = np.arange(f - STEP, f + span + STEP + 1, STEP)          # K + 3 frames
        if np.isnan(m.xy[frames][:, np.r_[att, dfn]]).any() or np.isnan(m.ball[frames]).any():
            continue
        s = m.sign(np.array([f]), np.array([team]))[0]
        gk = m.is_gk[dfn]
        dist = np.linalg.norm(m.xy[f, dfn] * s - m.ball[f] * s, axis=1)
        dist[gk | ~m.detected[f, dfn]] = np.inf
        ctrl = np.argsort(dist)[:AGENTS]
        if np.isinf(dist[ctrl]).any():
            continue
        events = danger.get(team, np.array([]))
        step_t = f + m.frame0 + STEP * np.arange(K_STEPS)
        rtg = -np.array([((events > t) & (events <= t + RTG_WINDOW)).sum() for t in step_t], float)
        keep["att"].append(m.xy[frames][:, att] * s)
        keep["dfn"].append(m.xy[frames][:, dfn] * s)
        keep["ball"].append(m.ball[frames] * s)
        keep["ctrl"].append(ctrl)
        keep["rtg"].append(rtg)
    arr = {k: np.stack(v) for k, v in keep.items()}
    return {**to_tokens(arr), "match_id": np.full(len(arr["rtg"]) * AGENTS, match_id)}


def to_tokens(arr: dict) -> dict:
    """(N sequences) -> (N * AGENTS, K, ...) per-agent token arrays."""
    att, dfn, ball, ctrl = arr["att"], arr["dfn"], arr["ball"], arr["ctrl"]
    N = len(att)
    rows = np.arange(N)[:, None]
    obs, act = [], []
    for k in range(K_STEPS):                    # frame index k+1 is step k; k is 0.5 s earlier
        pos, prev = dfn[:, k + 1], dfn[:, k]
        o = agent_obs(pos, (pos - prev) / DT, att[:, k + 1], (att[:, k + 1] - att[:, k]) / DT,
                      ball[:, k + 1], ctrl, 0, K_STEPS)
        o[..., TIME_COL] = 0.0
        obs.append(o)
        act.append(((dfn[:, k + 2] - pos) / DT)[rows, ctrl])
    obs = np.stack(obs, axis=2).reshape(N * AGENTS, K_STEPS, -1)        # (N, A, K, 73) -> (N*A, K, 73)
    act = np.stack(act, axis=2).reshape(N * AGENTS, K_STEPS, 2) / VEL_SCALE
    rtg = np.repeat(arr["rtg"], AGENTS, axis=0)[..., None] / RTG_SCALE
    return {"obs": obs.astype(np.float32), "act": act.astype(np.float32), "rtg": rtg.astype(np.float32)}


# --------------------------------------------------------------------------- model

class DecisionTransformer(nn.Module):
    def __init__(self, obs_dim: int = 73, act_dim: int = 2, d: int = 128, layers: int = 3, heads: int = 4,
                 max_steps: int = K_STEPS, dropout: float = 0.1):
        super().__init__()
        self.embed_rtg, self.embed_obs, self.embed_act = nn.Linear(1, d), nn.Linear(obs_dim, d), nn.Linear(act_dim, d)
        self.embed_t = nn.Embedding(max_steps, d)
        self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, act_dim)

    def forward(self, rtg: torch.Tensor, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """rtg (B,T,1), obs (B,T,73), act (B,T,2) -> predicted act (B,T,2); a_t sees tokens up to s_t only."""
        B, T, _ = obs.shape
        t = self.embed_t(torch.arange(T, device=obs.device))
        tokens = torch.stack([self.embed_rtg(rtg) + t, self.embed_obs(obs) + t, self.embed_act(act) + t], dim=2)
        tokens = self.norm(tokens.reshape(B, 3 * T, -1))
        mask = nn.Transformer.generate_square_subsequent_mask(3 * T, device=obs.device)
        h = self.encoder(tokens, mask=mask, is_causal=True)
        return self.head(h[:, 1::3])


def train(model, data: dict, epochs: int, device, batch: int = 256, lr: float = 3e-4) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tensors = [torch.from_numpy(data[k]) for k in ("rtg", "obs", "act")]
    steps = epochs * ((len(tensors[0]) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    model.train()
    for epoch in range(epochs):
        total, n = 0.0, 0
        for idx in torch.randperm(len(tensors[0])).split(batch):
            rtg, obs, act = (x[idx].to(device) for x in tensors)
            loss = (model(rtg, obs, act) - act).pow(2).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            opt.step(); sched.step()
            total, n = total + loss.item() * len(idx), n + len(idx)
        print(f"  epoch {epoch + 1}/{epochs}  train MSE {total / n * VEL_SCALE ** 2:.3f} (m/s)^2", flush=True)
    model.eval()


@torch.no_grad()
def predict(model, rtg, obs, act, device, batch: int = 4096) -> np.ndarray:
    out = []
    for i in range(0, len(obs), batch):
        sl = slice(i, i + batch)
        out.append(model(*(torch.from_numpy(x[sl]).to(device) for x in (rtg, obs, act))).cpu().numpy())
    return np.concatenate(out) * VEL_SCALE


# --------------------------------------------------------------------------- policies for the simulator

class DTPolicy:
    """Stateful wrapper so the DT can act inside DefendingEnv rollouts with its own growing context."""

    def __init__(self, model, device, target_rtg: float):
        self.model, self.device, self.target = model, device, target_rtg / RTG_SCALE
        self.obs, self.act = [], []

    def __call__(self, obs: torch.Tensor):
        if float(obs[..., TIME_COL].max()) == 0.0:                       # step 0: new batch of episodes
            self.obs, self.act = [], []
        B, A, D = obs.shape
        o = obs.clone(); o[..., TIME_COL] = 0.0
        self.obs.append(o.reshape(B * A, 1, D))
        seq_obs = torch.cat(self.obs, 1)
        T = seq_obs.shape[1]
        seq_act = torch.cat(self.act + [torch.zeros(B * A, 1, 2)], 1)
        rtg = torch.full((B * A, T, 1), self.target)
        with torch.no_grad():
            pred = self.model(rtg.to(self.device), seq_obs.to(self.device), seq_act.to(self.device))[:, -1].cpu()
        self.act.append(pred[:, None])
        return pred.reshape(B, A, 2) * VEL_SCALE, torch.zeros(B, A)


class FirstStep:
    """Single-step DT prediction with a fixed target return (for the external check)."""

    def __init__(self, model, device, target_rtg: float):
        self.model, self.device, self.target = model, device, target_rtg / RTG_SCALE

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        B, A, D = obs.shape
        o = obs.clone(); o[..., TIME_COL] = 0.0
        o = o.reshape(B * A, 1, D)
        with torch.no_grad():
            pred = self.model(torch.full((B * A, 1, 1), self.target).to(self.device), o.to(self.device),
                              torch.zeros(B * A, 1, 2).to(self.device)).cpu()
        return pred.reshape(B, A, 2) * VEL_SCALE


# --------------------------------------------------------------------------- evaluation

def conditioning_effect(model, test: dict, device) -> pd.DataFrame:
    """Mean change in predicted movement, 'concede nothing' minus 'concede 2', last context step."""
    obs, act = test["obs"], test["act"]
    preds = {r: predict(model, np.full_like(test["rtg"], r / RTG_SCALE), obs, act, device)[:, -1] for r in (0, -2)}
    diff = preds[0] - preds[-2]                                           # (N, 2) m/s
    o = obs[:, -1]
    to_ball = o[:, 64:66] * 20.0                                          # ball relative to me
    to_att = o[:, 0:2] * 20.0                                             # nearest attacker relative to me
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    return pd.DataFrame([{
        "speed change (m/s)": (np.linalg.norm(preds[0], axis=1) - np.linalg.norm(preds[-2], axis=1)).mean(),
        "towards ball (m/s)": (diff * unit(to_ball)).sum(1).mean(),
        "towards own goal (+x, m/s)": diff[:, 0].mean(),
        "towards nearest attacker (m/s)": (diff * unit(to_att)).sum(1).mean(),
    }])


def external_check(model, device, cache: dict) -> pd.DataFrame:
    eps = Episodes.concat([cache[m]["episodes"] for m in EVAL_MATCHES])
    match_of = np.concatenate([np.full(len(cache[m]["episodes"]), m) for m in EVAL_MATCHES])
    danger = fit_danger(pd.concat([cache[m]["danger"] for m in cache if m not in EVAL_MATCHES], ignore_index=True))
    length = float(np.mean([v["length"] for v in cache.values()]))

    pos, prev = eps.dfn[:, 1], eps.dfn[:, 0]
    obs = torch.from_numpy(agent_obs(pos, (pos - prev) / DT, eps.att[:, 1], (eps.att[:, 1] - eps.att[:, 0]) / DT,
                                     eps.ball[:, 0], eps.ctrl, 0, 6))
    real = ((eps.dfn[:, 2] - pos) / DT)[np.arange(len(eps))[:, None], eps.ctrl]
    dev = np.linalg.norm(real - FirstStep(model, device, 0.0).mean(obs).numpy(), axis=-1).mean(-1)

    X0 = features(eps.att[:, 1], eps.dfn[:, 1], eps.gk, eps.ball[:, 0], length)
    controls = np.column_stack([X0, danger.predict(X0)])
    controls = (controls - controls.mean(0)) / (controls.std(0) + 1e-9)
    y = outcomes(eps, match_of)
    groups = np.array([f"{m}_{k}" for m, k in zip(match_of, eps.phase_key)])
    rows = []
    for outcome in ("danger_pass_3s", "shot", "max_epv", "lost"):
        ok = y[outcome].notna().to_numpy()
        X = np.column_stack([np.ones(len(eps)), (dev - dev.mean()) / dev.std(), controls])[ok]
        beta, se = cluster_ols(y[outcome].to_numpy(float)[ok], X, groups[ok])
        rows.append({"outcome": outcome, "effect_per_sd_pts": beta[1] * 100, "se": se[1] * 100, "t": beta[1] / se[1]})

    env = DefendingEnv(eps, danger, length)
    sim = []
    for name, policy in (("keep velocity", constant(lambda o: o[..., 70:72] * VEL_SCALE)),
                         ("DT: concede nothing", DTPolicy(model, device, 0.0)),
                         ("DT: concede 1", DTPolicy(model, device, -1.0))):
        gain = rollout(env, np.arange(len(eps)), policy)["epv_gain"].sum(0)
        sim.append({"policy": name, "danger_gain_pts": gain.mean(), "se": gain.std() / np.sqrt(len(gain)),
                    "share_better_than_real": (gain > 0).mean()})
    return pd.DataFrame(rows), pd.DataFrame(sim)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    torch.manual_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    with Pool(8) as pool:
        parts = pool.map(match_sequences, match_ids())
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    test_mask = np.isin(data["match_id"], EVAL_MATCHES)
    train_set = {k: v[~test_mask] for k, v in data.items()}
    test = {k: v[test_mask] for k, v in data.items()}
    print(f"{len(data['obs'])} defender sequences of {K_STEPS} x 0.5 s "
          f"({len(train_set['obs'])} train / {len(test['obs'])} held-out); "
          f"return-to-go < 0 at {(data['rtg'] < 0).mean():.1%} of steps")

    model = DecisionTransformer().to(device)
    print(f"Training on {device} ({sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters)")
    train(model, train_set, args.epochs, device)
    torch.save(model.state_dict(), OUT / "model.pt")

    # 1. imitation accuracy and information in the return conditioning
    truth = test["act"] * VEL_SCALE
    shuffled = test["rtg"][np.random.default_rng(0).permutation(len(test["rtg"]))]
    rows = []
    for name, rtg in (("DT, true return-to-go", test["rtg"]), ("DT, shuffled return-to-go", shuffled),
                      ("DT, return-to-go = 0", np.zeros_like(test["rtg"]))):
        err = ((predict(model, rtg, test["obs"], test["act"], device) - truth) ** 2).mean(-1)   # (N, K)
        rows.append({"model": name, "mse_all_steps": err.mean(), "mse_first_step": err[:, 0].mean(),
                     "mse_last_step": err[:, -1].mean()})
    keep = ((test["obs"][..., 70:72] * VEL_SCALE - truth) ** 2).mean(-1)
    rows.append({"model": "keep velocity", "mse_all_steps": keep.mean(), "mse_first_step": keep[:, 0].mean(),
                 "mse_last_step": keep[:, -1].mean()})
    pd.set_option("display.width", 200)
    print("\n1. Held-out movement error, (m/s)^2 (first step = no history, last step = 3.5 s of history):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n2. Movement under 'concede nothing' minus 'concede 2' (held-out, last context step):")
    print(conditioning_effect(model, test, device).round(3).to_string(index=False))

    cache = pickle.loads(Path("outputs/marl_cache_matches.pkl").read_bytes())
    external, sim = external_check(model, device, cache)
    print("\n3. Inside the danger simulator (held-out episodes; DT never trained there):")
    print(sim.round(3).to_string(index=False))
    print("\n4. External check: effect of 1 SD more deviation from the DT's 'concede nothing' action")
    print("   (+ for danger/shot and - for lost = DT advice is good):")
    print(external.round(3).to_string(index=False))
    external.to_csv(OUT / "external_check.csv", index=False)
    sim.to_csv(OUT / "simulator.csv", index=False)


if __name__ == "__main__":
    main()
