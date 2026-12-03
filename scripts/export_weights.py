"""Bundle one fold's trained models into the package (src/acup/weights/) for acup.api.

Saves the MAPPO actor, the attacker behaviour model, the danger reward model and the
calibrated pass model, plus the matches that fold held out (out-of-sample for these weights).

Usage: python scripts/export_weights.py [--fold 3] [--bc-weight 0.3]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).parent))
from train_reactive import CACHE, pass_model_path, split  # noqa: E402

from acup import history  # noqa: E402
from acup.api import WEIGHTS  # noqa: E402
from acup.sim import ProbaModel  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--bc-weight", type=float, default=0.3)
    args = parser.parse_args()
    train_ids, held = split(args.fold)
    cache = pickle.loads(CACHE.read_bytes())
    raw = {k: np.concatenate([cache[m]["danger_raw"][k] for m in train_ids]) for k in cache[train_ids[0]]["danger_raw"]}
    D = history.build(raw)
    danger = ProbaModel(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=100,
                                                       l2_regularization=1.0, random_state=0)
                        .fit(np.column_stack([D["snap"], D["hist"]]), D["label"]))
    state = torch.load(Path("outputs") / f"reactive_fold{args.fold}_bc{args.bc_weight:g}" / "models.pt")

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": state["actor"], "att": state["att"]}, WEIGHTS / "policies.pt")
    (WEIGHTS / "danger.pkl").write_bytes(pickle.dumps(danger))
    (WEIGHTS / "pass_model.pkl").write_bytes(pass_model_path(args.fold).read_bytes())
    (WEIGHTS / "meta.json").write_text(json.dumps({
        "fold": args.fold, "bc_weight": args.bc_weight, "trained_on": train_ids, "held_out": held,
        "sklearn": sklearn.__version__, "torch": torch.__version__}, indent=1))
    print(f"wrote {WEIGHTS}: trained on {len(train_ids)} matches, held out {held}")


if __name__ == "__main__":
    main()
