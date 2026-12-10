"""How much does the MiniLM question embedding tell us about whether a tier answers correctly?

Fits a logistic regression on the train split and reports test AUC for: the 384-d embedding, the
8 hand-made features, and both together; per tier, overall and within each source dataset.
Run: PYTHONPATH=. python -m experiments.embedding_probe
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from collect.config import ROOT, load_config
from env.table import ResponseTable

DATA = ROOT / "data"


def main() -> None:
    table = ResponseTable(load_config())
    ids = json.loads((DATA / "embedding_ids.json").read_text())
    pos = {q: i for i, q in enumerate(ids)}
    emb = np.stack([table.embedding[q] for q in ids])
    hand = np.load(DATA / "hand_features.npy")
    sets = {"embedding(384)": emb, "hand(8)": hand, "both": np.concatenate([emb, hand], 1)}
    tr, te = table.splits["train"], table.splits["test"]
    out = {}
    for tier in range(table.n_tiers):
        y = {q: float(np.mean([s.correct for s in table.draws(q, tier)]) >= 0.5) for q in ids}
        for name, X in sets.items():
            for scope in ("all", "gsm8k", "arc"):
                keep = (lambda q: True) if scope == "all" else (lambda q, s=scope: q.startswith(s))
                a = [q for q in tr if keep(q)]; b = [q for q in te if keep(q)]
                ya = np.array([y[q] for q in a]); yb = np.array([y[q] for q in b])
                if len(set(ya)) < 2 or len(set(yb)) < 2:
                    continue
                sc = StandardScaler().fit(X[[pos[q] for q in a]])
                clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[[pos[q] for q in a]]), ya)
                p = clf.predict_proba(sc.transform(X[[pos[q] for q in b]]))[:, 1]
                out[f"tier{tier}/{name}/{scope}"] = round(roc_auc_score(yb, p), 3)
    for k, v in out.items():
        print(k, v)
    (ROOT / "results" / "embedding_probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
