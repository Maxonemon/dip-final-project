"""Try the fixes for method C ONE AT A TIME (and then together), on train + validation only.
For each version: retrain the scorer on train, choose its threshold on validation, report.
Run:  python scripts/ablate_C.py      -> results/ablation_C.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.train_scorer import main as train  # noqa: E402

BASE_EDGES = [(30, 80, 1.5), (15, 40, 1.5), (30, 80, 3.0)]
VERSIONS = {
    "C (as before)": {},
    "+a adaptive edges": dict(edge_settings=BASE_EDGES + [("auto", 90, 1.5)]),
    "+b small-egg scale": dict(small_scale=True),
    "+c texture numbers": dict(texture=True),
    "+d watershed regions": dict(regions=True),
    "C2 = +a +d (kept)": dict(edge_settings=BASE_EDGES + [("auto", 90, 1.5)], regions=True),
    "all four (a+b+c+d)": dict(edge_settings=BASE_EDGES + [("auto", 90, 1.5)], regions=True,
                               small_scale=True, texture=True),
}
if __name__ == "__main__":
    names = sys.argv[1:] or list(VERSIONS)
    path = ROOT / "results/ablation_C.json"
    out = json.load(open(path)) if path.exists() else {}
    for name in names:
        t = time.time()
        r = train(VERSIONS[name] if name in VERSIONS else json.loads(name), save=False, verbose=False)
        v = r["val"]
        out[name] = dict(settings=VERSIONS.get(name, name), cand_recall_train=r["cand_recall_train"],
                         n_candidates_train=r["n_candidates_train"], threshold=r["threshold"],
                         val_precision=v["precision"], val_recall=v["recall"], val_f1=v["f1"], val_ap50=v["ap50"],
                         val_count_mae=v["count_mae"], minutes=(time.time() - t) / 60)
        print(f"{name:22s} cand.recall {r['cand_recall_train']:.2f}  val P {v['precision']:.2f} "
              f"R {v['recall']:.2f} F1 {v['f1']:.3f} AP {v['ap50']:.3f}  ({out[name]['minutes']:.1f} min)", flush=True)
        json.dump(out, open(path, "w"), indent=1, default=str)
