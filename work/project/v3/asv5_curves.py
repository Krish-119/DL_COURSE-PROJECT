"""Save diagnostic points using spoof as the positive class."""
import json
from sklearn.metrics import precision_recall_curve, roc_curve
from v3.combine_asv5 import ROOT, read, scores

if __name__ == "__main__":
    out = ROOT / "asv5-four"
    curves = {}
    for mode in read(out / "combined.json")["modes"]:
        rows = scores(out / mode)
        y = [int(row["label"]) == 0 for row in rows]
        margin = [float(row["ai_margin"]) for row in rows]
        fpr, tpr, _ = roc_curve(y, margin)
        precision, recall, _ = precision_recall_curve(y, margin)
        curves[mode] = {"roc": list(zip(fpr, tpr)), "pr": list(zip(recall, precision))}
    (out / "curves.json").write_text(json.dumps(curves, allow_nan=False), encoding="utf8")
