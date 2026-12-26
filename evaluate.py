"""Write actual reproducible model and example results for the project report."""
import json
from pathlib import Path
from model import FEATURES, band, predict, train

def main():
    model, selected, cv, metrics, matrix = train()
    examples = [
        [45, 0, 2, 120, 190, 0, 0, 155, 0, .5, 2, 0, 3],
        [62, 1, 4, 150, 270, 1, 1, 115, 1, 2., 1, 2, 7],
    ]
    results = []
    for values in examples:
        score = predict(model, dict(zip(FEATURES, values)))
        results.append({"inputs": values, "score": score, "band": band(score)})
    out = {"selected_model": selected, "training_cv_roc_auc": cv,
           "holdout_metrics": metrics, "confusion_matrix": matrix.tolist(),
           "synthetic_examples": results}
    path = Path(__file__).parent / "artifacts" / "evaluation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
