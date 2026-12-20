"""Training command (slow, run once):  python train_models.py
Builds features, audit tables, segments, churn/purchase models and global explanations."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "outputs").mkdir(exist_ok=True)

from starter import load
import data_features, segmentation, models, explain

tables = load()                                                    # checks counts, keys and months
feats = data_features.build_features(tables)
feats.to_csv(ROOT / "outputs" / "features.csv", index=False)
data_features.audit(tables, feats)
n_comp, cum, k_scores, best_k = segmentation.fit_segments(feats)
print("PCA components for 90% variance:", n_comp, " best k:", best_k)
models.run_training()
explain.run_explanations()
print("Training finished. Next: python score_customers.py, then python train_agent.py")
