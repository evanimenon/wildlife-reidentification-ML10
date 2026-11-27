"""Step 5 experiments: SIFT and viewpoint evidence on top of v3.

    python3 analysis/sift_rerank.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")
import reid_eval as R  # noqa: E402
from novelty_policy import ProbabilityPolicy  # noqa: E402
from representations import combo_method  # noqa: E402
from sift_match import sift_method  # noqa: E402

V3 = dict(k_pca=1024, power=0.25, k_lda=512, w_pca=0.7)


def headline(name, res):
    s = R.summarise(res)
    h = s[(s.species == "overall") & (s.pi == 0.2) & (s.how == "animal")]
    sp = {x: s[(s.species == x) & (s.pi == 0.2) & (s.how == "animal")].map5.mean() for x in R.SPECIES}
    print(f"{name:28s} MAP@5={h.map5.mean():.4f} +-{h.map5.std():.3f}  known={h.known.mean():.3f} "
          f"new={h.new.mean():.3f}  hyena={sp['hyena']:.3f} leopard={sp['leopard']:.3f}", flush=True)


def run(variants, data=None):
    data = data or R.load()
    runs = {}
    for name, method in variants.items():
        runs[name] = R.evaluate(method, name, data=data, verbose=False, policy=ProbabilityPolicy)
        headline(name, runs[name])
    return runs


VARIANTS = {
    "v3": combo_method(**V3),
    "v3 + SIFT": sift_method(combo_method(**V3)),
    "v3 + view": combo_method(**V3, view_features=True),
    "v3 + view + SIFT": sift_method(combo_method(**V3, view_features=True)),
}

if __name__ == "__main__":
    runs = run(VARIANTS)
    for name in list(runs)[1:]:
        R.compare(runs["v3"], runs[name])
