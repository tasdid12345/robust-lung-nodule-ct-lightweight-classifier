"""Tuned LightGBM on 3D radiomics-style features vs slice-sequence MLP under a simulated scanner shift (NoduleMNIST3D)."""
import json, os, sys, time
import numpy as np, requests
from scipy.ndimage import gaussian_filter
from scipy.stats import skew, kurtosis
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, ParameterSampler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS, URL, T0 = (42, 43, 44), "https://zenodo.org/records/6496656/files/nodulemnist3d.npz", time.time()
N_AUG, N_ITER = 2, 8  # augmented copies per training volume; random-search draws per model (same for both)
SHIFT = dict(sigma=0.8, noise=0.08, gain=0.85, offset=0.08)  # fixed simulated scanner shift

def download(path="nodulemnist3d.npz"):
    if os.path.exists(path): return path
    for i in range(5):  # retry with backoff on 429/5xx
        try:
            r = requests.get(URL, timeout=60)
            if r.status_code in (429,) or r.status_code >= 500: raise IOError(r.status_code)
            r.raise_for_status(); open(path, "wb").write(r.content); return path
        except Exception as e:
            print("download retry", i, e); time.sleep(2 ** i)
    sys.exit("download failed")

def perturb(X, rng, sigma, noise, gain, offset):
    """Scanner-style blur, gain/offset and Gaussian noise; params are scalars or per-volume arrays."""
    n = len(X); sigma, noise, gain, offset = [np.broadcast_to(np.asarray(p, float), n) for p in (sigma, noise, gain, offset)]
    out = np.empty_like(X)
    for i in range(n):
        v = gaussian_filter(X[i], sigma[i]) if sigma[i] > 0 else X[i]
        out[i] = v * gain[i] + offset[i] + rng.normal(0, noise[i], X[i].shape)
    return np.clip(out, 0, 1).astype(np.float32)

def random_aug(X, rng):
    n = len(X)
    return perturb(X, rng, rng.uniform(0, 1.2, n), rng.uniform(0, 0.1, n), rng.uniform(0.75, 1.25, n), rng.uniform(-0.1, 0.1, n))

def seq_features(X):
    """Baseline input: 28 axial slices, each average-pooled to 7x7, concatenated as a sequence vector."""
    return X.reshape(len(X), 28, 7, 4, 7, 4).mean((3, 5)).reshape(len(X), -1)

def radiomics_features(X):
    """Hand-built 3D features: histogram/moments, gradient stats, slice-area profiles, centre-vs-rim contrast."""
    n = len(X); flat = X.reshape(n, -1); f = []
    bins = np.minimum((flat * 16).astype(int), 15)
    f += [(bins == b).mean(1, keepdims=True) for b in range(16)]
    f += [a[:, None] for a in (flat.mean(1), flat.std(1), skew(flat, axis=1), kurtosis(flat, axis=1))]
    f.append(np.percentile(flat, [5, 25, 50, 75, 95, 99], axis=1).T)
    g = np.sqrt(sum(a ** 2 for a in np.gradient(X, axis=(1, 2, 3)))); gf = g.reshape(n, -1)
    f.append(np.c_[gf.mean(1), gf.std(1), gf.max(1), np.percentile(gf, [50, 90, 99], axis=1).T])
    for t in (0.3, 0.5, 0.7):
        prof = (X > t).mean((2, 3)); f.append(prof)
        f.append(np.c_[prof.sum(1), prof.max(1), prof.argmax(1), (prof > 0.02).sum(1)])
    c = np.arange(28) - 13.5; r = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    core, mid, rim = [(m)[None] for m in (r < 5, (r >= 5) & (r < 9), r >= 9)]
    mean_in = lambda A, m: (A * m).sum((1, 2, 3)) / m.sum()
    mc, mm, mr = mean_in(X, core), mean_in(X, mid), mean_in(X, rim)
    f.append(np.c_[mc, mm, mr, mc - mr, mc - mm, mm - mr, mean_in(g, core), mean_in(g, mid), mean_in(g, rim)])
    return np.hstack(f).astype(np.float32)

def evaluate(model, Fc, Fs, y):
    """Shared evaluation: clean AUC, shifted AUC, shifted accuracy."""
    ps = model.predict_proba(Fs)[:, 1]
    return dict(auc_shift=roc_auc_score(y, ps), auc_clean=roc_auc_score(y, model.predict_proba(Fc)[:, 1]),
                acc_shift=accuracy_score(y, ps > 0.5))

def tune(make, grid, F, y):
    """Random search with stratified 5-fold CV on the training volumes only; augmented copies stay in their fold."""
    best, best_s = None, -1
    cv = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
    for p in ParameterSampler(grid, N_ITER, random_state=42):
        s = []
        for tr, va in cv:
            m = make(p, 42).fit(np.concatenate([F[k][tr] for k in range(len(F))]), np.tile(y[tr], len(F)))
            s.append(np.mean([roc_auc_score(y[va], m.predict_proba(F[k][va])[:, 1]) for k in (0, 1)]))
        if np.mean(s) > best_s: best, best_s = p, np.mean(s)
    print("  best CV AUC %.3f" % best_s, best); return best

mlp = lambda p, s: make_pipeline(StandardScaler(), MLPClassifier(max_iter=150, early_stopping=True, random_state=s, **p))
lgb = lambda p, s: LGBMClassifier(random_state=s, subsample_freq=1, n_jobs=2, verbose=-1, **p)
MLP_GRID = dict(hidden_layer_sizes=[(64,), (128,), (128, 64)], alpha=[1e-4, 1e-3, 1e-2, 1e-1], learning_rate_init=[1e-3, 3e-4])
LGB_GRID = dict(n_estimators=[100, 200, 400], learning_rate=[0.03, 0.05, 0.1], num_leaves=[7, 15, 31],
                min_child_samples=[10, 20, 40], colsample_bytree=[0.5, 0.8], subsample=[0.7, 1.0], reg_lambda=[0, 1, 10])

d = np.load(download())
Xtr = np.concatenate([d["train_images"], d["val_images"]]).astype(np.float32) / 255  # train+val = training data
ytr = np.concatenate([d["train_labels"], d["val_labels"]]).ravel().astype(int)
Xte, yte = d["test_images"].astype(np.float32) / 255, d["test_labels"].ravel().astype(int)
print("train", Xtr.shape, "test", Xte.shape, "pos rate", ytr.mean().round(3), yte.mean().round(3))

rng = np.random.default_rng(42)  # one shared augmentation + one shared shifted test set for both models
vol_sets = [Xtr] + [random_aug(Xtr, rng) for _ in range(N_AUG)]
Xte_shift = perturb(Xte, np.random.default_rng(42), **SHIFT)
print("perturbations done %.0fs" % (time.time() - T0))

res = {}
for name, feat, make, grid in (("baseline", seq_features, mlp, MLP_GRID), ("improved", radiomics_features, lgb, LGB_GRID)):
    F = [feat(v) for v in vol_sets]; Fc, Fs = feat(Xte), feat(Xte_shift)
    print(name, "features", F[0].shape, "%.0fs" % (time.time() - T0))
    best = tune(make, grid, F, ytr)
    runs = [evaluate(make(best, s).fit(np.concatenate(F), np.tile(ytr, len(F))), Fc, Fs, yte) for s in SEEDS]  # test used once
    res[name] = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in runs[0]}
    print(name, res[name], "%.0fs" % (time.time() - T0))

m = {}
for name in res:
    for k, (mu, sd) in res[name].items():
        key = {"auc_shift": "score", "auc_clean": "clean_auc", "acc_shift": "accuracy_shifted"}[k]
        m[f"{name}_{key}"], m[f"{name}_{key}_std"] = mu, sd
m["improvement"] = m["improved_score"] - m["baseline_score"]
if not all(np.isfinite(v) for v in m.values()): sys.exit("non-finite metrics")

os.makedirs("figures", exist_ok=True)
labels, w = ["Shifted AUC", "Clean AUC", "Shifted acc."], 0.38
for j, nm in enumerate(("baseline", "improved")):
    ks = ["score", "clean_auc", "accuracy_shifted"]
    plt.bar(np.arange(3) + j * w, [m[f"{nm}_{k}"] for k in ks], w, yerr=[m[f"{nm}_{k}_std"] for k in ks], label=nm)
plt.xticks(np.arange(3) + w / 2, labels); plt.ylim(0.4, 1); plt.legend(); plt.title("NoduleMNIST3D test"); plt.savefig("figures/comparison.png", dpi=120)

json.dump({
    "question": "Can a tuned gradient-boosting model on radiomics-style 3D features stay more accurate than a lightweight neural-style slice-sequence model when lung-nodule CT volumes are perturbed to mimic a different scanner?",
    "method": "NoduleMNIST3D official split (train+val used as training data, CV for tuning); both models trained on clean + 2 randomly scanner-perturbed copies; evaluated on the official test split after a fixed simulated shift (blur, noise, gain, offset).",
    "dataset": {"name": "NoduleMNIST3D (MedMNIST v2, LIDC-IDRI)", "source_url": URL, "n_rows": int(len(Xtr) + len(Xte)),
                "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "same_as_paper": False, "baseline_is_papers_method": False},
    "metric_name": "ROC-AUC on scanner-shifted test split", "higher_is_better": True,
    "baseline": "sklearn MLPClassifier on the 28 axial slices (7x7 pooled) as a sequence vector; stand-in for a lightweight CNN-LSTM; small CV random search.",
    "improved": "LightGBM on hand-built 3D radiomics-style features, tuned by CV random search with the same number of draws.",
    "metrics": m,
    "notes": "Official test split is ~19% of the data. Train+val merged for training/CV. Shift parameters are fixed a priori, not tuned. MLP is not a true CNN-LSTM; results on 28^3 volumes may not transfer to full-resolution CT. Seeds 42-44 vary model randomness only; the test set is small so AUC differences can be within noise."
}, open("results.json", "w", encoding="utf-8"), indent=2)
print("done", json.dumps(m, indent=1))
