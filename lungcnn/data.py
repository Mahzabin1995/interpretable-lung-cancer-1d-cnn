"""Strict data contract, semantic labels, duplicate isolation, train-only preparation."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = (
    "AGE", "GENDER", "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
    "CHRONIC_DISEASE", "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL_CONSUMING",
    "COUGHING", "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
)
TARGET = "LUNG_CANCER"

def counts(y):
    return {str(k): int((y == k).sum()) for k in (0, 1)}

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def header(name):
    return "_".join(str(name).strip().upper().replace("_", " ").split())

def encode(frame):
    """Accept raw Kaggle-style 1/2 symptoms and YES/NO outcome only."""
    f = frame.copy()
    f.columns = [header(c) for c in f.columns]
    if f.columns.duplicated().any() or set(f.columns) != set((*FEATURES, TARGET)):
        raise ValueError("CSV must contain exactly the 15 named features and LUNG_CANCER")
    if f.isna().any().any():
        raise ValueError("Missing entries require a documented upstream resolution")
    age = pd.to_numeric(f["AGE"], errors="raise")
    if not np.isfinite(age).all() or not age.between(0, 120).all():
        raise ValueError("AGE must be finite years 0–120")
    def labels(series, mapping, title):
        values = series.astype(str).str.strip().str.upper().map(mapping)
        if values.isna().any():
            raise ValueError(f"Unexpected encoded values in {title}; verify source semantics")
        return values.astype(int)
    out = pd.DataFrame({"AGE": age.astype(float),
                        "GENDER": labels(f["GENDER"], {"F":0, "M":1}, "GENDER")})
    for c in FEATURES[2:]:
        v = pd.to_numeric(f[c], errors="raise")
        if not v.isin([1, 2]).all():
            raise ValueError(f"{c}: expected documented raw 1=No, 2=Yes")
        out[c] = v.astype(int)-1
    out[TARGET] = labels(f[TARGET], {"NO":0, "YES":1}, TARGET)
    return out

def prepare(frame):
    f = encode(frame)
    before = counts(f[TARGET].to_numpy())
    # Exact feature duplicates cannot enter separate splits. Distinct outcomes for
    # identical profiles are not silently relabeled or discarded.
    conflicts = f.groupby(list(FEATURES), sort=False)[TARGET].nunique()
    if (conflicts > 1).any():
        raise ValueError("Identical feature profiles with conflicting labels; resolve provenance or use grouped protocol")
    clean = f.drop_duplicates().reset_index(drop=True)
    y = clean[TARGET].to_numpy(dtype=int)
    if min(counts(y).values()) < 10:
        raise ValueError("Need at least 10 unique observations in each class")
    audit = {"raw_rows":len(f), "raw_target_counts":before,
             "duplicate_rows_removed":len(f)-len(clean),
             "unique_rows":len(clean), "unique_target_counts":counts(y),
             "mapping":{"NO":0,"YES":1}}
    return clean[list(FEATURES)].to_numpy(dtype=np.float32), y, audit

@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

def make_split(y, seed=42):
    indices = np.arange(len(y))
    dev, te = train_test_split(indices, test_size=.2, stratify=y, random_state=seed)
    tr, va = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=seed)
    if any(len(np.unique(y[a])) != 2 for a in (tr, va, te)):
        raise ValueError("Every partition must contain both classes")
    return Split(tr, va, te)

def resample(y, train_indices, seed):
    """Return only training row indices, duplicating whichever class is minority."""
    rng = np.random.default_rng(seed)
    subsets = [train_indices[y[train_indices] == k] for k in (0, 1)]
    n = max(map(len, subsets))
    if any(len(a) == 0 for a in subsets):
        raise ValueError("Both training classes required")
    rows = np.concatenate([np.concatenate((a, rng.choice(a, n-len(a), replace=True)))
                           for a in subsets])
    return rng.permutation(rows)

def scale(x, split):
    scaler = StandardScaler().fit(x[split.train])
    return scaler.transform(x).astype(np.float32), scaler

def synthetic(seed=123, n=120):
    """Fabricated test fixture; variables are not medical observations or relationships."""
    if n < 60:
        raise ValueError("Synthetic size must be at least 60")
    rng = np.random.default_rng(seed)
    labels = np.zeros(n, dtype=int)
    labels[:n//3] = 1
    rng.shuffle(labels)
    d = {"AGE": rng.integers(30,90,n), "GENDER":rng.choice(["F","M"],n)}
    for i,c in enumerate(FEATURES[2:]):
        p = np.where(labels==1, .65 if i%3==0 else .5, .25 if i%3==0 else .5)
        d[c] = 1 + (rng.random(n) < p).astype(int)
    d[TARGET] = np.where(labels==1,"YES","NO")
    return pd.DataFrame(d)
