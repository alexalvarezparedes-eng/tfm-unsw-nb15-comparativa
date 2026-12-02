import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

import os
DATA = os.environ.get("UNSW_DATA", "/home/claude/data")
RES = os.environ.get("UNSW_RES", "/home/claude/res")
CAT = ["proto", "service", "state"]
FAMILIES = ["Normal","Analysis","Backdoor","DoS","Exploits","Fuzzers","Generic","Reconnaissance","Shellcode","Worms"]

def load_raw():
    tr = pd.read_csv(f"{DATA}/UNSW_NB15_training-set.csv")
    te = pd.read_csv(f"{DATA}/UNSW_NB15_testing-set.csv")
    tr.columns = [c.strip().lstrip("﻿") for c in tr.columns]
    te.columns = [c.strip().lstrip("﻿") for c in te.columns]
    for d in (tr, te):
        d.drop(columns=["id"], inplace=True)
        d["attack_cat"] = d["attack_cat"].astype(str).str.strip()
    return tr, te

# Atributos excluidos por escenario (E8: sin los atributos de tiempo de vida). Se fija con UNSW_DROP="sttl,dttl,ct_state_ttl".
DROP = [c for c in os.environ.get("UNSW_DROP", "").split(",") if c]
TTL = ["sttl", "dttl", "ct_state_ttl"]

def feature_cols(df):
    return [c for c in df.columns if c not in ("attack_cat", "label") and c not in DROP]

def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))

def make_pre(num_cols, cat_cols=None):
    cat_cols = CAT if cat_cols is None else cat_cols
    tr = []
    if cat_cols: tr.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.001, sparse_output=False), cat_cols))
    if num_cols: tr.append(("num", Pipeline([("log", FunctionTransformer(slog, feature_names_out="one-to-one")), ("sc", StandardScaler())]), num_cols))
    return ColumnTransformer(tr)

from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

MODELS = ["LR", "RF", "XGB", "MLP"]
NAMES = {"LR": "Regresión logística", "RF": "Random Forest", "XGB": "XGBoost", "MLP": "Perceptrón multicapa"}

def make_model(name, task, seed=0):
    if name == "LR":
        return LogisticRegression(max_iter=3000, random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_jobs=1, random_state=seed)
    if name == "XGB":
        return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed,
                             eval_metric="logloss" if task == "bin" else "mlogloss")
    if name == "MLP":
        return MLPClassifier(early_stopping=True, validation_fraction=0.1, max_iter=200,
                             n_iter_no_change=10, random_state=seed)

SPACES = {
    "LR": {"clf__C": loguniform(1e-3, 1e2)},
    "RF": {"clf__n_estimators": randint(100, 501), "clf__max_depth": [None, 10, 20, 30, 40],
           "clf__min_samples_leaf": randint(1, 6), "clf__max_features": ["sqrt", "log2", 0.3, 0.5]},
    "XGB": {"clf__n_estimators": randint(100, 801), "clf__max_depth": randint(3, 11),
            "clf__learning_rate": loguniform(0.01, 0.3), "clf__subsample": uniform(0.6, 0.4),
            "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": loguniform(1, 20),
            "clf__reg_lambda": loguniform(1e-3, 10)},
    "MLP": {"clf__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128), (256, 128, 64)],
            "clf__alpha": loguniform(1e-6, 1e-2), "clf__learning_rate_init": loguniform(1e-4, 1e-2),
            "clf__batch_size": [256, 512, 1024]},
}

# Espacios ampliados (E2b) para los modelos cuya configuración seleccionada quedó en el límite del espacio original
SPACES_V2 = {
    "LR": {"clf__C": loguniform(1e-3, 1e4)},
    "XGB": dict(SPACES["XGB"], **{"clf__max_depth": randint(3, 17)}),
    "MLP": dict(SPACES["MLP"], **{"clf__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128), (256, 128, 64),
                                                              (512, 256), (512, 256, 128), (512, 256, 128, 64)]}),
}

def xy(df, task, cols=None):
    X = df[cols if cols is not None else feature_cols(df)]
    if task == "bin":
        y = df["label"].to_numpy()
    else:
        y = df["attack_cat"].map({f: i for i, f in enumerate(FAMILIES)}).to_numpy()
    return X, y

def pipe(name, task, num_cols, seed=0, params=None, cat_cols=None):
    p = Pipeline([("pre", make_pre(num_cols, cat_cols)), ("clf", make_model(name, task, seed))])
    if params: p.set_params(**params)
    return p
