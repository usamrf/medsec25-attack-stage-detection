"""Shared data preparation for the MedSec-25 attack-stage experiments."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

SEED = 42
STAGES = ["Benign", "Reconnaissance", "Initial access", "Lateral movement", "Exfiltration"]
IDENTIFIERS = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]
PORTS = ["Src Port", "Dst Port"]


def load(path):
    df = pd.read_csv(path, low_memory=False)
    y = df["Label"].map({s: i for i, s in enumerate(STAGES)}).to_numpy()
    X = df.drop(columns=IDENTIFIERS + ["Label"]).astype("float64").replace([np.inf, -np.inf], np.nan)
    return df, X, y


def models(weighted=False):
    cw = "balanced" if weighted else None
    return {
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight=cw),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight=cw),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), batch_size=1024, early_stopping=True,
                             n_iter_no_change=5, max_iter=50, random_state=SEED),
        "Logistic Regression": LogisticRegression(random_state=SEED, max_iter=1000, class_weight=cw),
        "Ridge Classifier": RidgeClassifier(random_state=SEED, class_weight=cw),
    }


def random_split(y):
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)


def temporal_split(df, y):
    """Within each stage, train on the earliest 80% of flows and test on the latest 20%.

    Flows that share the boundary timestamp are kept together in the test set.
    """
    t = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p").to_numpy()
    train, test = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        cut = np.sort(t[idx])[int(0.8 * len(idx))]
        train.append(idx[t[idx] < cut])
        test.append(idx[t[idx] >= cut])
    return np.concatenate(train), np.concatenate(test)


def prepare(X, y, train, test, smote=True, k=25):
    """Impute, oversample, scale and select features; everything is fitted on training data."""
    Xtr, Xte = X.iloc[train], X.iloc[test]
    mean = Xtr.mean()
    Xtr, Xte, ytr = Xtr.fillna(mean), Xte.fillna(mean), y[train]
    if smote:
        Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    selector = SelectKBest(f_classif, k=k).fit(Xtr_s, ytr)
    return selector.transform(Xtr_s), ytr, selector.transform(Xte_s), y[test], list(X.columns[selector.get_support()])
