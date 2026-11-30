"""Embeddings loading, traversal direction (linear model or PCA) and diagnostics."""

import pickle as pkl

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score


def load_embeddings(path, id_col="ID"):
    """Return a DataFrame indexed by string ID, with only the dim1..dimN columns."""
    df = pd.read_csv(path, dtype={id_col: str})
    dims = sorted((c for c in df.columns if c.startswith("dim") and c[3:].isdigit()),
                  key=lambda c: int(c[3:]))
    if not dims:
        raise ValueError(f"No dim<k> columns in {path}")
    df = df.set_index(id_col)[dims]
    if df.index.duplicated().any():
        raise ValueError(f"Duplicated IDs in {path}")
    return df


def _normalize(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / np.linalg.norm(v)


def linear_direction(path):
    """Coefficients of a linear classifier/regressor saved as .joblib (sklearn) or .pkl (dict with 'coef')."""
    if path.endswith(".joblib"):
        coef = np.asarray(joblib.load(path).coef_)
        if coef.ndim == 2:
            if coef.shape[0] != 1:
                raise ValueError(f"Multi-class model ({coef.shape[0]} directions) not supported: {path}")
            coef = coef[0]
    elif path.endswith(".pkl"):
        with open(path, "rb") as f:
            coef = pkl.load(f)["coef"]
    else:
        raise ValueError("Unsupported weight file type. Supported: .joblib, .pkl (dict with 'coef')")
    return _normalize(coef)


def pca_direction(embds, dim):
    """Principal axis ``dim`` (0-based) of the given embeddings."""
    pca = PCA(n_components=dim + 1).fit(embds.values)
    return _normalize(pca.components_[dim])


def project(embds, direction):
    return pd.Series(embds.values @ direction, index=embds.index, name="projection")


def diagnostics(direction, proj_fit, proj_target, embds_fit):
    """Stats saved in the manifest (and printed): distribution shift and variance explained."""
    y = np.r_[np.ones(len(proj_fit)), np.zeros(len(proj_target))]
    auc = roc_auc_score(y, np.r_[proj_fit.values, proj_target.values])
    cov = np.cov(embds_fit.values.T)
    return {
        "fit_projection_mean": float(proj_fit.mean()),
        "fit_projection_std": float(proj_fit.std()),
        "target_projection_mean": float(proj_target.mean()),
        "target_projection_std": float(proj_target.std()),
        "fit_vs_target_auc": float(max(auc, 1 - auc)),
        "variance_explained": float(direction @ cov @ direction / np.trace(cov)),
    }
