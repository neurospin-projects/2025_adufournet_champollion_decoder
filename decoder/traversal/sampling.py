"""Selection of the subjects to traverse."""

import numpy as np


def select_subjects(proj_target, quantile_reference, *, subjects=None, sample_quantiles=None, n_subs=10):
    """Return a list of groups ``{"name": str, "quantile": float | None, "subjects": [ids]}``.

    proj_target : pd.Series
        Projections of the target dataset (index = subject ID).
    quantile_reference : pd.Series
        Projections defining the quantile values (fit dataset: reference by default).
    subjects : list[str] | None
        Explicit subjects -> group "custom" (order kept, duplicates removed).
    sample_quantiles : list[float] | None
        For each q, the ``n_subs`` target subjects closest to the q-quantile of
        ``quantile_reference`` -> group "q{q}". q=0 / q=1 give the n lowest / highest.
    """
    groups = []
    if subjects:
        subjects = list(dict.fromkeys(str(s) for s in subjects))
        missing = [s for s in subjects if s not in proj_target.index]
        if missing:
            raise KeyError(f"Subjects not found in target embeddings: {missing}")
        groups.append({"name": "custom", "quantile": None, "subjects": subjects})

    for q in sample_quantiles or []:
        if not 0. <= q <= 1.:
            raise ValueError(f"Sampling quantile must be in [0, 1], got {q}")
        if q == 0.:
            ids = proj_target.nsmallest(n_subs).index
        elif q == 1.:
            ids = proj_target.nlargest(n_subs).index
        else:
            value = np.quantile(quantile_reference.values, q)
            ids = (proj_target - value).abs().nsmallest(n_subs).index
        groups.append({"name": f"q{q:g}", "quantile": float(q), "subjects": [str(i) for i in ids]})

    if not groups:
        raise ValueError("Give at least one of `subjects` or `sample_quantiles`.")
    return groups
