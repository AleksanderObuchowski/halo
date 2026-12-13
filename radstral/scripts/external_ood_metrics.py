"""Patient and study bootstrap metrics for frozen external evaluations."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def interval(estimates):
    finite = np.asarray(estimates)
    finite = finite[np.isfinite(finite)]
    return {
        "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
        "valid_bootstraps": len(finite),
    }


def group_samples(groups, replicates, seed):
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    for picked in rng.integers(len(members), size=(replicates, len(members))):
        yield np.concatenate([members[i] for i in picked])


def classification(rows, labels, scores, label_sets, replicates, seed):
    target = np.array([[row["labels"].get(label) for label in labels] for row in rows], dtype=float)
    scores = np.asarray(scores)
    if scores.shape != target.shape or not np.isfinite(scores).all():
        raise ValueError("Classification scores must be finite and match target shape")
    known = np.isfinite(target)

    def auc(indices):
        result = np.full(len(labels), np.nan)
        for col in range(len(labels)):
            selected = indices[known[indices, col]]
            truth = target[selected, col]
            if len(truth) and truth.min() != truth.max():
                result[col] = roc_auc_score(truth, scores[selected, col])
        return result

    groups = [str(row.get("patient_id") or row["id"]) for row in rows]
    point = auc(np.arange(len(rows)))
    boot = np.stack([auc(idx) for idx in group_samples(groups, replicates, seed)])
    per_class = {
        label: dict(
            auroc=float(point[i]) if np.isfinite(point[i]) else None,
            positive=int((target[:, i] == 1).sum()),
            negative=int((target[:, i] == 0).sum()),
            unknown=int((~known[:, i]).sum()),
            **interval(boot[:, i]),
        )
        for i, label in enumerate(labels)
    }
    macros = {}
    for name, members in label_sets.items():
        columns = [labels.index(label) for label in members if np.isfinite(point[labels.index(label)])]
        samples = boot[:, columns]
        valid = np.isfinite(samples).all(axis=1)
        estimates = samples[valid].mean(axis=1) if columns else []
        macros[name] = dict(
            auroc=float(point[columns].mean()) if columns else None,
            evaluable_labels=len(columns),
            requested_labels=len(members),
            **interval(estimates),
        )
    return {"n": len(rows), "groups": len(set(groups)), "macro": macros, "per_class": per_class}


def retrieval(similarity, rows, ks, replicates, seed, positive_keys=None):
    similarity = np.asarray(similarity)
    if similarity.shape != (len(rows), len(rows)) or not np.isfinite(similarity).all():
        raise ValueError("Retrieval requires a finite square paired similarity matrix")
    keys = np.asarray(positive_keys if positive_keys is not None else [row["id"] for row in rows])
    groups = [str(row.get("patient_id") or row["id"]) for row in rows]
    samples = list(group_samples(groups, replicates, seed))
    result = {}
    for direction, matrix in (("i2t", similarity), ("t2i", similarity.T)):
        order = np.argsort(-matrix, axis=1, kind="stable")[:, : max(ks)]
        hits = keys[order] == keys[:, None]
        for k in ks:
            success = hits[:, :k].any(axis=1)
            result[f"{direction}_r@{k}"] = dict(
                recall=float(success.mean()), **interval([success[idx].mean() for idx in samples])
            )
    return {"n": len(rows), "groups": len(set(groups)), "gallery": "fixed for bootstrap", "recall": result}
