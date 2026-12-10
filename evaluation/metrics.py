"""ACT class 0 is sitting. Compute participant means separately from pooled scores."""
import numpy as np
from nautilus_training.act_final import aggregate


def summarize(target, prediction, participant_ids):
    y, p, members = map(np.asarray, (target, prediction, participant_ids))
    if y.ndim != 2 or y.shape != p.shape or y.shape[1] != 42 or members.shape != (len(y),) or not len(y):
        raise ValueError("Expected labels [N,42] and one participant per sequence")
    if not np.isin(y, [0, 1]).all() or not np.isin(p, [0, 1]).all():
        raise ValueError("Class labels must be 0 or 1")
    _, group = np.unique(members, return_inverse=True)
    cells = 4 * group.reshape(-1, 1) + 2 * y.astype(np.int64) + p.astype(np.int64)
    cm = np.bincount(cells.ravel(), minlength=4 * (int(group.max()) + 1)).reshape(-1, 2, 2)
    result = aggregate(cm)
    result.pop("participant_metrics")
    return result
