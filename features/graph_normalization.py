import numpy as np
from sklearn.preprocessing import StandardScaler


def normalize_fold_graphs(graphs, train_indices, enabled=True):
    if not enabled:
        return graphs, None
    train_values = [graphs[int(index)].x[:, :2].detach().cpu().numpy() for index in train_indices]
    if not train_values:
        raise ValueError("ECD/RSA normalization requires training graphs.")
    scaler = StandardScaler().fit(np.vstack(train_values))
    normalized = []
    for graph in graphs:
        out = graph.clone()
        values = scaler.transform(graph.x[:, :2].detach().cpu().numpy())
        out.x[:, :2] = out.x.new_tensor(values)
        normalized.append(out)
    statistics = {
        "features": ["ECD", "RSA"],
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
        "n_samples_seen": int(scaler.n_samples_seen_),
    }
    return normalized, statistics
