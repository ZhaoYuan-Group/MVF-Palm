from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.graph_normalization import normalize_fold_graphs


class Tensor(np.ndarray):
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def new_tensor(self, values):
        return np.asarray(values, dtype=self.dtype).view(Tensor)


class Graph:
    def __init__(self, values):
        self.x = np.asarray(values, dtype=np.float32).view(Tensor)

    def clone(self):
        return Graph(self.x.copy())


class GraphNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.graphs = [
            Graph([[1, 0.2, 7], [3, 0.4, 8]]),
            Graph([[5, 0.6, 9]]),
            Graph([[100, 1, 10]]),
            Graph([[-100, 0, 11]]),
        ]

    def test_train_nodes_only_and_held_out_transform(self):
        normalized, stats = normalize_fold_graphs(self.graphs, [0, 1])
        np.testing.assert_allclose(stats["mean"], [3, 0.4])
        np.testing.assert_allclose(stats["var"], [8 / 3, 0.08 / 3], rtol=1e-6)
        self.assertEqual(stats["n_samples_seen"], 3)
        training = np.vstack([graph.x[:, :2] for graph in normalized[:2]])
        np.testing.assert_allclose(training.mean(axis=0), 0, atol=1e-6)
        np.testing.assert_allclose(training.std(axis=0), 1, atol=1e-6)
        for index in (2, 3):
            expected = (self.graphs[index].x[:, :2] - stats["mean"]) / stats["scale"]
            np.testing.assert_allclose(normalized[index].x[:, :2], expected, rtol=1e-6)
        self.graphs[2].x[:, :2] = [1e8, 0.01]
        self.graphs[3].x[:, :2] = [-1e8, 0.99]
        other, other_stats = normalize_fold_graphs(self.graphs, [0, 1])
        self.assertEqual(stats, other_stats)
        np.testing.assert_array_equal(normalized[0].x, other[0].x)

    def test_original_graphs_and_other_features_unchanged_across_folds(self):
        original = [graph.x.copy() for graph in self.graphs]
        normalized, _ = normalize_fold_graphs(self.graphs, [0, 1])
        _, second = normalize_fold_graphs(self.graphs, [1, 2])
        np.testing.assert_allclose(second["mean"], [52.5, 0.8])
        repeated, _ = normalize_fold_graphs(self.graphs, [0, 1])
        for raw, saved, first, again in zip(self.graphs, original, normalized, repeated):
            np.testing.assert_array_equal(raw.x, saved)
            np.testing.assert_array_equal(first.x[:, 2:], saved[:, 2:])
            np.testing.assert_array_equal(first.x, again.x)
            self.assertFalse(np.shares_memory(first.x, raw.x))

    def test_constant_features_and_disabled_normalization(self):
        graphs = [Graph([[2, 0.5, 4], [2, 0.5, 5]]), Graph([[4, 0.9, 6]])]
        normalized, stats = normalize_fold_graphs(graphs, [0])
        self.assertEqual(stats["scale"], [1, 1])
        np.testing.assert_array_equal(normalized[0].x[:, :2], 0)
        unchanged, stats = normalize_fold_graphs(graphs, [], enabled=False)
        self.assertIs(unchanged, graphs)
        self.assertIsNone(stats)
        with self.assertRaises(ValueError):
            normalize_fold_graphs(graphs, [])


if __name__ == "__main__":
    unittest.main()
