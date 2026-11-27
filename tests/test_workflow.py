
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.window import centered_window

spec = importlib.util.spec_from_file_location('revised_workflow', ROOT / 'main.py')
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.features = np.arange(50 * 3, dtype=np.float32).reshape(50, 3) + 1

    def test_middle(self):
        np.testing.assert_array_equal(centered_window(self.features, 25), self.features[10:41])

    def test_first_residue_stays_at_center(self):
        value = centered_window(self.features, 0)
        self.assertEqual(value.shape, (31, 3))
        self.assertTrue(np.all(value[:15] == 0))
        np.testing.assert_array_equal(value[15:], self.features[:16])

    def test_last_residue_stays_at_center(self):
        value = centered_window(self.features, 49)
        np.testing.assert_array_equal(value[:16], self.features[-16:])
        self.assertTrue(np.all(value[16:] == 0))

    def test_single_residue_and_invalid(self):
        value = centered_window(self.features[:1], 0)
        np.testing.assert_array_equal(value[15], self.features[0])
        self.assertEqual(np.count_nonzero(value), 3)
        for index in (-1, 50):
            with self.assertRaises(ValueError):
                centered_window(self.features, index)
        with self.assertRaises(ValueError):
            centered_window(np.full((31, 3), np.nan), 15)


class WorkflowTests(unittest.TestCase):
    def test_original_sources_and_syntax(self):
        hashes = workflow.verify_sources()
        self.assertIn('baseline/multiview/train.py', hashes)
        for path in ROOT.rglob('*.py'):
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))

    def test_metric_names_follow_original_entries(self):
        for mode, module in workflow.MODULES.items():
            source = ROOT / 'baseline' / Path(*module.split('.')).with_suffix('.py')
            text = source.read_text(encoding='utf-8-sig')
            expected = workflow.METRICS[mode]
            if mode == 'sequence':
                self.assertIn('"' + expected + '"', text)
            elif mode == 'multiview':
                self.assertIn('adaptive_multiview_5fold_metrics_{args.structure_feature_mode}.json', text)
                self.assertEqual(expected, 'adaptive_multiview_5fold_metrics_structure.json')
            else:
                self.assertIn('structure_only_5fold_metrics_{args.structure_feature_mode}_pool_{CFG.pooling_type}_{threshold_tag}.json', text)
                self.assertEqual(expected, 'structure_only_5fold_metrics_structure_pool_mean_thr_8p0.json')

    def test_reuse_rejects_wrong_signature_and_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            args = types.SimpleNamespace(results_dir=Path(directory))
            checkpoints = {}
            for i in range(5):
                path = Path(directory) / f'fold_{i}.pth'
                path.write_bytes(bytes([i]))
                checkpoints[str(path)] = workflow.sha256(path)
            data = {'metrics': {'revised_run_signature': 'test', 'folds': [{}] * 5,
                                'checkpoint_sha256': checkpoints}}
            workflow.write_json(workflow.metrics_path(args, 'sequence'), data)
            self.assertTrue(workflow.completed(args, 'sequence', 'test'))
            self.assertFalse(workflow.completed(args, 'sequence', 'other'))
            Path(next(iter(checkpoints))).write_bytes(b'changed')
            self.assertFalse(workflow.completed(args, 'sequence', 'test'))

    def test_sequence_adapter_and_prediction_metadata(self):
        
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = types.SimpleNamespace(results_dir=root / 'results', project_root=root,
                                         mode='sequence', use_amp=False)
            cache = root / 'features.npz'
            cache.write_bytes(b'cached features')
            state = {'sequence_cache_path': str(cache), 'sequence_cache_sha256': workflow.sha256(cache),
                     'cache_dir': str(root), 'num_samples': 10, 'graph_node_dim': 74, 'edge_dim': 3,
                     'folds': [{'train_indices': [], 'val_indices': [], 'test_indices': [2*i, 2*i+1]} for i in range(5)],
                     'sample_identity': [{'protein_id': str(i), 'label': i % 2} for i in range(10)],
                     'specification': {'source_sha256': {}, 'baseline_configs': {'sequence': {'batch_size': 32}},
                                       'feature_representation': {'radius': 15}}}
            fake = types.SimpleNamespace(__file__='bundled/original/main.py')

            def fake_train():
                self.assertNotIn('--batch_size', sys.argv)  
                with self.assertRaisesRegex(RuntimeError, 'Refusing fragment-only'):
                    fake.extract_esm2_features()
                paths = []
                for i in range(5):
                    path = root / f'weight_{i}.pth'
                    path.write_bytes(bytes([i]))
                    paths.append(str(path))
                workflow.write_json(workflow.metrics_path(args, 'sequence'), {'metrics': {
                    'num_samples': 10, 'folds': [{'test_metrics': {'y_true': [0., 1.]}} for _ in range(5)],
                    'cross_validation': {}, 'oof_predictions': {}, 'model_paths': paths}})
            fake.main = fake_train
            fake_utils = types.ModuleType('sequence.sequence_baseline.utils')
            fake_utils.save_metrics = lambda data, path: workflow.write_json(path, {'metrics': data})
            with patch.dict(sys.modules, {'sequence.sequence_baseline.utils': fake_utils}), \
                 patch.object(workflow.importlib, 'import_module', return_value=fake), \
                 patch.object(sys, 'argv', ['test']):
                workflow.run_stage(args, state, 'test')
            result = workflow.read_json(workflow.metrics_path(args, 'sequence'))['metrics']
            self.assertEqual(result['oof_predictions']['sample_indices'], list(range(10)))
            self.assertEqual(result['training_config']['batch_size'], 32)
            self.assertTrue(workflow.completed(args, 'sequence', 'test'))


if __name__ == '__main__':
    unittest.main()
