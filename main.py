




import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASELINE = HERE / 'baseline'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASELINE))

MODULES = {
    'sequence': 'sequence.sequence_baseline.main',
    'structure': 'structure.structure_only.main',
    'multiview': 'multiview.main',
}
METRICS = {
    'sequence': 'sequence_cnn_lstm_5fold_metrics.json',
    'structure': 'structure_only_5fold_metrics_structure_pool_mean_thr_8p0.json',
    'multiview': 'adaptive_multiview_5fold_metrics_structure.json',
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode('utf-8')).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def verify_sources():
    manifest = read_json(HERE / 'manifests' / 'baseline_manifest.json')
    for relative, record in manifest.items():
        if sha256(BASELINE / relative) != record['sha256']:
            raise RuntimeError(f'Bundled baseline source changed: {relative}')
    return {str(p.relative_to(HERE)).replace('\\', '/'): sha256(p)
            for p in sorted(HERE.rglob('*.py'))
            if not any(part in ('cache', 'results', '__pycache__', 'tests') for part in p.relative_to(HERE).parts)}


def runtime(args):
    import torch
    import numpy as np
    from sequence.sequence_baseline.config import CFG as seq
    from structure.structure_only.config import CFG as struct
    from multiview.config import CFG as mv
    for cfg in (seq, struct, mv):
        cfg.use_amp = args.use_amp
    
    assert seq.seed == struct.seed == mv.seed == 42
    assert seq.max_len == 31 and seq.batch_size == struct.batch_size == mv.batch_size == 32
    assert struct.pooling_type == 'mean' and struct.graph_encoder_type == 'gine'
    assert struct.use_target_anchor_features and struct.use_dssp_features
    config = {}
    for name, cfg in [('sequence', seq), ('structure', struct), ('multiview', mv)]:
        config[name] = {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(cfg).items()}
    return torch, np, config


def input_arguments(args):
    return argparse.Namespace(
        pos_csv=str(args.project_root / 'data/posi_frg.csv'),
        neg_csv=str(args.project_root / 'data/nega_frg.csv'),
        pdb_dir=str(args.project_root / 'pdbs'), dssp_dir=str(args.project_root / 'dssp'),
        pos_graph_dir=str(args.project_root / 'gnn_feature/pos-results/hbond_data'),
        neg_graph_dir=str(args.project_root / 'gnn_feature/neg-results/hbond_data'),
        seq_col='Fragment', id_col='ID', site_col='Site', chain_col='Chain',
        graph_dist_threshold=8.0, refresh_graph_cache=False, refresh_cache=False,
    )


def specification(args, configs):
    from structure.structure_only.main import build_graph_cache_path
    inp = input_arguments(args)
    for name in ('pos_csv', 'neg_csv'):
        if not Path(getattr(inp, name)).is_file():
            raise FileNotFoundError(getattr(inp, name))
    for name in ('pdb_dir', 'dssp_dir', 'pos_graph_dir', 'neg_graph_dir'):
        if not Path(getattr(inp, name)).is_dir():
            raise FileNotFoundError(f'Required input directory is missing: {getattr(inp, name)}')
    graph_name = Path(build_graph_cache_path(
        str(args.cache_dir), inp.pos_graph_dir, inp.neg_graph_dir, inp.pdb_dir, inp.dssp_dir
    )).name
    return {
        'method': 'original_baselines_full_protein_esm2_centered31_v1',
        'inputs': {name: {'path': getattr(inp, name), 'sha256': sha256(getattr(inp, name))}
                   for name in ('pos_csv', 'neg_csv')},
        'graph_cache_signature': graph_name,
        'input_paths': vars(inp),
        'baseline_configs': configs, 'source_sha256': verify_sources(),
        'feature_representation': {'esm_model': configs['sequence']['esm_model'],
                                   'chunk_size': 1022, 'chunk_overlap': 128,
                                   'radius': 15, 'target_index': 15, 'boundary_padding': 'zero',
                                   'esm_trainable': False, 'additional_site_channels': False},
        'freeze_encoder_epochs': 3,
    }


def prepare(args, torch, np, spec, signature):
    from sequence.sequence_baseline.config import CFG as seq_cfg
    from sequence.sequence_baseline.main import build_esm_cache_path
    from sequence.sequence_baseline.train import split_indices as seq_split
    from structure.structure_only.train import split_indices as struct_split
    from multiview.train import split_indices as mv_split
    from multiview.data import load_or_build_graphs
    from structure.structure_only.data import read_sequence_dataframe, align_samples_with_graphs
    from features.full_protein import prepare_full_sequence_samples, ensure_full_esm_cache
    from features.window import centered_window

    inp = input_arguments(args)
    cache = args.cache_dir / signature[:20]
    cache.mkdir(parents=True, exist_ok=True)
    samples = read_sequence_dataframe(inp.pos_csv, inp.neg_csv, 'Fragment', 'ID', 'Site', 'Chain')
    labels = samples['label'].to_numpy(dtype=np.float32)
    folds = seq_split(labels)
    for other in (struct_split(labels), mv_split(labels)):
        assert all(np.array_equal(x, y) for a, b in zip(folds, other) for x, y in zip(a, b))
    graphs, graph_path = load_or_build_graphs(inp, str(cache))
    aligned = align_samples_with_graphs(samples, graphs, strict=True)
    columns = ['protein_id', 'chain_norm', 'site_norm', 'sequence', 'label']
    assert aligned[columns].equals(samples[columns]), 'Graph alignment changed sample order'
    node_dims = {int(g.x.shape[1]) for g in aligned['graph']}
    edge_dims = {int(g.edge_attr.shape[1]) for g in aligned['graph']}
    if node_dims != {74} or edge_dims != {3}:
        raise ValueError(f'Unexpected graph dimensions: nodes={node_dims}, edges={edge_dims}')
    del aligned, graphs

    mapped, mapping_report = prepare_full_sequence_samples(samples.rename(columns={'sequence': 'fragment'}), inp.pdb_dir)
    manifest, hidden_dim, full_manifest_path = ensure_full_esm_cache(
        samples=mapped, cache_dir=str(args.esm_cache_dir), model_name=seq_cfg.esm_model,
        device=seq_cfg.device, chunk_size=1022, chunk_overlap=128,
        use_amp=args.use_amp, refresh=False,
    )
    feature_path = Path(build_esm_cache_path(str(cache), samples, inp.pos_csv, inp.neg_csv))
    if not feature_path.exists():
        print(f'[PREPARE] Write centered features: {len(samples)} x 31 x {hidden_dim}', flush=True)
        scratch = cache / 'local31_build.npy'
        features = np.lib.format.open_memmap(scratch, mode='w+', dtype=np.float32,
                                             shape=(len(samples), 31, hidden_dim))
        for sequence_key, group in mapped.groupby('sequence_key', sort=False):
            entry = manifest['entries'][sequence_key]
            full = np.load(args.esm_cache_dir / 'full_sequence_esm2' / entry['file'], mmap_mode='r')
            for index, row in group.iterrows():
                features[index] = centered_window(full, int(row['target_index']))
        features.flush()
        temporary = feature_path.with_name(feature_path.name + '.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, features=features)
        del features
        scratch.unlink()
        temporary.replace(feature_path)
    else:
        print(f'[PREPARE] Reuse revised local-31 features: {feature_path}', flush=True)
    identities = mapped[['protein_id', 'actual_chain', 'site_norm', 'label']].to_dict('records')
    state = {
        'run_signature': signature, 'specification': spec,
        'cache_dir': str(cache), 'sequence_cache_path': str(feature_path),
        'sequence_cache_sha256': sha256(feature_path),
        'graph_cache_path': graph_path, 'esm_manifest_path': full_manifest_path,
        'mapping_report': mapping_report, 'sample_identity': identities,
        'num_samples': len(samples), 'num_positive': int(labels.sum()),
        'num_negative': int(len(labels) - labels.sum()), 'graph_node_dim': 74, 'edge_dim': 3,
        'folds': [{name: idx.tolist() for name, idx in zip(('train_indices', 'val_indices', 'test_indices'), fold)}
                  for fold in folds],
    }
    write_json(args.results_dir / 'run_manifest.json', state)
    print(f"[READY] samples={state['num_samples']}, positive={state['num_positive']}, negative={state['num_negative']}")
    print(f'[READY] ESM={hidden_dim}; sequence input=(31, {hidden_dim}); graph=74; edge=3; batch=32')


def load_state(args, signature):
    path = args.results_dir / 'run_manifest.json'
    if not path.exists():
        raise RuntimeError('Run --mode prepare before training.')
    state = read_json(path)
    if state['run_signature'] != signature:
        raise RuntimeError('Inputs, code or settings changed. Select a new RESULTS_DIR and run prepare again.')
    if not Path(state['sequence_cache_path']).exists() or not Path(state['graph_cache_path']).exists():
        raise RuntimeError('Prepared feature cache missing. Run --mode prepare again.')
    return state


def metrics_path(args, mode):
    return args.results_dir / mode / 'metrics' / METRICS[mode]


def completed(args, mode, signature):
    path = metrics_path(args, mode)
    if not path.exists():
        return False
    data = read_json(path).get('metrics', {})
    if data.get('revised_run_signature') != signature or len(data.get('folds', [])) != 5:
        return False
    checkpoints = data.get('checkpoint_sha256', {})
    return len(checkpoints) == 5 and all(Path(p).is_file() and sha256(p) == digest
                                        for p, digest in checkpoints.items())


def run_stage(args, state, signature):
    from sequence.sequence_baseline.utils import save_metrics
    mode = args.mode
    if completed(args, mode, signature):
        print(f'[REUSE] Complete revised {mode} run; signatures and checkpoint hashes match.')
        return
    if mode == 'multiview':
        for dependency in ('sequence', 'structure'):
            if not completed(args, dependency, signature):
                raise RuntimeError(f'Revised {dependency} training must complete first; old experiments cannot initialize this run.')
    if mode != 'structure' and sha256(state['sequence_cache_path']) != state['sequence_cache_sha256']:
        raise RuntimeError('Prepared sequence cache changed. Do not mix feature caches.')

    inp = input_arguments(args)
    cli = ['--pos_csv', inp.pos_csv, '--neg_csv', inp.neg_csv,
           '--save_dir', str(args.results_dir / mode), '--cache_dir', state['cache_dir']]
    if args.use_amp:
        cli += ['--use_amp']
    if mode != 'sequence':
        for key in ('pos_graph_dir', 'neg_graph_dir', 'pdb_dir', 'dssp_dir'):
            cli += ['--' + key, getattr(inp, key)]
        cli += ['--strict_align']
    if mode == 'multiview':
        cli += ['--sequence_pretrained_dir', str(args.results_dir / 'sequence/models'),
                '--structure_pretrained_dir', str(args.results_dir / 'structure/models'),
                '--freeze_encoder_epochs', '3']

    def forbid_fragment_extraction(*unused_args, **unused_kwargs):
        raise RuntimeError('Expected full-protein local-31 cache was not loaded. Refusing fragment-only ESM extraction.')

    module = importlib.import_module(MODULES[mode])
    if mode == 'sequence':
        module.load_esm2_model = forbid_fragment_extraction
        module.extract_esm2_features = forbid_fragment_extraction
    elif mode == 'multiview':
        mv_data = importlib.import_module('multiview.data')
        mv_data.load_esm2_model = forbid_fragment_extraction
        mv_data.extract_esm2_features = forbid_fragment_extraction
    print(f'[TRAIN] Original entry point: {module.__file__}', flush=True)
    print('[TRAIN] Arguments: ' + ' '.join(cli), flush=True)
    sys.argv = [MODULES[mode]] + cli
    module.main()

    path = metrics_path(args, mode)
    payload = read_json(path)['metrics']
    if payload['num_samples'] != state['num_samples'] or len(payload['folds']) != 5:
        raise RuntimeError('Unexpected training sample/fold count')
    for fold, indices in zip(payload['folds'], state['folds']):
        fold.update(indices)
        expected = [state['sample_identity'][i]['label'] for i in indices['test_indices']]
        if fold['test_metrics']['y_true'] != expected:
            raise RuntimeError('Test prediction order differs from prepared folds')
    payload['cross_validation']['split_unit'] = 'site sample'
    payload['sample_identity'] = state['sample_identity']
    payload['oof_predictions']['sample_indices'] = [i for fold in state['folds'] for i in fold['test_indices']]
    payload['revised_run_signature'] = signature
    payload['baseline_source_sha256'] = state['specification']['source_sha256']
    payload['training_config'] = state['specification']['baseline_configs'][mode]
    payload['sequence_representation'] = state['specification']['feature_representation'] if mode != 'structure' else None
    payload['checkpoint_sha256'] = {p: sha256(p) for p in payload['model_paths']}
    payload['graph_node_dim'] = state['graph_node_dim'] if mode != 'sequence' else None
    payload['edge_dim'] = state['edge_dim'] if mode != 'sequence' else None
    save_metrics(payload, str(path))
    print(f'[COMPLETE] {mode}: {path}', flush=True)


def summarize(args, signature):
    names = ('auc', 'acc', 'f1', 'precision', 'recall', 'specificity', 'mcc')
    rows = []
    summary = {}
    for mode in MODULES:
        if not completed(args, mode, signature):
            raise RuntimeError(f'Cannot summarize incomplete {mode} run')
        data = read_json(metrics_path(args, mode))['metrics']
        summary[mode] = data['cv_summary']['test']
        row = {'model': mode}
        for metric in names:
            for statistic in ('mean', 'std'):
                row[f'{metric}_{statistic}'] = summary[mode][metric][statistic]
        rows.append(row)
        print(f"[RESULT] {mode}: AUC={row['auc_mean']:.4f} +/- {row['auc_std']:.4f}; "
              f"F1={row['f1_mean']:.4f}; MCC={row['mcc_mean']:.4f}")
    write_json(args.results_dir / 'comparison.json', {'run_signature': signature, 'test_summary': summary})
    with (args.results_dir / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', *MODULES, 'summarize'], required=True)
    parser.add_argument('--project-root', type=Path, default=HERE)
    parser.add_argument('--results-dir', type=Path, default=HERE / 'results')
    parser.add_argument('--cache-dir', type=Path, default=HERE / 'cache')
    parser.add_argument('--esm-cache-dir', type=Path, default=None)
    parser.add_argument('--use-amp', action='store_true', help='Explicitly enable AMP; baseline default is off.')
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.results_dir = args.results_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    args.esm_cache_dir = ((args.esm_cache_dir or args.cache_dir / 'full_protein') /
                          ('amp' if args.use_amp else 'fp32')).resolve()
    torch, np, configs = runtime(args)
    spec = specification(args, configs)
    signature = digest_json(spec)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    previous = args.results_dir / 'run_manifest.json'
    if previous.exists() and read_json(previous)['run_signature'] != signature:
        raise RuntimeError('This RESULTS_DIR belongs to different inputs/code/settings; use a new directory.')
    if args.mode == 'prepare':
        prepare(args, torch, np, spec, signature)
    else:
        state = load_state(args, signature)
        if args.mode == 'summarize':
            summarize(args, signature)
        else:
            run_stage(args, state, signature)


if __name__ == '__main__':
    main()
