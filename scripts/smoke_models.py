
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'baseline'))


def main():
    import torch
    from torch_geometric.data import Batch, Data
    from main import verify_sources
    from sequence.sequence_baseline.model import SequenceCNNLSTMPredictor, FocalLoss
    from structure.structure_only.model import StructureOnlyPredictor
    from multiview.model import SequenceStructureMultiViewPredictor, multiview_loss
    from multiview.main import load_pretrained_encoders

    verify_sources()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    feature_dim = 12  
    x = torch.randn(4, 31, feature_dim)
    labels = torch.tensor([0., 1., 0., 1.])
    graphs = Batch.from_data_list([
        Data(x=torch.randn(5, 74), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
             edge_attr=torch.rand(4, 3)) for _ in range(4)
    ])
    sequence = SequenceCNNLSTMPredictor(feature_dim)
    structure = StructureOnlyPredictor(74, 3)
    fusion = SequenceStructureMultiViewPredictor(feature_dim, 74, 3)
    criterion = FocalLoss(alpha=0.75, gamma=1.5)
    for model, inputs in ((sequence, (x,)), (structure, (graphs,)), (fusion, (x, graphs))):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        output = model(*inputs)
        loss = multiview_loss(output, labels, criterion) + model.fusion.adaptive_regularization() if isinstance(output, dict) else criterion(output, labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
    
    with tempfile.TemporaryDirectory(prefix='revised_smoke_') as folder:
        folder = Path(folder)
        torch.save(sequence.state_dict(), folder / 'sequence.pth')
        torch.save(structure.state_dict(), folder / 'structure.pth')
        load_pretrained_encoders(fusion, str(folder / 'sequence.pth'), str(folder / 'structure.pth'))
    sequence.eval()
    structure.eval()
    fusion.eval()
    with torch.no_grad():
        assert torch.allclose(sequence.encode(x), fusion.sequence_encoder(x), atol=1e-6)
        assert torch.allclose(structure.graph_encoder(graphs), fusion.structure_encoder(graphs), atol=1e-6)
    assert not hasattr(fusion.sequence_encoder, 'target_marker')
    assert not hasattr(fusion.sequence_encoder, 'target_query')
    print(f'[SMOKE PASS] Original models forward/backward and encoder transfer; torch={torch.__version__}; CUDA available={torch.cuda.is_available()}')


if __name__ == '__main__':
    main()
