"""One frozen backbone design for all weighting strategies."""
import torch
from torch import nn
from fdgnet.models.temporal_encoder import TemporalEncoder


class RAGNet(nn.Module):
    def __init__(self, num_variables, history_length, condition_dim,
                 embedding_dim, encoder, eps=1e-8):
        super().__init__()
        self.backbone = TemporalEncoder(num_variables, history_length, **encoder)
        self.head = nn.Linear(encoder["hidden_dim"] + condition_dim, embedding_dim)
        self.eps = eps

    def forward(self, histories, conditions):
        tokens = self.backbone(histories)
        raw = self.head(torch.cat((tokens.mean(dim=1), conditions), dim=-1))
        return raw / (torch.linalg.vector_norm(raw, dim=-1, keepdim=True) + self.eps)


def predicted_gaps(z, triples):
    """z: [panels, anchors, embedding_dim], triples: [3, comparisons]."""
    i, j, k = triples
    return (torch.linalg.vector_norm(z[:, i] - z[:, k], dim=-1)
            - torch.linalg.vector_norm(z[:, i] - z[:, j], dim=-1))
