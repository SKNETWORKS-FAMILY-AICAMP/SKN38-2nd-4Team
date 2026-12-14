"""MLP의 은닉층 깊이와 너비를 자유롭게 지정하도록 했음."""
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(64,32), dropout=0.1):
        super().__init__()
        self.input_dim, self.hidden_dims, self.dropout = input_dim, tuple(hidden_dims), dropout
        # 지정된 은닉층 수만큼 Linear, ReLU, Dropout을 반복하도록 했음.
        layers = []
        prev = input_dim
        for width in hidden_dims:
            layers += [nn.Linear(prev,width), nn.ReLU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev,1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)  # (batch,) 형태의 logit을 반환하도록 했음.
