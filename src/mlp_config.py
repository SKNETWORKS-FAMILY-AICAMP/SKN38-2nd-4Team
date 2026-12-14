"""MLP 기본 학습 설정을 정의했음. 학습 설정 중 lr을 탐색하고 나머지는 고정했음."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    seed: int = 42
    lr: float = 0.001
    weight_decay: float = 0.0001
    dropout: float = 0.1
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 20
    min_delta: float = 1e-5
    weighted_loss: bool = False
    timing_repeats: int = 100

CONFIG = Config()
