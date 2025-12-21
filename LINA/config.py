from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class LINAConfig:
    """
    Configuration for LINA generation parameters.
    Values set to None will use model-specific defaults.
    """
    gamma_1: float = 3.5  # Token-Embedding-level calibration strength
    gamma_2_ratio: float = 0.5  # Visual-Latent-level contrastive guidance ratio
    gamma_0: Optional[float] = None  # Base CFG scale
    shift: Optional[float] = None  # Scheduler shift parameter

    num_inference_steps: Optional[int] = None
    seed: int = 42

    height: int = 1024
    width: int = 1024

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.bfloat16