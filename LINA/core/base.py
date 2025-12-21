from abc import ABC, abstractmethod
import torch

class LINAModelBase(ABC):
    """
    Abstract base class for LINA-compatible models.
    """
    def __init__(self, model_path, device, dtype):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.pipe = None

    @abstractmethod
    def process_intervention(self, prompt, gamma_1):
        """
        Phase 1: Calculate embeddings and apply token-level intervention.
        """
        pass

    @abstractmethod
    def generate(self, prompt, config):
        """
        Phase 2: Execute the sampling loop with structural guidance.
        """
        pass