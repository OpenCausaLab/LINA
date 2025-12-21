from typing import Literal
from .config import LINAConfig
from .core.sd35 import LINAModelSD35
from .core.flux import LINAModelFlux


class LINAPipeline:
    """
    Unified entry point for LINA generation.
    """

    def __init__(self, model_instance):
        self.model = model_instance

    @classmethod
    def from_pretrained(
            cls,
            model_type: Literal["sd3.5", "flux"],
            model_path: str,
            config: LINAConfig = None
    ):
        if config is None:
            config = LINAConfig()

        if model_type == "sd3.5":
            model_core = LINAModelSD35(model_path, config.device, config.dtype)
        elif model_type == "flux":
            model_core = LINAModelFlux(model_path, config.device, config.dtype)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        return cls(model_core)

    def __call__(self, prompt: str, config: LINAConfig):
        """
        Executes the generation pipeline.
        """
        print(f"[LINA] Generating for prompt: '{prompt}'")
        print(f"[LINA] Params: γ1={config.gamma_1}, γ2_ratio={config.gamma_2_ratio}, Shift={config.shift}")

        return self.model.generate(prompt, config)