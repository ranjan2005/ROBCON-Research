"""Hardware-aware configuration profiles for ROBCON v2 (8GB remote & 6GB local)."""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class HardwareProfile:
    name: str
    max_vram_gb: float
    load_in_4bit: bool
    bnb_4bit_quant_type: str = "nf4"
    compute_dtype: str = "float16"
    gradient_checkpointing: bool = True
    max_new_tokens: int = 768
    max_seq_len: int = 1152
    batch_size: int = 1
    grad_accum_steps: int = 8


PROFILES = {
    "gpu_8gb": HardwareProfile(
        name="gpu_8gb",
        max_vram_gb=8.0,
        load_in_4bit=True,
        max_new_tokens=768,
        max_seq_len=1152,
        batch_size=1,
        grad_accum_steps=8,
    ),
    "gpu_6gb_local": HardwareProfile(
        name="gpu_6gb_local",
        max_vram_gb=6.0,
        load_in_4bit=True,
        max_new_tokens=512,
        max_seq_len=896,
        batch_size=1,
        grad_accum_steps=8,
    ),
    "cpu_smoke": HardwareProfile(
        name="cpu_smoke",
        max_vram_gb=0.0,
        load_in_4bit=False,
        compute_dtype="float32",
        gradient_checkpointing=False,
        max_new_tokens=256,
        max_seq_len=512,
        batch_size=1,
        grad_accum_steps=1,
    ),
}


@dataclass
class RobconConfig:
    hardware: str = "gpu_8gb"
    seed: int = 42
    # LoRA parameters
    lora_r: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    # Coupled AB equilibrium hyperparameters
    solver_mode: str = "joint_robcon"  # independent | sequential | reverse_sequential | iterative | joint_robcon
    bp_iterations: int = 6
    bp_damping: float = 0.5
    coupling_lambda: float = 1.5
    feedback_gamma: float = 1.1
    contradiction_penalty: float = 6.0
    generalize_prior: float = 0.15
    reject_prior: float = -0.10
    open_set_tau: float = 0.55
    # Attack defaults (0-255 pixel scale converted consistently to [0, 1])
    eps_list: Tuple[int, ...] = (1, 2, 4, 8, 16)
    default_eps: int = 8
    pgd_steps: int = 20
    coa_steps: int = 100
    # Datasets
    datasets: List[str] = field(
        default_factory=lambda: ["COCO", "NoCaps", "Flickr30k", "Winoground", "Flickr8k", "CC3M"]
    )
    output_dir: str = "robcon_v2_outputs"

    @property
    def profile(self) -> HardwareProfile:
        return PROFILES.get(self.hardware, PROFILES["gpu_8gb"])
