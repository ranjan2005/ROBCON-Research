"""8GB-VRAM-safe LoRA + Coupled Equilibrium Trainer for BACON / LLaVA backbones."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional
import torch

from ..configs.default_config import RobconConfig
from ..graph.parser import parse_caption
from ..graph.taxonomy import is_seen_category
from .robcon_system import CoupledROBCONLoss


@dataclass
class TrainSample:
    sample_id: str
    clean_image_path: str
    adv_image_path: str
    clean_caption: str
    attack_name: str = "CoA-100"


def build_pgr_targets_from_graphs(clean_caption: str, adv_pred_caption: str) -> Dict[str, List[int]]:
    """Derive ground-truth Preserve/Generalize/Reject targets for coupled head supervision."""
    g_cln = parse_caption(clean_caption)
    g_adv = parse_caption(adv_pred_caption)
    cln_concepts = g_cln.concept_set()
    cln_rels = g_cln.relation_set()

    z_targets = []
    for n in g_adv.nodes:
        if n.concept in cln_concepts:
            z_targets.append(0)  # Preserve
        elif not is_seen_category(n.concept):
            z_targets.append(1)  # Generalize
        else:
            z_targets.append(2)  # Reject hallucinated/substituted known class

    r_targets = []
    for e in g_adv.edges:
        tup = e.canonical_tuple()
        if tup in cln_rels:
            r_targets.append(0)  # Preserve
        elif e.subject_concept in cln_concepts and e.object_concept in cln_concepts:
            r_targets.append(2)  # Generalize predicate rather than force wrong relation
        else:
            r_targets.append(3)  # Reject unsupported relation

    return {"z_targets": z_targets, "r_targets": r_targets}


class CoupledLoRATrainer:
    """Trains rank-4 LoRA + CoupledROBCONLoss within <=8GB VRAM (4-bit NF4 + grad checkpointing)."""

    def __init__(self, config: RobconConfig):
        self.config = config
        self.prof = config.profile

    def load_bacon_with_lora(
        self,
        bacon_captioner_dir: str,
        llava_base_dir: str,
        bacon_repo_dir: str,
    ):
        """Load BACON in 4-bit NF4, freeze vision/projector/bacon, attach trainable rank-4 ROBCON LoRA."""
        from peft import LoraConfig, get_peft_model
        from ..backbones.adapters import load_bacon_4bit_safe

        tokenizer, model, image_processor, context_len = load_bacon_4bit_safe(
            captioner_dir=bacon_captioner_dir,
            llava_base_dir=llava_base_dir,
            bacon_repo_dir=bacon_repo_dir,
            robcon_adapter_dir=None,
            load_4bit=self.prof.load_in_4bit,
            max_gpu_mib=3800,
        )

        # Enable gradient checkpointing without casting CPU-offloaded 4-bit weights/hooks
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if self.prof.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        lora_cfg = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=list(self.config.target_modules),
            exclude_modules=".*vision_tower.*",
            bias="none",
            task_type="CAUSAL_LM",
        )
        has_bacon_adapter = hasattr(model, "peft_config")
        if has_bacon_adapter:
            model.add_adapter("robcon", lora_cfg)
        else:
            model = get_peft_model(model, lora_cfg, adapter_name="robcon", autocast_adapter_dtype=False)
        # Ensure LoRA A/B are materialized on execution device in float32 (prevents AdamW fp16 eps/grad NaN)
        import math
        import torch.nn as nn
        exec_dev = model.get_input_embeddings().weight.device
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and "robcon" in getattr(mod, "lora_A", {}):
                la = mod.lora_A["robcon"]
                lb = mod.lora_B["robcon"]
                if la.weight.is_meta or la.weight.device != exec_dev or la.weight.dtype != torch.float32:
                    w_a = torch.empty(la.weight.shape, device=exec_dev, dtype=torch.float32)
                    nn.init.kaiming_uniform_(w_a, a=math.sqrt(5))
                    la.weight = nn.Parameter(w_a, requires_grad=True)
                if lb.weight.is_meta or lb.weight.device != exec_dev or lb.weight.dtype != torch.float32:
                    w_b = torch.zeros(lb.weight.shape, device=exec_dev, dtype=torch.float32)
                    lb.weight = nn.Parameter(w_b, requires_grad=True)
        if has_bacon_adapter:
            model.base_model.set_adapter(["bacon", "robcon"])

        # Only train the rank-4 ROBCON adapter weights; freeze BACON, vision tower, and projector
        for name, param in model.named_parameters():
            param.requires_grad = ("robcon" in name and "lora_" in name)

        return tokenizer, model, image_processor, context_len

    def train_coupled_head_step(
        self,
        coupled_loss_mod: CoupledROBCONLoss,
        optimizer: torch.optim.Optimizer,
        node_feats: torch.Tensor,
        node_unc_feats: torch.Tensor,
        edge_index: torch.Tensor,
        edge_unc_feats: torch.Tensor,
        target_z: torch.Tensor,
        target_r: torch.Tensor,
        seq_ce_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Single coupled equilibrium optimization step (callable standalone or inside VLM loop)."""
        coupled_loss_mod.train()
        out = coupled_loss_mod(
            node_feats=node_feats,
            node_unc_feats=node_unc_feats,
            edge_index=edge_index,
            edge_unc_feats=edge_unc_feats,
            target_z=target_z,
            target_r=target_r,
            seq_ce_loss=seq_ce_loss,
        )
        loss = out["total_loss"]
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        return {
            "total_loss": float(loss.item()),
            "node_eq_loss": float(out["node_eq_loss"].item()),
            "edge_eq_loss": float(out["edge_eq_loss"].item()),
            "dep_violation_loss": float(out["dep_violation_loss"].item()),
        }

    def train_backbone_and_equilibrium(
        self,
        samples: List[TrainSample],
        output_dir: str,
        bacon_captioner_dir: str,
        llava_base_dir: str,
        bacon_repo_dir: str,
        epochs: int = 3,
        lr: float = 5e-5,
    ) -> Dict[str, object]:
        """Full 8GB-safe LoRA + Coupled Equilibrium fine-tuning loop."""
        import sys
        from PIL import Image
        if str(bacon_repo_dir) not in sys.path:
            sys.path.insert(0, str(bacon_repo_dir))

        from bacon_modules.llava_module.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from bacon_modules.llava_module.conversation import conv_templates
        from bacon_modules.llava_module.mm_utils import process_images, tokenizer_image_token

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        tokenizer, model, image_processor, _ = self.load_bacon_with_lora(
            bacon_captioner_dir, llava_base_dir, bacon_repo_dir
        )
        emb_dev = model.get_input_embeddings().weight.device
        vt = model.get_vision_tower()
        vt_dev = vt.device if hasattr(vt, "device") else emb_dev
        head_dev = torch.device("cuda:0") if torch.cuda.is_available() else emb_dev
        hidden_dim = int(getattr(model.config, "hidden_size", 5120))
        coupled_head = CoupledROBCONLoss(hidden_dim=hidden_dim).to(head_dev)

        trainable_params = [p for p in model.parameters() if p.requires_grad] + list(coupled_head.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        prompt_q = (
            "Please describe this image in detail. Specifically, please list all "
            "important items and relationships in this image."
        )
        history: List[Dict[str, float]] = []
        model.train()
        coupled_head.train()

        for epoch in range(epochs):
            epoch_losses = []
            for step_idx, sample in enumerate(samples):
                for view_path, is_adv in ((sample.clean_image_path, False), (sample.adv_image_path, True)):
                    img = Image.open(view_path).convert("RGB")
                    img_tensor = process_images([img], image_processor, model.config)
                    if isinstance(img_tensor, list):
                        img_tensor = [x.to(device=vt_dev, dtype=torch.float16) for x in img_tensor]
                    else:
                        img_tensor = img_tensor.to(device=vt_dev, dtype=torch.float16)

                    conv = conv_templates["v1"].copy()
                    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt_q)
                    conv.append_message(conv.roles[1], sample.clean_caption)
                    full_prompt = conv.get_prompt()

                    input_ids = tokenizer_image_token(
                        full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                    ).unsqueeze(0).to(emb_dev)
                    input_ids = input_ids[:, : self.prof.max_seq_len]
                    labels = input_ids.clone()

                    outputs = model(
                        input_ids=input_ids,
                        images=img_tensor,
                        labels=labels,
                        output_hidden_states=True,
                    )
                    last_h = outputs.hidden_states[-1][0].to(device=head_dev, dtype=torch.float32)  # (T, H)
                    seq_loss = outputs.loss.to(device=head_dev, dtype=torch.float32) if outputs.loss is not None else None
                    if seq_loss is not None and not torch.isfinite(seq_loss):
                        seq_loss = None
                    g_ref = parse_caption(sample.clean_caption)
                    n_nodes = max(1, len(g_ref.nodes))
                    # Pool hidden slices as proxy node representations for equilibrium coupling
                    chunks = torch.chunk(last_h, n_nodes, dim=0)
                    node_feats = torch.stack([c.mean(dim=0) for c in chunks], dim=0)
                    shift_val = 0.35 if is_adv else 0.02
                    node_unc_feats = torch.tensor(
                        [[shift_val, 0.15 if is_seen_category(n.concept) else 0.65, 0.75, 0.85, 0.75]
                         for n in (g_ref.nodes or [type("Dummy", (), {"concept": "object"})()])],
                        device=head_dev, dtype=torch.float32,
                    )
                    if g_ref.edges:
                        id_to_idx = {n.node_id: i for i, n in enumerate(g_ref.nodes)}
                        pairs = [
                            [id_to_idx.get(e.subject_id, 0), id_to_idx.get(e.object_id, 0)]
                            for e in g_ref.edges
                        ]
                        edge_index = torch.tensor(pairs, device=head_dev, dtype=torch.long).t()
                        edge_unc_feats = torch.tensor(
                            [[shift_val * 1.1, 0.25, 0.70, 0.85, 0.70] for _ in g_ref.edges],
                            device=head_dev, dtype=torch.float32,
                        )
                        target_r = torch.zeros(len(g_ref.edges), device=head_dev, dtype=torch.long)
                    else:
                        edge_index = torch.zeros((2, 0), device=head_dev, dtype=torch.long)
                        edge_unc_feats = torch.zeros((0, 5), device=head_dev, dtype=torch.float32)
                        target_r = torch.zeros((0,), device=head_dev, dtype=torch.long)

                    target_z = torch.zeros(node_feats.shape[0], device=head_dev, dtype=torch.long)
                    eq_out = coupled_head(
                        node_feats=node_feats,
                        node_unc_feats=node_unc_feats,
                        edge_index=edge_index,
                        edge_unc_feats=edge_unc_feats,
                        target_z=target_z,
                        target_r=target_r,
                        seq_ce_loss=seq_loss,
                    )
                    step_loss = eq_out["total_loss"]
                    if torch.isfinite(step_loss):
                        (step_loss / self.prof.grad_accum_steps).backward()
                        epoch_losses.append(float(step_loss.item()))

                if (step_idx + 1) % self.prof.grad_accum_steps == 0 or (step_idx + 1) == len(samples):
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            mean_l = sum(epoch_losses) / max(1, len(epoch_losses))
            print(f"[Stage2] Epoch {epoch + 1}/{epochs} mean_loss={mean_l:.4f} (valid_steps={len(epoch_losses)})", flush=True)
            history.append({"epoch": epoch + 1, "mean_loss": mean_l})

        model.save_pretrained(str(out_path), selected_adapters=["robcon"])
        torch.save(coupled_head.state_dict(), out_path / "coupled_head.pt")
        (out_path / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        return {"output_dir": str(out_path), "history": history}
