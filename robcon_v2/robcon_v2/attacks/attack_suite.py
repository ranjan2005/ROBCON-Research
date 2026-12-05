"""Unified adversarial attack suite (FGSM, PGD-K, CoA-K) with exact Linf & LPIPS auditing."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class AttackResult:
    adv_image: Image.Image
    attack_name: str
    eps_255: int
    eps_unit: float
    linf_unit: float
    linf_255: float
    l2_unit: float
    lpips_score: Optional[float]
    is_nonzero_perturbation: bool
    budget_respected: bool
    surrogate_cos_drop: float


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _normalize_clip(x: torch.Tensor, size: int = 224) -> torch.Tensor:
    x_res = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    mean = x.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(CLIP_STD).view(1, 3, 1, 1)
    return (x_res - mean) / std


class AttackSuite:
    """Generates bounded L_inf adversarial examples in pixel space [0, 1] and audits norms."""

    def __init__(self, clip_model=None, device: str = "cpu", use_lpips: bool = False):
        self.clip_model = clip_model
        self.device = device
        self.lpips_fn = None
        if use_lpips:
            try:
                import lpips
                self.lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
            except Exception:
                self.lpips_fn = None

    def _encode_image(self, x: torch.Tensor) -> torch.Tensor:
        if self.clip_model is not None:
            res = getattr(self.clip_model.visual, "input_resolution", 224)
            z = self.clip_model.encode_image(_normalize_clip(x, size=res))
            return F.normalize(z.float(), dim=-1)
        # Lightweight differentiable surrogate (spatial-frequency pooled patch features) when offline
        pooled = F.adaptive_avg_pool2d(x, (8, 8)).flatten(1)
        high_freq = F.adaptive_avg_pool2d(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]), (4, 4)).flatten(1)
        feat = torch.cat([pooled, high_freq], dim=-1)
        return F.normalize(feat, dim=-1)

    def _encode_text(self, text: str) -> Optional[torch.Tensor]:
        if self.clip_model is None or not text:
            return None
        import clip as clip_lib
        with torch.no_grad():
            toks = clip_lib.tokenize([text], truncate=True).to(self.device)
            z = self.clip_model.encode_text(toks)
            return F.normalize(z.float(), dim=-1)

    def generate(
        self,
        clean_image: Image.Image,
        attack_name: str = "PGD-20",
        eps_255: int = 8,
        clean_text: str = "",
        target_text: str = "",
        alpha_255: float = 1.0,
    ) -> AttackResult:
        """Run FGSM, PGD-K, or CoA-K under exact pixel L_inf <= eps_255/255."""
        name_low = attack_name.lower()
        if name_low == "clean" or eps_255 <= 0:
            return AttackResult(
                adv_image=clean_image.convert("RGB"),
                attack_name="clean",
                eps_255=0,
                eps_unit=0.0,
                linf_unit=0.0,
                linf_255=0.0,
                l2_unit=0.0,
                lpips_score=0.0 if self.lpips_fn else None,
                is_nonzero_perturbation=False,
                budget_respected=True,
                surrogate_cos_drop=0.0,
            )

        eps = float(eps_255) / 255.0
        if "fgsm" in name_low:
            steps = 1
            step_size = eps
        elif "-" in name_low:
            try:
                steps = int(name_low.split("-")[-1])
            except ValueError:
                steps = 20
            step_size = max(float(alpha_255) / 255.0, eps / max(steps / 2.0, 1.0))
        else:
            steps = 20
            step_size = float(alpha_255) / 255.0

        is_coa = "coa" in name_low
        x0 = pil_to_tensor(clean_image).to(self.device)
        with torch.no_grad():
            z_clean = self._encode_image(x0)
        z_cle_txt = self._encode_text(clean_text)
        z_tgt_txt = self._encode_text(target_text)

        # Random start within L_inf ball for iterative attacks (prevents zero-gradient flat spots)
        if steps > 1:
            delta = torch.empty_like(x0).uniform_(-0.25 * eps, 0.25 * eps)
            x_adv = torch.clamp(x0 + delta, 0.0, 1.0).detach()
        else:
            x_adv = x0.clone().detach()

        momentum = torch.zeros_like(x0)
        for s in range(steps):
            x_adv.requires_grad_(True)
            z_adv = self._encode_image(x_adv)
            # Untargeted image feature divergence + Chain-of-Attack semantic chain terms
            loss = -F.cosine_similarity(z_adv, z_clean).mean()
            if z_cle_txt is not None:
                loss = loss - 0.5 * F.cosine_similarity(z_adv, z_cle_txt).mean()
            if is_coa and z_tgt_txt is not None:
                # CoA semantic chain: progressively pull toward target semantics while pushing away from clean
                chain_w = 0.5 + 0.5 * ((s + 1) / float(steps))
                loss = loss + chain_w * F.cosine_similarity(z_adv, z_tgt_txt).mean()

            grad = torch.autograd.grad(loss, x_adv)[0]
            if is_coa:
                # Momentum-stabilized multimodal chain update
                grad_norm = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
                momentum = 0.9 * momentum + grad_norm
                step_dir = momentum.sign()
            else:
                step_dir = grad.sign()

            with torch.no_grad():
                x_adv = x_adv + step_size * step_dir
                eta = torch.clamp(x_adv - x0, min=-eps, max=eps)
                x_adv = torch.clamp(x0 + eta, min=0.0, max=1.0).detach()

        # Quantize to 8-bit PNG-equivalent tensor and measure true saved perturbation norm
        adv_pil = tensor_to_pil(x_adv)
        x_quant = pil_to_tensor(adv_pil).to(self.device)
        diff = (x_quant - x0).abs()
        linf_unit = float(diff.max().item())
        linf_255 = float(round(linf_unit * 255.0, 4))
        l2_unit = float(torch.norm(x_quant - x0).item())
        with torch.no_grad():
            z_final = self._encode_image(x_quant)
            cos_drop = float(1.0 - F.cosine_similarity(z_final, z_clean).item())

        lpips_val: Optional[float] = None
        if self.lpips_fn is not None:
            with torch.no_grad():
                lpips_val = float(self.lpips_fn(x_quant * 2.0 - 1.0, x0 * 2.0 - 1.0).item())

        return AttackResult(
            adv_image=adv_pil,
            attack_name=attack_name,
            eps_255=eps_255,
            eps_unit=eps,
            linf_unit=linf_unit,
            linf_255=linf_255,
            l2_unit=l2_unit,
            lpips_score=lpips_val,
            is_nonzero_perturbation=linf_unit > 0.0,
            budget_respected=linf_unit <= eps + (1.0 / 255.0) + 1e-6,
            surrogate_cos_drop=cos_drop,
        )
