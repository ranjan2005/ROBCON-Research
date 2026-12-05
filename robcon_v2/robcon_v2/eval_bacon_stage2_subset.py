"""Compare Base BACON 13B vs. Stage-2 Trained ROBCON-BACON (+ Coupled AB Equilibrium) on a stratified subset."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List
from PIL import Image
import torch

from .backbones.adapters import BaconBackbone
from .configs.default_config import RobconConfig
from .data.manifest import load_manifest
from .experiments.common import evaluate_predictions, write_csv
from .models.robcon_system import ROBCONv2System
from .run_pipeline import _compute_clip_evidence_maps, _load_clip_if_available, _stratified_eval_subset


def _check_checkpoint_finiteness(ckpt_dir: Path) -> Dict[str, Any]:
    """Verify trained Stage 2 LoRA adapter and coupled equilibrium head weights are finite."""
    info: Dict[str, Any] = {"checkpoint_dir": str(ckpt_dir), "all_finite": True}
    head_path = ckpt_dir / "coupled_head.pt"
    if head_path.exists():
        sd = torch.load(str(head_path), map_location="cpu", weights_only=False)
        n_params = sum(int(v.numel()) for v in sd.values() if torch.is_tensor(v))
        non_finite = [k for k, v in sd.items() if torch.is_tensor(v) and not bool(torch.isfinite(v).all())]
        info["coupled_head_tensors"] = len(sd)
        info["coupled_head_params"] = n_params
        info["coupled_head_non_finite"] = non_finite
        if non_finite:
            info["all_finite"] = False

    sfile = ckpt_dir / "robcon" / "adapter_model.safetensors"
    if sfile.exists():
        from safetensors.torch import load_file
        asd = load_file(str(sfile), device="cpu")
        n_params = sum(int(v.numel()) for v in asd.values())
        non_finite = [k for k, v in asd.items() if not bool(torch.isfinite(v).all())]
        nonzero_b = sum(1 for k, v in asd.items() if "lora_B" in k and float(v.abs().max().item()) > 0.0)
        info["lora_tensors"] = len(asd)
        info["lora_params"] = n_params
        info["lora_nonzero_B"] = nonzero_b
        info["lora_non_finite"] = non_finite
        if non_finite:
            info["all_finite"] = False
    return info


def _summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def mean_of(key: str) -> float:
        vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
        return round(sum(vals) / max(1, len(vals)), 4)

    return {
        "n_samples": len(rows),
        "ACC_mean": mean_of("ACC"),
        "OC_mean": mean_of("OC"),
        "AC_mean": mean_of("AC"),
        "RC_mean": mean_of("RC"),
        "graph_F1_mean": mean_of("graph_F1"),
        "CHAIR_mean": mean_of("CHAIR"),
        "os_CHAIR_mean": mean_of("os_CHAIR"),
        "dep_violation_rate": mean_of("dep_violation_rate"),
        "open_set_grounded_recall": mean_of("open_set_grounded_recall"),
        "familiar_sub_rate": mean_of("familiar_sub_rate"),
        "adv_CIDEr_mean": mean_of("adv_CIDEr"),
        "J_tradeoff": mean_of("J"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Subset comparison: Base BACON vs Stage 2 ROBCON-BACON")
    ap.add_argument("--manifest", default="robcon_v2_outputs/unique_run/manifest.json")
    ap.add_argument("--out_dir", default="robcon_v2_outputs/unique_run")
    ap.add_argument("--adapter_dir", default="robcon_v2_outputs/unique_run/robcon_ab_checkpoint")
    ap.add_argument("--bacon_repo", default="BACON")
    ap.add_argument("--bacon_ckpt", default="BACON/ckpt/captioner")
    ap.add_argument("--llava_base", default="BACON/ckpt/llava-v1.5-13b")
    ap.add_argument("--clip_ckpt", default="BACON/ckpt/ViT-B-32.pt")
    ap.add_argument("--per_dataset", type=int, default=1)
    ap.add_argument("--attack", default="CoA-100")
    ap.add_argument("--eps_255", type=int, default=8)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    sub_dir = out_root / "bacon_stage2_subset"
    sub_dir.mkdir(parents=True, exist_ok=True)
    adv_img_dir = out_root / "adv_images"

    entries = load_manifest(Path(args.manifest))
    eval_entries = [e for e in entries if e.split != "train"]
    subset = _stratified_eval_subset(eval_entries, per_dataset=args.per_dataset)
    print(f"[Subset] Selected {len(subset)} stratified eval samples: {[e.sample_id for e in subset]}", flush=True)

    ckpt_info = _check_checkpoint_finiteness(Path(args.adapter_dir))
    print(f"[Checkpoint Check] {ckpt_info}", flush=True)
    if not ckpt_info.get("all_finite", False):
        raise RuntimeError(f"Non-finite weights detected in Stage 2 checkpoint: {ckpt_info}")

    cache_path = sub_dir / "captions.json"
    if cache_path.exists():
        caps = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        caps = {"BACON_clean": {}, "BACON_adv": {}, "ROBCON_BACON_clean": {}, "ROBCON_BACON_adv": {}, "timings_sec": {}}

    need_gen = any(
        e.sample_id not in caps[k]
        for e in subset
        for k in ("BACON_clean", "BACON_adv", "ROBCON_BACON_clean", "ROBCON_BACON_adv")
    )

    if need_gen:
        print("[Load] Loading BACON 13B + Stage-2 ROBCON LoRA adapter once...", flush=True)
        bb = BaconBackbone(
            captioner_dir=args.bacon_ckpt,
            llava_base_dir=args.llava_base,
            bacon_repo_dir=args.bacon_repo,
            robcon_adapter_dir=args.adapter_dir,
            load_4bit=True,
        )
        for idx, e in enumerate(subset, 1):
            sid = e.sample_id
            cln_img = Image.open(e.image_path).convert("RGB")
            adv_path = adv_img_dir / f"{sid}_{args.attack}_eps{args.eps_255}.png"
            if not adv_path.exists():
                raise FileNotFoundError(f"Missing cached adversarial image: {adv_path}")
            adv_img = Image.open(adv_path).convert("RGB")

            if sid not in caps["BACON_clean"]:
                t0 = time.time()
                with bb.model.disable_adapter():
                    caps["BACON_clean"][sid] = bb.generate_caption(cln_img)
                caps["timings_sec"][f"BACON_clean_{sid}"] = round(time.time() - t0, 2)
                cache_path.write_text(json.dumps(caps, indent=2), encoding="utf-8")
                print(f"[{idx}/{len(subset)}] BACON_clean {sid} done in {caps['timings_sec'][f'BACON_clean_{sid}']}s", flush=True)

            if sid not in caps["BACON_adv"]:
                t0 = time.time()
                with bb.model.disable_adapter():
                    caps["BACON_adv"][sid] = bb.generate_caption(adv_img)
                caps["timings_sec"][f"BACON_adv_{sid}"] = round(time.time() - t0, 2)
                cache_path.write_text(json.dumps(caps, indent=2), encoding="utf-8")
                print(f"[{idx}/{len(subset)}] BACON_adv {sid} done in {caps['timings_sec'][f'BACON_adv_{sid}']}s", flush=True)

            if sid not in caps["ROBCON_BACON_clean"]:
                t0 = time.time()
                caps["ROBCON_BACON_clean"][sid] = bb.generate_caption(cln_img)
                caps["timings_sec"][f"ROBCON_BACON_clean_{sid}"] = round(time.time() - t0, 2)
                cache_path.write_text(json.dumps(caps, indent=2), encoding="utf-8")
                print(f"[{idx}/{len(subset)}] ROBCON_BACON_clean {sid} done in {caps['timings_sec'][f'ROBCON_BACON_clean_{sid}']}s", flush=True)

            if sid not in caps["ROBCON_BACON_adv"]:
                t0 = time.time()
                caps["ROBCON_BACON_adv"][sid] = bb.generate_caption(adv_img)
                caps["timings_sec"][f"ROBCON_BACON_adv_{sid}"] = round(time.time() - t0, 2)
                cache_path.write_text(json.dumps(caps, indent=2), encoding="utf-8")
                print(f"[{idx}/{len(subset)}] ROBCON_BACON_adv {sid} done in {caps['timings_sec'][f'ROBCON_BACON_adv_{sid}']}s", flush=True)

        del bb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_m, clip_pre = _load_clip_if_available(args.clip_ckpt, device=device)
    cfg = RobconConfig()
    robcon_sys = ROBCONv2System(cfg, clip_model=clip_m, clip_preprocess=clip_pre)
    robcon_sys.visual_scorer.device = device

    n_b, e_b, s_b, cln_b = _compute_clip_evidence_maps(
        subset, caps["BACON_adv"], adv_img_dir, args.attack, args.eps_255, clip_m, clip_pre, device
    )
    n_r, e_r, s_r, cln_r = _compute_clip_evidence_maps(
        subset, caps["ROBCON_BACON_adv"], adv_img_dir, args.attack, args.eps_255, clip_m, clip_pre, device
    )

    all_rows: List[Dict[str, Any]] = []
    variant_summaries: Dict[str, Any] = {}

    specs = [
        ("BACON_raw", "BACON", None, None, caps["BACON_clean"], caps["BACON_adv"], None, None, None, None),
        ("BACON_plus_ROBCON_AB", "BACON+ROBCON-AB", robcon_sys, "joint_robcon", caps["BACON_clean"], caps["BACON_adv"], n_b, e_b, s_b, cln_b),
        ("ROBCON_BACON_Stage2_raw", "ROBCON-BACON (Stage2 LoRA)", None, None, caps["ROBCON_BACON_clean"], caps["ROBCON_BACON_adv"], None, None, None, None),
        ("ROBCON_BACON_Stage2_plus_AB", "ROBCON-BACON (Stage2) + ROBCON-AB", robcon_sys, "joint_robcon", caps["ROBCON_BACON_clean"], caps["ROBCON_BACON_adv"], n_r, e_r, s_r, cln_r),
    ]

    for key, label, rsys, smode, cln_map, adv_map, nsc, esc, ssc, cnsc in specs:
        rows = evaluate_predictions(
            subset, cln_map, adv_map, label, args.attack, args.eps_255,
            robcon_system=rsys, solver_mode=smode,
            node_visual_scores_map=nsc, edge_visual_scores_map=esc,
            superclass_scores_map=ssc, clean_node_visual_scores_map=cnsc,
        )
        all_rows.extend(rows)
        variant_summaries[key] = {"label": label, **_summarize_rows(rows)}

    write_csv(all_rows, sub_dir / "comparison_rows.csv")
    summary_payload = {
        "samples": [e.sample_id for e in subset],
        "attack": args.attack,
        "eps_255": args.eps_255,
        "checkpoint_verification": ckpt_info,
        "timings_sec": caps.get("timings_sec", {}),
        "variants": variant_summaries,
    }
    (sub_dir / "comparison_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print("[Done] Saved BACON vs Stage 2 ROBCON-BACON subset comparison:", json.dumps(variant_summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
