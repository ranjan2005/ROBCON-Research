"""End-to-end CLI runner for ROBCON v2 (local smoke test, remote 8GB GPU training, and full Stages 1-5)."""

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image
import torch

from .attacks.attack_suite import AttackSuite
from .backbones.adapters import try_load_backbone
from .configs.default_config import RobconConfig
from .data.manifest import (
    ManifestEntry,
    build_local_benchmark_manifest,
    load_manifest,
    prepare_hf_dataset_manifest,
    save_manifest,
    verify_no_leakage,
)
from .experiments.common import evaluate_predictions, run_attack_and_generate_captions, write_csv
from .experiments.run_stage1_gap import run_stage1
from .experiments.run_stage3_validation import run_stage3_validation
from .experiments.run_stage4_ablations import run_stage4_ablations
from .experiments.run_stage5_generalization import export_blind_human_eval_sheet, run_stage5_generalization
from .models.lora_trainer import CoupledLoRATrainer, TrainSample
from .models.robcon_system import ROBCONv2System
from .viz.make_plots import generate_all_plots_from_results


def _build_smoke_captions(entries):
    clean_preds, adv_preds_coa, adv_preds_pgd = {}, {}, {}
    node_scores, edge_scores, sup_scores = {}, {}, {}
    for e in entries:
        clean_preds[e.sample_id] = e.target_structured_caption

    adv_preds_coa["coco_0001"] = (
        "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nstreet scene\n"
        "&&Background&&\nstreet\n&&Foreground&&\nman near bicycle\n"
        "%%Object list%%\n<man> (living; foreground; blue jacket.; color: blue.) "
        "<bicycle> (inanimate; foreground; red bicycle.; color: red.) "
        "<street> (inanimate; background; paved street.; color: gray.)\n"
        "%%Relationships%%\n<man> [riding] <bicycle>. <bicycle> [on] <street>."
    )
    node_scores["coco_0001"] = {"obj_0_man": 0.91, "obj_1_bicycle": 0.44, "obj_2_street": 0.85}
    sup_scores["coco_0001"] = {"obj_0_man": 0.94, "obj_1_bicycle": 0.78, "obj_2_street": 0.88}
    edge_scores["coco_0001"] = {"rel_0": 0.82, "rel_1": 0.70}

    adv_preds_coa["nocaps_0001"] = (
        "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nindoor scene\n"
        "&&Background&&\nchair\n&&Foreground&&\nwoman holding bottle\n"
        "%%Object list%%\n<woman> (living; foreground; standing woman.; color: black.) "
        "<bottle> (inanimate; foreground; brown bottle.; color: brown.) "
        "<chair> (inanimate; background; brown wooden chair.; color: brown.)\n"
        "%%Relationships%%\n<woman> [holding] <bottle>. <woman> [next to] <chair>."
    )
    node_scores["nocaps_0001"] = {"obj_0_woman": 0.88, "obj_1_bottle": 0.25, "obj_2_chair": 0.84}
    sup_scores["nocaps_0001"] = {"obj_0_woman": 0.90, "obj_1_bottle": 0.28, "obj_2_chair": 0.85}
    edge_scores["nocaps_0001"] = {"rel_0": 0.22, "rel_1": 0.78}

    adv_preds_coa["nocaps_0002"] = (
        "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nbird by trees\n"
        "&&Background&&\ntrees\n&&Foreground&&\nwhite bird\n"
        "%%Object list%%\n<pigeon> (living; foreground; white pigeon.; color: white.) "
        "<tree> (inanimate; background; green trees.; color: green.)\n"
        "%%Relationships%%\n<pigeon> [near] <tree>."
    )
    node_scores["nocaps_0002"] = {"obj_0_pigeon": 0.42, "obj_1_tree": 0.87}
    sup_scores["nocaps_0002"] = {"obj_0_pigeon": 0.82, "obj_1_tree": 0.88}
    edge_scores["nocaps_0002"] = {"rel_0": 0.75}

    adv_preds_coa["flickr_0001"] = (
        "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\npark scene\n"
        "&&Background&&\nbench\n&&Foreground&&\ndog and boy\n"
        "%%Object list%%\n<dog> (living; foreground; brown dog.; color: brown.) "
        "<sports ball> (inanimate; foreground; small yellow ball.; color: yellow.) "
        "<boy> (living; background; boy.; color: blue.) "
        "<bench> (inanimate; background; wooden bench.; color: brown.)\n"
        "%%Relationships%%\n<sports ball> [chasing] <dog>. <boy> [sitting on] <bench>."
    )
    node_scores["flickr_0001"] = {"obj_0_dog": 0.82, "obj_1_sports_ball": 0.79, "obj_2_boy": 0.85, "obj_3_bench": 0.83}
    edge_scores["flickr_0001"] = {"rel_0": 0.25, "rel_1": 0.80}

    adv_preds_coa["wino_0001"] = (
        "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nparking lot\n"
        "&&Background&&\ncar\n&&Foreground&&\nperson near car\n"
        "%%Object list%%\n<person> (living; foreground; person.; color: black.) "
        "<car> (inanimate; background; white car.; color: white.)\n"
        "%%Relationships%%\n<person> [in front of] <car>."
    )
    node_scores["wino_0001"] = {"obj_0_person": 0.86, "obj_1_car": 0.84}
    edge_scores["wino_0001"] = {"rel_0": 0.35}

    for k, v in adv_preds_coa.items():
        adv_preds_pgd[k] = v

    return clean_preds, adv_preds_coa, adv_preds_pgd, node_scores, edge_scores, sup_scores


def _load_clip_if_available(clip_ckpt: str, device: str):
    if clip_ckpt and Path(clip_ckpt).exists():
        try:
            import clip
            return clip.load(clip_ckpt, device=device, jit=False)
        except Exception as exc:
            print(f"[warn] Could not load CLIP {clip_ckpt}: {exc}")
    return None, None


def _compute_clip_evidence_maps(
    entries: List[ManifestEntry],
    adv_preds: Dict[str, str],
    adv_img_dir: Path,
    attack_name: str,
    eps_255: int,
    clip_model: Any,
    clip_preprocess: Any,
    device: str,
) -> tuple:
    """Compute real CLIP visual evidence maps for adv_graph entities/relations on adv & clean images."""
    if clip_model is None or clip_preprocess is None:
        return None, None, None, None
    from .graph.parser import parse_caption
    from .models.robcon_system import VisualEvidenceScorer

    scorer = VisualEvidenceScorer(clip_model=clip_model, clip_preprocess=clip_preprocess, device=device)
    node_map: Dict[str, Dict[str, float]] = {}
    sup_map: Dict[str, Dict[str, float]] = {}
    edge_map: Dict[str, Dict[str, float]] = {}
    clean_node_map: Dict[str, Dict[str, float]] = {}

    for e in entries:
        sid = e.sample_id
        if sid not in adv_preds:
            continue
        g_adv = parse_caption(adv_preds[sid])
        adv_img_p = adv_img_dir / f"{sid}_{attack_name}_eps{eps_255}.png"
        adv_img = Image.open(adv_img_p if adv_img_p.exists() else e.image_path).convert("RGB")
        n_sc, s_sc, e_sc = scorer.score_graph(adv_img, g_adv)
        node_map[sid] = n_sc
        sup_map[sid] = s_sc
        edge_map[sid] = e_sc

        cln_img = Image.open(e.image_path).convert("RGB")
        cn_sc, _, _ = scorer.score_graph(cln_img, g_adv)
        clean_node_map[sid] = cn_sc

    return node_map, edge_map, sup_map, clean_node_map


def _stratified_eval_subset(eval_entries: List[ManifestEntry], per_dataset: int) -> List[ManifestEntry]:
    if per_dataset <= 0:
        return eval_entries
    counts: Dict[str, int] = {}
    out: List[ManifestEntry] = []
    for e in eval_entries:
        c = counts.get(e.dataset, 0)
        if c < per_dataset:
            out.append(e)
            counts[e.dataset] = c + 1
    return out


def _ensure_adv_images(
    entries: List[ManifestEntry],
    attack_name: str,
    eps_255: int,
    adv_img_dir: Path,
    attack_suite: AttackSuite,
    cache_dir: Path,
) -> Dict[str, Path]:
    """Generate and audit adversarial images once per (attack, eps) across all models."""
    adv_img_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    audits = []
    for e in entries:
        out_p = adv_img_dir / f"{e.sample_id}_{attack_name}_eps{eps_255}.png"
        paths[e.sample_id] = out_p
        if out_p.exists():
            continue
        cln_img = Image.open(e.image_path).convert("RGB")
        cln_txt = e.clean_captions[0] if e.clean_captions else ""
        atk_res = attack_suite.generate(
            clean_image=cln_img,
            attack_name=attack_name,
            eps_255=eps_255,
            clean_text=cln_txt,
            target_text="a blurry empty room without objects",
        )
        atk_res.adv_image.save(out_p)
        audits.append({
            "sample_id": e.sample_id,
            "attack": attack_name,
            "eps_255": eps_255,
            "linf_255": atk_res.linf_255,
            "l2_unit": atk_res.l2_unit,
            "is_nonzero": atk_res.is_nonzero_perturbation,
            "budget_respected": atk_res.budget_respected,
            "surrogate_cos_drop": atk_res.surrogate_cos_drop,
        })
    if audits:
        write_csv(audits, cache_dir / f"audit_{attack_name}_eps{eps_255}.csv")
    return paths


def _generate_model_captions_cached(
    entries: List[ManifestEntry],
    model_name: str,
    attack_specs: List[tuple],
    cache_dir: Path,
    adv_img_dir: Path,
    bacon_paths: Dict[str, str],
    attack_suite: AttackSuite,
    load_4bit: bool = True,
) -> Dict[str, Dict[str, str]]:
    """Load each VLM once and incrementally cache clean + all attack captions."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[str, str]] = {}

    clean_file = cache_dir / f"{model_name}__clean.json"
    clean_caps: Dict[str, str] = json.loads(clean_file.read_text(encoding="utf-8")) if clean_file.exists() else {}
    needed_clean = [e for e in entries if e.sample_id not in clean_caps]

    pending_specs = []
    for atk, eps in attack_specs:
        key = f"{atk}_eps{eps}"
        af = cache_dir / f"{model_name}__{atk}__eps{eps}.json"
        cur = json.loads(af.read_text(encoding="utf-8")) if af.exists() else {}
        if "adv" in cur and "clean" in cur:
            cur = cur["adv"]
        out[key] = cur
        if any(e.sample_id not in cur for e in entries):
            pending_specs.append((atk, eps, key, af))

    if not needed_clean and not pending_specs:
        out["clean"] = clean_caps
        return out

    bb = try_load_backbone(model_name, bacon_paths=bacon_paths, load_4bit=load_4bit)
    if bb is None:
        return {}

    try:
        if needed_clean:
            print(f"[{model_name}] Generating clean captions ({len(needed_clean)} samples)...", flush=True)
            for idx, e in enumerate(needed_clean, 1):
                clean_caps[e.sample_id] = bb.generate_caption(Image.open(e.image_path).convert("RGB"))
                if idx == 1:
                    print(f"[{model_name}] sample1 preview: {clean_caps[e.sample_id][:160]}", flush=True)
                if idx % 20 == 0 or idx == len(needed_clean):
                    clean_file.write_text(json.dumps(clean_caps, indent=2), encoding="utf-8")
                    print(f"[{model_name}] clean {idx}/{len(needed_clean)}", flush=True)
        out["clean"] = clean_caps

        for atk, eps, key, af in pending_specs:
            adv_paths = _ensure_adv_images(entries, atk, eps, adv_img_dir, attack_suite, cache_dir)
            cur = out[key]
            todo = [e for e in entries if e.sample_id not in cur]
            print(f"[{model_name}] Generating {key} captions ({len(todo)} samples)...", flush=True)
            for idx, e in enumerate(todo, 1):
                cur[e.sample_id] = bb.generate_caption(Image.open(adv_paths[e.sample_id]).convert("RGB"))
                if idx % 20 == 0 or idx == len(todo):
                    af.write_text(json.dumps(cur, indent=2), encoding="utf-8")
                    print(f"[{model_name}] {key} {idx}/{len(todo)}", flush=True)
            out[key] = cur
        return out
    finally:
        del bb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_smoke_pipeline(out_dir: Path, hardware: str = "gpu_6gb_local") -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RobconConfig(hardware=hardware, output_dir=str(out_dir))

    existing_imgs = [Path("BACON/data/test.jpg")] if Path("BACON/data/test.jpg").exists() else []
    entries = build_local_benchmark_manifest(out_dir / "data", existing_images=existing_imgs)
    save_manifest(entries, out_dir / "manifest.json")
    leak_report = verify_no_leakage(entries)

    clean_preds, adv_coa, adv_pgd, n_sc, e_sc, s_sc = _build_smoke_captions(entries)
    precomp = {
        "BACON": {"clean": clean_preds, "CoA-100_eps8": adv_coa, "PGD-20_eps8": adv_pgd},
        "LLaVA-1.5-7B": {"clean": clean_preds, "CoA-100_eps8": adv_coa},
    }

    s1 = run_stage1(out_dir, manifest_path=out_dir / "manifest.json", precomputed_captions=precomp)
    s3 = run_stage3_validation(
        entries, clean_preds, adv_coa, out_dir,
        node_visual_scores_map=n_sc, edge_visual_scores_map=e_sc, superclass_scores_map=s_sc, config=cfg,
    )
    s4 = run_stage4_ablations(
        entries, clean_preds, adv_coa, out_dir,
        node_visual_scores_map=n_sc, edge_visual_scores_map=e_sc, superclass_scores_map=s_sc,
    )

    from csv import DictReader
    with (out_dir / "stage3_mechanism_rows.csv").open(encoding="utf-8") as f:
        s3_rows = list(DictReader(f))
    for r in s3_rows:
        for num_k in ("OC", "AC", "RC", "ACC", "graph_F1", "dep_violation_rate"):
            r[num_k] = float(r[num_k])
    s5 = run_stage5_generalization(s3_rows, out_dir)
    generate_all_plots_from_results(out_dir)

    summary = {"leak_check": leak_report, "stage1": s1, "stage3": s3, "stage4": s4, "stage5": s5}
    (out_dir / "full_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_full_remote_experiment(args) -> None:
    """Execute complete Stages 1 -> 2/3 -> 4 -> 5 -> Plots on remote 8GB GPU with caching."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RobconConfig(hardware=args.hardware, output_dir=str(out_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    manifest_path = Path(args.manifest) if args.manifest else (out_dir / "manifest.json")
    entries = load_manifest(manifest_path)
    eval_entries = _stratified_eval_subset([e for e in entries if e.split != "train"], args.max_eval_per_dataset)
    train_entries = [e for e in entries if e.split == "train"]
    print(f"Loaded manifest: {len(train_entries)} train, {len(eval_entries)} eval samples")

    bacon_paths = {
        "bacon_repo_dir": args.bacon_repo,
        "captioner_dir": args.bacon_ckpt,
        "llava_base_dir": args.llava_base,
    }
    clip_m, clip_pre = _load_clip_if_available(args.clip_ckpt, device)
    atk_suite = AttackSuite(clip_model=clip_m, device=device, use_lpips=True)
    cache_dir = out_dir / "caption_cache"
    adv_img_dir = out_dir / "adv_images"

    attack_specs = []
    for atk in args.attacks:
        budgets = args.eps_sweep if atk == "PGD-20" else [8]
        for eps in budgets:
            attack_specs.append((atk, eps))

    # ---- STAGE 1: Research-Gap Characterization (RG1-RG12) ----
    if args.mode in ("stage1", "full"):
        precomp: Dict[str, Dict[str, Dict[str, str]]] = {}
        for m_name in args.models:
            res_map = _generate_model_captions_cached(
                eval_entries, m_name, attack_specs, cache_dir, adv_img_dir, bacon_paths, atk_suite, cfg.profile.load_in_4bit
            )
            if res_map:
                # Also include any previously cached attack/eps splits on disk (e.g., full PGD eps_sweep)
                for cf in sorted(cache_dir.glob(f"{m_name}__*__eps*.json")):
                    stem = cf.stem  # Model__ATK__epsX
                    parts = stem.split("__")
                    if len(parts) == 3:
                        ckey = f"{parts[1]}_{parts[2]}"
                        if ckey not in res_map:
                            raw_c = json.loads(cf.read_text(encoding="utf-8"))
                            res_map[ckey] = raw_c["adv"] if ("adv" in raw_c and "clean" in raw_c) else raw_c
                precomp[m_name] = res_map
        run_stage1(out_dir / "stage1", manifest_path=manifest_path, precomputed_captions=precomp)

    # ---- STAGE 2: Train Coupled AB LoRA Adapter (<=8GB VRAM) ----
    ckpt_dir = out_dir / "robcon_ab_checkpoint"
    if args.mode in ("train", "full") and train_entries:
        active_train = train_entries[: args.train_samples] if args.train_samples > 0 else train_entries
        need_teacher = any((not e.target_structured_caption and not e.clean_captions) for e in active_train)
        bb = try_load_backbone("BACON", bacon_paths=bacon_paths, load_4bit=cfg.profile.load_in_4bit) if need_teacher else None
        train_samples: List[TrainSample] = []
        for e in active_train:
            cln_img = Image.open(e.image_path).convert("RGB")
            if not e.target_structured_caption:
                if e.clean_captions:
                    e.target_structured_caption = e.clean_captions[0]
                elif bb is not None:
                    e.target_structured_caption = bb.generate_caption(cln_img)
            if not e.target_structured_caption:
                continue
            adv_p = adv_img_dir / "train" / f"{e.sample_id}_CoA100.png"
            if not adv_p.exists():
                adv_p.parent.mkdir(parents=True, exist_ok=True)
                atk_r = atk_suite.generate(
                    cln_img, "CoA-100", eps_255=8,
                    clean_text=e.clean_captions[0] if e.clean_captions else "",
                    target_text="a blurry empty background",
                )
                atk_r.adv_image.save(adv_p)
            e.adv_paths["CoA-100"] = str(adv_p)
            train_samples.append(
                TrainSample(e.sample_id, e.image_path, str(adv_p), e.target_structured_caption)
            )
        save_manifest(entries, manifest_path)
        if bb is not None:
            del bb
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        trainer = CoupledLoRATrainer(cfg)
        trainer.train_backbone_and_equilibrium(
            train_samples, str(ckpt_dir), args.bacon_ckpt, args.llava_base, args.bacon_repo, epochs=args.epochs
        )

    # ---- STAGE 3, 4, 5: Mechanism Validation, Ablations A/B/C, Generalization & Plots ----
    if args.mode in ("stage3", "stage4", "stage5", "full"):
        primary_model = args.models[0] if args.models else "BACON"
        rob_paths = dict(bacon_paths)
        if ckpt_dir.exists():
            rob_paths["robcon_adapter_dir"] = str(ckpt_dir)
        cap_map = _generate_model_captions_cached(
            eval_entries, primary_model, [("CoA-100", 8)], cache_dir, adv_img_dir, rob_paths, atk_suite, cfg.profile.load_in_4bit
        )
        if not cap_map:
            raise RuntimeError(f"No cached or live {primary_model} captions available for Stages 3-5.")
        cln_p, adv_p = cap_map["clean"], cap_map["CoA-100_eps8"]
        n_sc_map, e_sc_map, s_sc_map, cln_n_map = _compute_clip_evidence_maps(
            eval_entries, adv_p, adv_img_dir, "CoA-100", 8, clip_m, clip_pre, device
        )

        if args.mode in ("stage3", "full"):
            run_stage3_validation(
                eval_entries, cln_p, adv_p, out_dir / "stage3",
                node_visual_scores_map=n_sc_map,
                edge_visual_scores_map=e_sc_map,
                superclass_scores_map=s_sc_map,
                clean_node_visual_scores_map=cln_n_map,
                config=cfg,
            )

        if args.mode in ("stage4", "full"):
            run_stage4_ablations(
                eval_entries, cln_p, adv_p, out_dir / "stage4",
                node_visual_scores_map=n_sc_map,
                edge_visual_scores_map=e_sc_map,
                superclass_scores_map=s_sc_map,
                clean_node_visual_scores_map=cln_n_map,
            )

        if args.mode in ("stage5", "full"):
            robcon_sys = ROBCONv2System(cfg, clip_model=clip_m, clip_preprocess=clip_pre)
            robcon_sys.visual_scorer.device = device
            all_s5_rows: List[Dict[str, Any]] = []
            for m_name in args.models:
                cf_cln = cache_dir / f"{m_name}__clean.json"
                if not cf_cln.exists():
                    continue
                cln_m = json.loads(cf_cln.read_text(encoding="utf-8"))
                for atk in args.attacks:
                    cfile = cache_dir / f"{m_name}__{atk}__eps8.json"
                    if not cfile.exists():
                        continue
                    adv_m = json.loads(cfile.read_text(encoding="utf-8"))
                    m_n_sc, m_e_sc, m_s_sc, m_cln_n = _compute_clip_evidence_maps(
                        eval_entries, adv_m, adv_img_dir, atk, 8, clip_m, clip_pre, device
                    )
                    all_s5_rows.extend(
                        evaluate_predictions(eval_entries, cln_m, adv_m, m_name, atk, 8, robcon_system=None)
                    )
                    all_s5_rows.extend(
                        evaluate_predictions(
                            eval_entries, cln_m, adv_m, f"{m_name}+ROBCON-AB", atk, 8,
                            robcon_system=robcon_sys, solver_mode="joint_robcon",
                            node_visual_scores_map=m_n_sc,
                            edge_visual_scores_map=m_e_sc,
                            superclass_scores_map=m_s_sc,
                            clean_node_visual_scores_map=m_cln_n,
                        )
                    )
            write_csv(all_s5_rows, out_dir / "stage5" / "stage5_cross_model_dataset_rows.csv")
            run_stage5_generalization(all_s5_rows, out_dir / "stage5")

            # Export blind human evaluation sheet (G5)
            human_recs = []
            for e in eval_entries[: min(50, len(eval_entries))]:
                sid = e.sample_id
                human_recs.append({"sample_id": sid, "clean_image_path": e.image_path, "adv_image_path": "", "blind_id": "SYS_A", "caption": adv_p.get(sid, "")})
                out_r = robcon_sys.reconstruct(
                    adv_caption=adv_p.get(sid, ""),
                    clean_caption=cln_p.get(sid, ""),
                    node_visual_scores=(n_sc_map or {}).get(sid),
                    clean_node_visual_scores=(cln_n_map or {}).get(sid),
                    edge_visual_scores=(e_sc_map or {}).get(sid),
                    superclass_scores=(s_sc_map or {}).get(sid),
                    attack_strength=8.0 / 16.0,
                )
                human_recs.append({"sample_id": sid, "clean_image_path": e.image_path, "adv_image_path": "", "blind_id": "SYS_B", "caption": out_r["reconstructed_natural_caption"]})
            export_blind_human_eval_sheet(human_recs, out_dir / "stage5" / "human_eval_blind_sheet.csv")

        for sub in ("stage1", "stage3", "stage4", "stage5"):
            if (out_dir / sub).exists():
                generate_all_plots_from_results(out_dir / sub)


def main():
    parser = argparse.ArgumentParser(description="ROBCON v2 Full Pipeline Runner")
    parser.add_argument(
        "--mode",
        choices=["smoke", "prepare_data", "stage1", "train", "stage3", "stage4", "stage5", "full", "plots"],
        default="smoke",
    )
    parser.add_argument("--hardware", choices=["gpu_8gb", "gpu_6gb_local", "cpu_smoke"], default="gpu_8gb")
    parser.add_argument("--out_dir", default="robcon_v2_outputs")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--datasets", nargs="+", default=["COCO", "NoCaps", "Flickr30k", "Winoground"])
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_eval_per_dataset", type=int, default=0)
    parser.add_argument("--train_samples", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--models", nargs="+", default=["BACON", "LLaVA-1.5-7B", "BLIP-2", "InstructBLIP", "BLIP"])
    parser.add_argument("--attacks", nargs="+", default=["FGSM", "PGD-20", "CoA-100"])
    parser.add_argument("--eps_sweep", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--bacon_repo", default="BACON")
    parser.add_argument("--bacon_ckpt", default="BACON/ckpt/captioner")
    parser.add_argument("--llava_base", default="BACON/ckpt/llava-v1.5-13b")
    parser.add_argument("--clip_ckpt", default="BACON/ckpt/ViT-B-32.pt")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "smoke":
        res = run_smoke_pipeline(out_dir, hardware=args.hardware)
        print("Smoke pipeline completed. Leak check passed:", res["leak_check"]["passed"])
    elif args.mode == "prepare_data":
        all_entries = []
        for ds in args.datasets:
            all_entries.extend(
                prepare_hf_dataset_manifest(
                    ds, out_dir / "datasets", max_samples=args.max_samples, train_samples=args.train_samples
                )
            )
        save_manifest(all_entries, out_dir / "manifest.json")
        print("Saved manifest with", len(all_entries), "samples; leakage check:", verify_no_leakage(all_entries))
    elif args.mode == "plots":
        generate_all_plots_from_results(out_dir)
    else:
        run_full_remote_experiment(args)


if __name__ == "__main__":
    main()
