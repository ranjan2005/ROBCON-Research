import json
import shutil
import time
from pathlib import Path
import torch
from safetensors.torch import save_file

t0 = time.time()
base_dir = Path("BACON/ckpt/llava-v1.5-13b")
cap_dir = Path("BACON/ckpt/captioner")
out_dir = Path("BACON/ckpt/bacon_merged_13b")
out_dir.mkdir(parents=True, exist_ok=True)

# Copy configs & tokenizer
for fname in (
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "mm_projector.bin",
):
    src = base_dir / fname
    if src.exists():
        shutil.copy2(src, out_dir / fname)

# Copy captioner config (with clip local path preserved)
cfg = json.loads((cap_dir / "config.json").read_text(encoding="utf-8"))
cfg["mm_vision_tower"] = "BACON/ckpt/clip-vit-large-patch14-336"
(out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

print("Loading captioner adapter_model.bin & non_lora_trainables.bin...", flush=True)
acfg = json.loads((cap_dir / "adapter_config.json").read_text(encoding="utf-8"))
scale = float(acfg["lora_alpha"]) / float(acfg["r"])
lora_sd = torch.load(cap_dir / "adapter_model.bin", map_location="cpu", weights_only=False)
nlt_sd = torch.load(cap_dir / "non_lora_trainables.bin", map_location="cpu", weights_only=False)

# Index LoRA pairs by base weight name (e.g., "model.layers.0.self_attn.q_proj.weight")
lora_pairs = {}
for k in lora_sd:
    if ".lora_A." in k:
        clean_mod = k
        if clean_mod.startswith("base_model.model."):
            clean_mod = clean_mod[len("base_model.model.") :]
        base_w = clean_mod.replace(".lora_A.weight", ".weight")
        kb = k.replace(".lora_A.", ".lora_B.")
        lora_pairs[base_w] = (lora_sd[k], lora_sd[kb])
print(f"Indexed {len(lora_pairs)} LoRA weight deltas (scale={scale}).", flush=True)

idx_data = json.loads((base_dir / "pytorch_model.bin.index.json").read_text(encoding="utf-8"))
shard_files = sorted(set(idx_data["weight_map"].values()))
new_weight_map = {}
merged_count = 0

for s_i, shard_name in enumerate(shard_files, 1):
    print(f"Processing shard {s_i}/{len(shard_files)}: {shard_name}...", flush=True)
    sd = torch.load(base_dir / shard_name, map_location="cpu", weights_only=False)
    for k in list(sd.keys()):
        if k in lora_pairs:
            wA, wB = lora_pairs[k]
            delta = (wB.float() @ wA.float()) * scale
            sd[k] = (sd[k].float() + delta).to(torch.float16)
            merged_count += 1
    out_shard = shard_name.replace("pytorch_model-", "model-").replace(".bin", ".safetensors")
    # Ensure contiguous fp16 tensors
    clean_sd = {k: (v.contiguous().to(torch.float16) if torch.is_floating_point(v) else v.contiguous()) for k, v in sd.items()}
    if s_i == len(shard_files):
        # Update mm_projector weights from BACON non_lora_trainables inside last shard
        for nk, nv in nlt_sd.items():
            clean_k = nk
            if clean_k.startswith("base_model.model."):
                clean_k = clean_k[len("base_model.model.") :]
            clean_sd[clean_k] = nv.contiguous().to(torch.float16)
            print(f"  Applied non_lora_trainable: {clean_k} {tuple(nv.shape)}", flush=True)
    for k in clean_sd:
        new_weight_map[k] = out_shard
    save_file(clean_sd, str(out_dir / out_shard))
    del sd, clean_sd

assert merged_count == len(lora_pairs), f"Expected {len(lora_pairs)} merges, got {merged_count}"
(out_dir / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": idx_data.get("metadata", {}), "weight_map": new_weight_map}, indent=2),
    encoding="utf-8",
)
print(f"Merged {merged_count} LoRA modules into {out_dir} in {time.time() - t0:.1f}s!", flush=True)
