from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

api = HfApi()
base = Path("BACON/ckpt")

def smart_download(repo_id: str, target_dir: Path, keep_exact=()):
    target_dir.mkdir(parents=True, exist_ok=True)
    files = set(api.list_repo_files(repo_id))
    has_safe = any(f.endswith(".safetensors") for f in files)
    ignores = [".cache/**"]
    if has_safe:
        # Skip duplicate PyTorch .bin weight shards when .safetensors are present
        for f in files:
            if (f.endswith(".bin") or ".bin.index.json" in f) and f not in keep_exact:
                ignores.append(f)
    print(f"Downloading {repo_id} -> {target_dir} (ignoring {len(ignores)-1} duplicate files)...", flush=True)
    snapshot_download(repo_id=repo_id, local_dir=str(target_dir), ignore_patterns=ignores)

smart_download("ztyang196/bacon-captioner", base / "captioner")
smart_download("openai/clip-vit-large-patch14-336", base / "clip-vit-large-patch14-336")
smart_download("liuhaotian/llava-v1.5-13b", base / "llava-v1.5-13b", keep_exact={"mm_projector.bin"})
print("All BACON checkpoints ready!", flush=True)
