from huggingface_hub import HfApi
from datasets import load_dataset_builder

api = HfApi()
for q in ["coco-caption", "nocaps", "flickr30k", "winoground", "flickr8k"]:
    cands = [d.id for d in api.list_datasets(search=q, sort="downloads", limit=6)]
    print(f"=== {q} ===", cands)
    for cid in cands[:4]:
        try:
            b = load_dataset_builder(cid)
            print("  OK:", cid, "splits:", list(b.info.splits.keys()) if b.info.splits else None, "cols:", list(b.info.features.keys()) if b.info.features else None)
        except Exception as e:
            print("  SKIP:", cid, type(e).__name__, str(e)[:80])
