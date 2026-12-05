import json
from pathlib import Path
from collections import Counter

cache = Path("robcon_v2_outputs/full_run/caption_cache")
for fn in ["BLIP__clean.json", "BLIP__CoA-100__eps8.json", "BLIP-2__clean.json", "BLIP-2__CoA-100__eps8.json"]:
    p = cache / fn
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"=== {fn} ({len(d)}) ===")
        for k in list(d.keys())[:8]:
            print(f"  {k}: {d[k]!r}")

m = json.loads(Path("robcon_v2_outputs/full_run/manifest.json").read_text(encoding="utf-8"))
by_ds = {}
for row in m:
    by_ds.setdefault((row["dataset"], row["split"]), []).append(row["image_sha256"])
for k, hs in by_ds.items():
    print(f"Manifest {k}: total={len(hs)}, unique_images={len(set(hs))}")
