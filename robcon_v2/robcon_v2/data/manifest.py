"""Dataset manifest builder, strict category-disjoint split verifier, and dataset loaders."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from PIL import Image, ImageDraw

from ..graph.taxonomy import canonicalize_concept, is_seen_category


@dataclass
class ManifestEntry:
    sample_id: str
    dataset: str
    split: str                  # train | val | test | open_set_test
    image_path: str
    clean_captions: List[str]
    target_structured_caption: str = ""
    target_type: str = "human_reference"  # human_reference | bacon_audited | pseudo_label
    categories: List[str] = field(default_factory=list)
    seen_categories: List[str] = field(default_factory=list)
    novel_categories: List[str] = field(default_factory=list)
    nocaps_domain: str = "seen"           # seen | in-domain | near-domain | out-domain
    visibility_tag: str = "prominent"     # prominent | small | occluded | boundary | crowded
    adv_paths: Dict[str, str] = field(default_factory=dict)
    image_sha256: str = ""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_no_leakage(entries: List[ManifestEntry]) -> Dict[str, Any]:
    """Verify strict image-hash and open-set category disjointness across splits."""
    train_hashes: Set[str] = set()
    train_cats: Set[str] = set()
    for e in entries:
        if e.split == "train":
            if e.image_sha256:
                train_hashes.add(e.image_sha256)
            for c in e.categories:
                train_cats.add(canonicalize_concept(c))

    image_leaks: List[str] = []
    category_leaks: List[Tuple[str, str]] = []
    for e in entries:
        if e.split != "train":
            if e.image_sha256 and e.image_sha256 in train_hashes:
                image_leaks.append(e.sample_id)
            for nc in e.novel_categories:
                c_norm = canonicalize_concept(nc)
                if c_norm in train_cats:
                    category_leaks.append((e.sample_id, c_norm))

    return {
        "total_entries": len(entries),
        "image_leaks": image_leaks,
        "category_leaks": category_leaks,
        "passed": len(image_leaks) == 0 and len(category_leaks) == 0,
    }


def save_manifest(entries: List[ManifestEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(e) for e in entries]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_manifest(path: Path) -> List[ManifestEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [ManifestEntry(**item) for item in raw]


def build_local_benchmark_manifest(
    root_dir: Path,
    existing_images: Optional[List[Path]] = None,
) -> List[ManifestEntry]:
    """Build a reproducible multi-scene benchmark manifest from local assets + deterministic fixtures.

    Used for offline smoke tests & unit verification when full COCO/NoCaps/Flickr30k are not yet downloaded.
    """
    img_dir = root_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    scenes = [
        {
            "id": "coco_0001", "dataset": "COCO", "split": "test", "domain": "seen", "vis": "prominent",
            "caption": "A man in a blue jacket is riding a red bicycle on a street.",
            "bacon": (
                "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nstreet cycling\n"
                "&&Background&&\nstreet\n&&Foreground&&\nman riding bicycle\n"
                "%%Object list%%\n<man> (living; foreground; blue jacket.; color: blue.) "
                "<bicycle> (inanimate; foreground; red bicycle.; color: red.) "
                "<street> (inanimate; background; paved street.; color: gray.)\n"
                "%%Relationships%%\n<man> [riding] <bicycle>. <bicycle> [on] <street>.\n"
                "%%Locations%%\n* man (width: 120px; height: 240px; x: 160px; y: 120px)\n"
                "* bicycle (width: 180px; height: 140px; x: 140px; y: 240px)"
            ),
            "cats": ["man", "bicycle", "street"], "novel": [], "color": (45, 90, 160),
        },
        {
            "id": "nocaps_0001", "dataset": "NoCaps", "split": "open_set_test", "domain": "out-domain", "vis": "prominent",
            "caption": "A woman holding a wooden violin next to a brown chair.",
            "bacon": (
                "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nmusician indoors\n"
                "&&Background&&\nroom\n&&Foreground&&\nwoman holding violin\n"
                "%%Object list%%\n<woman> (living; foreground; standing woman.; color: black.) "
                "<violin> (inanimate; foreground; wooden violin.; color: brown.) "
                "<chair> (inanimate; background; brown wooden chair.; color: brown.)\n"
                "%%Relationships%%\n<woman> [holding] <violin>. <woman> [next to] <chair>.\n"
                "%%Locations%%\n* woman (width: 130px; height: 280px; x: 180px; y: 100px)\n"
                "* violin (width: 70px; height: 110px; x: 210px; y: 180px)"
            ),
            "cats": ["woman", "violin", "chair"], "novel": ["violin"], "color": (120, 75, 45),
        },
        {
            "id": "nocaps_0002", "dataset": "NoCaps", "split": "open_set_test", "domain": "near-domain", "vis": "small",
            "caption": "A white flamingo standing in shallow water near green trees.",
            "bacon": (
                "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nbird by water\n"
                "&&Background&&\ngreen trees\n&&Foreground&&\nwhite flamingo\n"
                "%%Object list%%\n<flamingo> (living; foreground; tall white flamingo.; color: white.) "
                "<tree> (inanimate; background; green trees.; color: green.)\n"
                "%%Relationships%%\n<flamingo> [near] <tree>.\n"
                "%%Locations%%\n* flamingo (width: 90px; height: 220px; x: 200px; y: 150px)"
            ),
            "cats": ["flamingo", "tree"], "novel": ["flamingo"], "color": (50, 140, 80),
        },
        {
            "id": "flickr_0001", "dataset": "Flickr30k", "split": "test", "domain": "seen", "vis": "crowded",
            "caption": "A dog is chasing a small ball in front of a boy sitting on a bench.",
            "bacon": (
                "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\npark play\n"
                "&&Background&&\nbench\n&&Foreground&&\ndog chasing ball\n"
                "%%Object list%%\n<dog> (living; foreground; brown dog running.; color: brown.) "
                "<sports ball> (inanimate; foreground; small yellow ball.; color: yellow.) "
                "<boy> (living; background; sitting boy.; color: blue.) "
                "<bench> (inanimate; background; wooden bench.; color: brown.)\n"
                "%%Relationships%%\n<dog> [chasing] <sports ball>. <boy> [sitting on] <bench>. <dog> [in front of] <boy>.\n"
                "%%Locations%%\n* dog (width: 110px; height: 90px; x: 100px; y: 300px)"
            ),
            "cats": ["dog", "sports ball", "boy", "bench"], "novel": [], "color": (160, 130, 60),
        },
        {
            "id": "wino_0001", "dataset": "Winoground", "split": "test", "domain": "seen", "vis": "prominent",
            "caption": "A person is pushing a metal cart behind a parked car.",
            "bacon": (
                "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nparking lot\n"
                "&&Background&&\ncar\n&&Foreground&&\nperson pushing cart\n"
                "%%Object list%%\n<person> (living; foreground; standing person.; color: black.) "
                "<cart> (inanimate; foreground; metal cart.; color: silver.) "
                "<car> (inanimate; background; white parked car.; color: white.)\n"
                "%%Relationships%%\n<person> [pushing] <cart>. <person> [behind] <car>.\n"
                "%%Locations%%\n* person (width: 110px; height: 220px; x: 140px; y: 150px)"
            ),
            "cats": ["person", "cart", "car"], "novel": ["cart"], "color": (110, 115, 125),
        },
    ]

    entries: List[ManifestEntry] = []
    for idx, sc in enumerate(scenes):
        if existing_images and idx < len(existing_images) and existing_images[idx].exists():
            src_img = Image.open(existing_images[idx]).convert("RGB").resize((256, 256))
            out_img = img_dir / f"{sc['id']}.png"
            src_img.save(out_img)
        else:
            out_img = img_dir / f"{sc['id']}.png"
            im = Image.new("RGB", (256, 256), sc["color"])
            draw = ImageDraw.Draw(im)
            draw.rectangle([40, 60, 130, 210], fill=(220, 80, 70))
            draw.ellipse([140, 110, 220, 200], fill=(240, 220, 90))
            im.save(out_img)

        seen = [c for c in sc["cats"] if is_seen_category(c)]
        novel = sc["novel"] or [c for c in sc["cats"] if not is_seen_category(c)]
        entries.append(
            ManifestEntry(
                sample_id=sc["id"],
                dataset=sc["dataset"],
                split=sc["split"],
                image_path=str(out_img),
                clean_captions=[sc["caption"]],
                target_structured_caption=sc["bacon"],
                target_type="bacon_audited",
                categories=sc["cats"],
                seen_categories=seen,
                novel_categories=novel,
                nocaps_domain=sc["domain"],
                visibility_tag=sc["vis"],
                image_sha256=file_sha256(out_img),
            )
        )
    return entries


def prepare_hf_dataset_manifest(
    dataset_name: str,
    out_dir: Path,
    max_samples: int = 500,
    split: str = "test",
    train_samples: int = 200,
) -> List[ManifestEntry]:
    """Stream & build manifest for COCO / NoCaps / Flickr30k / Winoground / Flickr8k / CC3M via HuggingFace."""
    from datasets import load_dataset

    img_dir = out_dir / dataset_name.lower() / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    entries: List[ManifestEntry] = []

    # (hf_id, cfg_name, eval_split_name, train_split_name) -- verified parquet-native (no .py script)
    ds_map = {
        "COCO": ("jxie/coco_captions", None, "validation", "train"),
        "NoCaps": ("lmms-lab-encoder/NoCaps", None, "validation", None),
        "Flickr30k": ("lmms-lab-encoder/flickr30k", None, "test", None),
        "Winoground": ("mm-eval/Winoground", None, "test", None),
        "Flickr8k": ("jxie/flickr8k", None, "test", None),
        "CC3M": ("pixparse/cc3m-wds", None, "validation", None),
    }
    if dataset_name not in ds_map:
        raise ValueError(f"Unsupported HF dataset: {dataset_name}. Supported: {list(ds_map.keys())}")

    hf_id, cfg_name, hf_eval_split, hf_train_split = ds_map[dataset_name]

    def _extract_row(row: Dict[str, Any]):
        if dataset_name == "Winoground":
            img = row.get("media") or row.get("image_0") or row.get("image")
            if isinstance(img, dict) and "bytes" in img:
                import io
                img = Image.open(io.BytesIO(img["bytes"]))
            elif isinstance(img, list) and img:
                img = img[0]
            caps = [c for c in (row.get("caption_0", ""), row.get("caption_1", "")) if c] or [""]
        elif dataset_name == "NoCaps":
            img = row.get("image")
            raw_caps = row.get("annotations_captions") or row.get("captions") or [""]
            caps = [str(c) for c in raw_caps] if isinstance(raw_caps, list) else [str(raw_caps)]
        elif dataset_name == "Flickr8k":
            img = row.get("image")
            caps = [row[k] for k in ("caption_0", "caption_1", "caption_2", "caption_3", "caption_4") if row.get(k)]
            if not caps:
                caps = [str(row.get("caption", ""))]
        else:
            img = row.get("image") or row.get("jpg")
            raw_caps = row.get("annotations_captions") or row.get("captions") or row.get("caption") or row.get("sentences") or row.get("txt") or ""
            if isinstance(raw_caps, dict):
                caps = raw_caps.get("raw", []) or [""]
            elif isinstance(raw_caps, list):
                caps = [c["raw"] if isinstance(c, dict) and "raw" in c else str(c) for c in raw_caps]
            else:
                caps = [str(raw_caps)]
        return img, caps

    from ..graph.parser import parse_freeform_caption

    def _infer_cats_and_domain(caps_list: List[str], raw_domain: Optional[str]) -> Tuple[List[str], List[str], List[str], str]:
        g_tmp = parse_freeform_caption(caps_list[0] if caps_list else "")
        cats = sorted(g_tmp.concept_set())
        seen_c = [c for c in cats if is_seen_category(c)]
        novel_c = [c for c in cats if not is_seen_category(c)]
        if raw_domain and raw_domain != "None":
            dom = str(raw_domain)
        elif dataset_name == "NoCaps":
            dom = "out-domain" if novel_c else "in-domain"
        else:
            dom = "seen"
        return cats, seen_c, novel_c, dom

    import io

    def _image_md5(pil_img: Image.Image) -> str:
        buf = io.BytesIO()
        pil_img.convert("RGB").save(buf, format="PNG")
        return hashlib.sha256(buf.getvalue()).hexdigest()

    seen_train_hashes: Set[str] = set()

    # 1. Optional training split (COCO only by default to avoid open-set leakage)
    if dataset_name == "COCO" and hf_train_split and train_samples > 0:
        ds_tr = load_dataset(hf_id, cfg_name, split=hf_train_split, streaming=True)
        tr_by_hash: Dict[str, ManifestEntry] = {}
        for row in ds_tr:
            if len(tr_by_hash) >= train_samples:
                break
            img, caps = _extract_row(row)
            if img is None:
                continue
            cats, seen_c, novel_c, dom = _infer_cats_and_domain(caps, None)
            if novel_c:
                continue
            h_val = _image_md5(img)
            if h_val in tr_by_hash:
                for c in caps:
                    if c not in tr_by_hash[h_val].clean_captions:
                        tr_by_hash[h_val].clean_captions.append(c)
                continue
            sid = f"coco_train_{len(tr_by_hash):05d}"
            img_path = img_dir / f"{sid}.png"
            img.convert("RGB").save(img_path)
            tr_by_hash[h_val] = ManifestEntry(
                sample_id=sid,
                dataset=dataset_name,
                split="train",
                image_path=str(img_path),
                clean_captions=list(caps),
                target_type="human_reference",
                categories=cats,
                seen_categories=seen_c,
                novel_categories=[],
                nocaps_domain="seen",
                image_sha256=file_sha256(img_path),
            )
            seen_train_hashes.add(h_val)
        entries.extend(tr_by_hash.values())

    # 2. Evaluation split (deduplicated by image content)
    ds_ev = load_dataset(hf_id, cfg_name, split=hf_eval_split, streaming=True)
    ev_by_hash: Dict[str, ManifestEntry] = {}
    for row in ds_ev:
        if len(ev_by_hash) >= max_samples:
            break
        img, caps = _extract_row(row)
        if img is None:
            continue
        h_val = _image_md5(img)
        if h_val in seen_train_hashes:
            continue
        if h_val in ev_by_hash:
            for c in caps:
                if c not in ev_by_hash[h_val].clean_captions:
                    ev_by_hash[h_val].clean_captions.append(c)
            continue
        sid = f"{dataset_name.lower()}_{len(ev_by_hash):05d}"
        img_path = img_dir / f"{sid}.png"
        img.convert("RGB").save(img_path)
        cats, seen_c, novel_c, dom = _infer_cats_and_domain(caps, row.get("domain"))
        ev_by_hash[h_val] = ManifestEntry(
            sample_id=sid,
            dataset=dataset_name,
            split="open_set_test" if dataset_name == "NoCaps" else "test",
            image_path=str(img_path),
            clean_captions=list(caps),
            target_type="human_reference",
            categories=cats,
            seen_categories=seen_c,
            novel_categories=novel_c,
            nocaps_domain=dom,
            image_sha256=file_sha256(img_path),
        )
    entries.extend(ev_by_hash.values())
    return entries
