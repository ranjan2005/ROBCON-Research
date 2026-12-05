"""Audited parser mapping BACON structured captions and free-form VLM captions to SceneGraph."""

import re
from typing import Dict, List, Optional, Tuple

from .schema import ObjectNode, RelationTriple, SceneGraph
from .taxonomy import (
    ATTRIBUTE_VOCAB,
    RELATION_FAMILIES,
    canonicalize_concept,
    canonicalize_relation,
    extract_attributes_from_text,
    get_relation_family,
)


_TAG_RE = re.compile(r"<([^>]*)>")
_REL_PRED_RE = re.compile(r"\[([^\]]*)\]")
_BACON_POS_RE = re.compile(
    r"([a-zA-Z0-9_\-\s]+?)\s*[\(\{]\s*(?:width|w)\s*:\s*([\d.]+)\s*(?:px)?\s*;\s*"
    r"(?:height|h)\s*:\s*([\d.]+)\s*(?:px)?\s*;\s*"
    r"(?:x|x_min)\s*:\s*([\d.]+)\s*(?:px)?\s*;\s*"
    r"(?:y|y_min)\s*:\s*([\d.]+)\s*(?:px)?",
    re.IGNORECASE,
)


def _strip_tags(text: str) -> str:
    return re.sub(_TAG_RE, r"\1", text).strip()


def _match_node_id(label: str, nodes: List[ObjectNode]) -> Optional[str]:
    target = canonicalize_concept(label)
    raw_low = label.strip().lower()
    for n in nodes:
        if n.raw_name.lower() == raw_low or n.node_id.lower() == raw_low:
            return n.node_id
    for n in nodes:
        if canonicalize_concept(n.concept) == target:
            return n.node_id
    return None


def parse_bacon_caption(caption: str, width: int = 512, height: int = 512) -> SceneGraph:
    """Parse BACON %% ... && ... structured caption strictly, recording warnings on malformed fields."""
    warnings: List[str] = []
    nodes: List[ObjectNode] = []
    edges: List[RelationTriple] = []
    overall = ""

    parts = caption.split("%%")
    if len(parts) < 7:
        warnings.append("missing_bacon_delimiters")
        return parse_freeform_caption(caption, format_valid=False, warnings=warnings)

    # Section 1: Overall description
    sec_overall = parts[2]
    sub = sec_overall.split("&&")
    if len(sub) >= 9:
        overall = " ".join(_strip_tags(sub[s]) for s in (2, 4, 6, 8) if s < len(sub))
        overall = re.sub(r"\s+", " ", overall).strip()
    else:
        overall = _strip_tags(sec_overall)
        warnings.append("malformed_overall_section")

    # Section 2: Object list
    sec_objects = parts[4].replace("\n", " ")
    raw_items = [it.strip() for it in sec_objects.split(")") if it.strip()]
    for idx, item in enumerate(raw_items):
        if "(" not in item:
            warnings.append(f"malformed_object_entry:{idx}")
            continue
        raw_name_part, rest = item.split("(", 1)
        raw_name = _strip_tags(raw_name_part).strip(" *-\t")
        if not raw_name:
            continue
        fields = [f.strip() for f in rest.split(";")]
        cat_living = fields[0].lower() if len(fields) > 0 else "unknown"
        loc_layer = fields[1].lower() if len(fields) > 1 else "unknown"
        desc_text = _strip_tags(fields[2]) if len(fields) > 2 else ""
        color_text = _strip_tags(fields[3]) if len(fields) > 3 else ""

        attrs = extract_attributes_from_text(f"{desc_text} {color_text}")
        if ":" in color_text:
            for c_tok in re.findall(r"[a-zA-Z]+", color_text.split(":", 1)[1].lower()):
                if c_tok in ATTRIBUTE_VOCAB["color"]:
                    attrs["color"].add(c_tok)

        canon = canonicalize_concept(raw_name)
        node_id = f"obj_{len(nodes)}_{canon.replace(' ', '_')}"
        nodes.append(
            ObjectNode(
                node_id=node_id,
                raw_name=raw_name,
                concept=canon,
                category_living=cat_living,
                location_layer=loc_layer,
                description=desc_text,
                attributes={k: sorted(v) for k, v in attrs.items() if v},
            )
        )

    # Section 3: Relationships (<A> [rel] <B>)
    sec_rels = parts[6].replace("\n", " ")
    for r_idx, sent in enumerate([s.strip() for s in sec_rels.split(".") if s.strip()]):
        nouns = _TAG_RE.findall(sent)
        preds = _REL_PRED_RE.findall(sent)
        if len(nouns) >= 2 and len(preds) >= 1:
            subj_raw, obj_raw = nouns[0].strip(), nouns[1].strip()
            pred = canonicalize_relation(preds[0])
        else:
            # Try bracket-only or fallback split
            m = re.match(r"(.+?)\s*\[([^\]]+)\]\s*(.+)", sent)
            if not m:
                warnings.append(f"unparseable_relation:{r_idx}")
                continue
            subj_raw, pred, obj_raw = m.group(1).strip(), canonicalize_relation(m.group(2)), m.group(3).strip()

        subj_canon = canonicalize_concept(subj_raw)
        obj_canon = canonicalize_concept(obj_raw)
        subj_id = _match_node_id(subj_raw, nodes)
        if subj_id is None:
            subj_id = f"obj_{len(nodes)}_{subj_canon.replace(' ', '_')}"
            nodes.append(ObjectNode(node_id=subj_id, raw_name=subj_raw, concept=subj_canon))
        obj_id = _match_node_id(obj_raw, nodes)
        if obj_id is None:
            obj_id = f"obj_{len(nodes)}_{obj_canon.replace(' ', '_')}"
            nodes.append(ObjectNode(node_id=obj_id, raw_name=obj_raw, concept=obj_canon))

        edges.append(
            RelationTriple(
                edge_id=f"rel_{len(edges)}",
                subject_id=subj_id,
                subject_concept=subj_canon,
                predicate=pred,
                object_id=obj_id,
                object_concept=obj_canon,
                family=get_relation_family(pred),
            )
        )

    # Section 4: Locations (optional in some responses)
    if len(parts) >= 9:
        sec_pos = parts[8]
        for m in _BACON_POS_RE.finditer(sec_pos):
            name, bw, bh, x_min, y_min = m.group(1).strip(), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
            nid = _match_node_id(name, nodes)
            if nid is not None:
                box = (
                    max(0.0, min(1.0, x_min / 512.0)),
                    max(0.0, min(1.0, y_min / 512.0)),
                    max(0.0, min(1.0, (x_min + bw) / 512.0)),
                    max(0.0, min(1.0, (y_min + bh) / 512.0)),
                )
                for n in nodes:
                    if n.node_id == nid:
                        n.bbox = box
                        break

    format_valid = len(warnings) == 0 and len(nodes) > 0
    return SceneGraph(
        nodes=nodes,
        edges=edges,
        overall_description=overall,
        raw_caption=caption,
        format_valid=format_valid,
        parser_warnings=warnings,
    )


def parse_freeform_caption(
    caption: str,
    format_valid: bool = True,
    warnings: Optional[List[str]] = None,
) -> SceneGraph:
    """Deterministic lightweight parser for free-form VLM captions (LLaVA/BLIP-2/InstructBLIP/CoCa)."""
    warnings = list(warnings or [])
    text = caption.strip()
    low = text.lower()

    # Known predicates ordered longest-first to avoid partial matches
    sorted_preds = sorted(RELATION_FAMILIES.keys(), key=len, reverse=True)
    # Build regex for "<noun phrase> [is/are] <predicate> <noun phrase>"
    all_attr_words = set().union(*ATTRIBUTE_VOCAB.values())
    stop_words = {
        "a", "an", "the", "this", "that", "there", "is", "are", "was", "were",
        "with", "and", "of", "some", "several", "two", "three", "image", "photo", "picture",
    }

    nodes: List[ObjectNode] = []
    concept_to_id: Dict[str, str] = {}
    edges: List[RelationTriple] = []

    def _ensure_node(phrase: str) -> Optional[ObjectNode]:
        tokens = re.findall(r"[a-zA-Z]+", phrase.lower())
        attrs = extract_attributes_from_text(phrase)
        noun_tokens = [t for t in tokens if t not in stop_words and t not in all_attr_words]
        if not noun_tokens:
            return None
        raw = " ".join(noun_tokens[-2:]) if len(noun_tokens) >= 2 and " ".join(noun_tokens[-2:]) in ("cell phone", "traffic light", "stop sign", "dining table", "wine glass", "sports ball") else noun_tokens[-1]
        canon = canonicalize_concept(raw)
        if canon in concept_to_id:
            nid = concept_to_id[canon]
            for n in nodes:
                if n.node_id == nid:
                    for k, vs in attrs.items():
                        existing = set(n.attributes.get(k, []))
                        existing.update(vs)
                        if existing:
                            n.attributes[k] = sorted(existing)
                    return n
        nid = f"obj_{len(nodes)}_{canon.replace(' ', '_')}"
        node = ObjectNode(
            node_id=nid,
            raw_name=raw,
            concept=canon,
            description=phrase.strip(),
            attributes={k: sorted(v) for k, v in attrs.items() if v},
        )
        nodes.append(node)
        concept_to_id[canon] = nid
        return node

    sentences = [s.strip() for s in re.split(r"[.;\n]+", low) if s.strip()]
    pred_pattern = re.compile(
        r"\b(?:is|are|was|were)?\s*(" + "|".join(re.escape(p) for p in sorted_preds) + r")\b"
    )
    for sent in sentences:
        matches = list(pred_pattern.finditer(sent))
        if matches:
            spans = []
            prev_end = 0
            for m in matches:
                spans.append((sent[prev_end : m.start()].strip(), m.group(1)))
                prev_end = m.end()
            spans.append((sent[prev_end:].strip(), None))

            parsed_chunks = [(_ensure_node(chunk), pred) for chunk, pred in spans]
            for idx in range(len(parsed_chunks) - 1):
                subj_node, pred_raw = parsed_chunks[idx]
                obj_node, _ = parsed_chunks[idx + 1]
                if subj_node and obj_node and pred_raw and subj_node.node_id != obj_node.node_id:
                    pred_canon = canonicalize_relation(pred_raw)
                    edges.append(
                        RelationTriple(
                            edge_id=f"rel_{len(edges)}",
                            subject_id=subj_node.node_id,
                            subject_concept=subj_node.concept,
                            predicate=pred_canon,
                            object_id=obj_node.node_id,
                            object_concept=obj_node.concept,
                            family=get_relation_family(pred_canon),
                        )
                    )
        else:
            # Extract noun chunks split by commas / 'and' / 'with'
            for chunk in re.split(r",|\band\b|\bwith\b", sent):
                _ensure_node(chunk)

    return SceneGraph(
        nodes=nodes,
        edges=edges,
        overall_description=text,
        raw_caption=caption,
        format_valid=format_valid and len(nodes) > 0,
        parser_warnings=warnings,
    )


def parse_caption(caption: str, width: int = 512, height: int = 512) -> SceneGraph:
    """Auto-dispatch between BACON structured schema and free-form VLM captions."""
    if "%%" in caption and caption.count("%%") >= 4:
        return parse_bacon_caption(caption, width=width, height=height)
    return parse_freeform_caption(caption)
