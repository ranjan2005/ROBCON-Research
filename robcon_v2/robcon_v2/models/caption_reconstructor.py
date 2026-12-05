"""Module 4: Evidence-Grounded Structured & Natural-Language Caption Reconstructor."""

from typing import List
from ..graph.schema import ObjectNode, SceneGraph


class EvidenceGroundedReconstructor:
    """Renders reconstructed SceneGraph (Z*, A*, R*) into BACON-structured and fluent text."""

    @staticmethod
    def to_bacon_caption(graph: SceneGraph) -> str:
        """Render reconstructed graph into BACON's %% ... && ... schema."""
        obj_lines: List[str] = []
        for idx, n in enumerate(graph.nodes, start=1):
            tag = f"<{n.concept}>"
            colors = ", ".join(n.attributes.get("color", [])) or "unspecified"
            other_attrs = []
            for k, vals in n.attributes.items():
                if k != "color" and vals:
                    other_attrs.extend(vals)
            desc = " ".join(other_attrs) + f" {n.concept}" if other_attrs else n.concept
            cat = n.category_living if n.category_living != "unknown" else "object"
            layer = n.location_layer if n.location_layer != "unknown" else "foreground"
            obj_lines.append(f"{tag} ({cat}; {layer}; {desc.strip()}.; color: {colors}.)")

        rel_lines: List[str] = []
        for e in graph.edges:
            rel_lines.append(f"<{e.subject_concept}> [{e.predicate}] <{e.object_concept}>.")

        pos_lines: List[str] = []
        for n in graph.nodes:
            if n.bbox is not None:
                x1, y1, x2, y2 = n.bbox
                w_px = max(1, int(round((x2 - x1) * 512)))
                h_px = max(1, int(round((y2 - y1) * 512)))
                x_px = int(round(x1 * 512))
                y_px = int(round(y1 * 512))
                pos_lines.append(f"* {n.concept} (width: {w_px}px; height: {h_px}px; x: {x_px}px; y: {y_px}px)")

        summary = EvidenceGroundedReconstructor.to_natural_caption(graph)
        obj_block = " ".join(obj_lines) if obj_lines else "<scene> (inanimate; foreground; visual scene.; color: unspecified.)"
        rel_block = " ".join(rel_lines) if rel_lines else ""
        pos_block = "\n".join(pos_lines)

        return (
            "%%Overall description%%\n"
            f"&&Style&&\nphotograph\n"
            f"&&Theme&&\n{summary}\n"
            f"&&Background&&\n{summary}\n"
            f"&&Foreground&&\n{summary}\n"
            "%%Object list%%\n"
            f"{obj_block}\n"
            "%%Relationships%%\n"
            f"{rel_block}\n"
            "%%Locations%%\n"
            f"{pos_block}"
        ).strip()

    @staticmethod
    def to_natural_caption(graph: SceneGraph) -> str:
        """Render grounded natural-language caption strictly from reconstructed nodes/attributes/edges."""
        if not graph.nodes:
            return "A scene with ambiguous visual content."

        def _describe_node(n: ObjectNode) -> str:
            mods: List[str] = []
            for key in ("size", "color", "material", "state", "pose"):
                mods.extend(n.attributes.get(key, [])[:1])
            phrase = " ".join(mods + [n.concept])
            article = "an" if phrase[0].lower() in "aeiou" else "a"
            return f"{article} {phrase}"

        node_by_id = graph.node_map()
        used_in_rel = set()
        clauses: List[str] = []
        for e in graph.edges:
            sn = node_by_id.get(e.subject_id)
            on = node_by_id.get(e.object_id)
            if sn and on:
                clauses.append(f"{_describe_node(sn)} is {e.predicate} {_describe_node(on)}")
                used_in_rel.add(sn.node_id)
                used_in_rel.add(on.node_id)

        standalone = [_describe_node(n) for n in graph.nodes if n.node_id not in used_in_rel]
        if clauses and standalone:
            text = "; ".join(clauses) + ", alongside " + ", ".join(standalone)
        elif clauses:
            text = "; ".join(clauses)
        else:
            text = "A scene showing " + ", ".join(standalone)

        text = text.strip()
        if text:
            text = text[0].upper() + text[1:]
        if not text.endswith("."):
            text += "."
        return text
