"""Semantic taxonomy, synonym canonicalization, attribute typing, and relation families."""

import re
from typing import Dict, List, Optional, Tuple


# Canonical lemma/synonym map for common COCO/NoCaps/VG concepts
SYNONYM_MAP: Dict[str, str] = {
    "men": "man", "male": "man", "gentleman": "man", "guy": "man", "boy": "boy",
    "women": "woman", "female": "woman", "lady": "woman", "girl": "girl",
    "people": "person", "persons": "person", "human": "person", "pedestrian": "person",
    "rider": "person", "cyclist": "person", "skier": "person", "surfer": "person",
    "bikes": "bicycle", "bike": "bicycle", "cycle": "bicycle",
    "motorbike": "motorcycle", "motorcycles": "motorcycle", "scooter": "motorcycle",
    "cars": "car", "auto": "car", "automobile": "car", "sedan": "car", "suv": "car",
    "trucks": "truck", "lorry": "truck", "pickup": "truck",
    "buses": "bus", "trains": "train", "locomotive": "train",
    "airplane": "airplane", "plane": "airplane", "aeroplane": "airplane", "jet": "airplane",
    "boats": "boat", "ship": "boat", "sailboat": "boat", "kayak": "boat",
    "dogs": "dog", "puppy": "dog", "hound": "dog",
    "cats": "cat", "kitten": "cat", "feline": "cat",
    "birds": "bird", "pigeon": "pigeon", "sparrow": "sparrow", "eagle": "eagle",
    "duck": "duck", "seagull": "seagull", "owl": "owl", "flamingo": "flamingo",
    "horses": "horse", "pony": "horse", "cows": "cow", "cattle": "cow",
    "sheep": "sheep", "lamb": "sheep", "elephants": "elephant", "bears": "bear",
    "chairs": "chair", "armchair": "chair",
    "tables": "table", "desk": "table", "dining table": "table",
    "couches": "couch", "sofa": "couch",
    "bags": "bag", "handbag": "bag", "backpack": "backpack", "purse": "bag",
    "suitcases": "suitcase", "luggage": "suitcase",
    "bottles": "bottle", "cups": "cup", "mug": "cup", "glasses": "glass",
    "phones": "cell phone", "smartphone": "cell phone", "mobile": "cell phone",
    "laptops": "laptop", "computer": "laptop", "tv": "tv", "television": "tv",
    "trees": "tree", "plants": "plant", "flowers": "flower",
    "buildings": "building", "houses": "house",
    "benches": "bench", "umbrellas": "umbrella", "hats": "hat", "cap": "hat",
    "jackets": "jacket", "coat": "jacket", "shirts": "shirt", "shoes": "shoe",
}

# Grounded concept -> ordered superclass chain (most specific -> broad)
CONCEPT_HIERARCHY: Dict[str, List[str]] = {
    # People
    "man": ["person", "living thing"],
    "woman": ["person", "living thing"],
    "boy": ["child", "person", "living thing"],
    "girl": ["child", "person", "living thing"],
    "child": ["person", "living thing"],
    "person": ["living thing"],
    # Vehicles
    "bicycle": ["two-wheeled vehicle", "vehicle", "object"],
    "motorcycle": ["two-wheeled vehicle", "vehicle", "object"],
    "car": ["motor vehicle", "vehicle", "object"],
    "truck": ["motor vehicle", "vehicle", "object"],
    "bus": ["motor vehicle", "vehicle", "object"],
    "train": ["rail vehicle", "vehicle", "object"],
    "airplane": ["aircraft", "vehicle", "object"],
    "boat": ["watercraft", "vehicle", "object"],
    "skateboard": ["wheeled equipment", "sports equipment", "object"],
    "surfboard": ["water equipment", "sports equipment", "object"],
    # Animals (seen + NoCaps unseen examples)
    "dog": ["canine", "mammal", "animal"],
    "cat": ["feline", "mammal", "animal"],
    "horse": ["equine", "mammal", "animal"],
    "cow": ["bovine", "mammal", "animal"],
    "sheep": ["livestock", "mammal", "animal"],
    "elephant": ["wild mammal", "mammal", "animal"],
    "bear": ["wild mammal", "mammal", "animal"],
    "zebra": ["equine", "mammal", "animal"],
    "giraffe": ["wild mammal", "mammal", "animal"],
    "pigeon": ["bird", "animal"],
    "sparrow": ["bird", "animal"],
    "eagle": ["raptor", "bird", "animal"],
    "owl": ["bird", "animal"],
    "flamingo": ["wading bird", "bird", "animal"],
    "pelican": ["water bird", "bird", "animal"],
    "penguin": ["flightless bird", "bird", "animal"],
    "duck": ["waterfowl", "bird", "animal"],
    "seagull": ["seabird", "bird", "animal"],
    "alpaca": ["camelid", "mammal", "animal"],
    "jaguar": ["big cat", "mammal", "animal"],
    "hedgehog": ["small mammal", "animal"],
    "tortoise": ["reptile", "animal"],
    "butterfly": ["insect", "animal"],
    # Instruments / open-set objects
    "violin": ["string instrument", "musical instrument", "object"],
    "cello": ["string instrument", "musical instrument", "object"],
    "banjo": ["string instrument", "musical instrument", "object"],
    "accordion": ["musical instrument", "object"],
    "saxophone": ["wind instrument", "musical instrument", "object"],
    "flute": ["wind instrument", "musical instrument", "object"],
    "harmonica": ["musical instrument", "object"],
    # Furniture & indoor
    "chair": ["seat", "furniture", "object"],
    "couch": ["seat", "furniture", "object"],
    "bench": ["seat", "furniture", "object"],
    "table": ["furniture", "object"],
    "bed": ["furniture", "object"],
    # Containers / food / gear
    "bottle": ["container", "object"],
    "cup": ["drinkware", "container", "object"],
    "bowl": ["dishware", "container", "object"],
    "backpack": ["bag", "container", "object"],
    "suitcase": ["luggage", "bag", "object"],
    "bag": ["container", "object"],
    "umbrella": ["accessory", "object"],
    "helmet": ["headgear", "clothing", "object"],
    "hat": ["headgear", "clothing", "object"],
    "jacket": ["outerwear", "clothing", "object"],
    "shirt": ["top", "clothing", "object"],
    "shoe": ["footwear", "clothing", "object"],
    "cell phone": ["electronic device", "device", "object"],
    "laptop": ["electronic device", "device", "object"],
    "camera": ["electronic device", "device", "object"],
    "tv": ["display", "electronic device", "object"],
    # Outdoors
    "tree": ["plant", "natural object"],
    "flower": ["plant", "natural object"],
    "plant": ["natural object"],
    "building": ["structure", "man-made structure"],
    "house": ["building", "structure"],
    "sign": ["street fixture", "object"],
    "traffic light": ["street fixture", "object"],
}

# COCO 80 seen categories (canonicalized) for strict seen/unseen split verification
COCO_SEEN_CATEGORIES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "bag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush", "man", "woman", "boy", "girl", "child",
}

# Multi-type attribute vocabulary
ATTRIBUTE_VOCAB: Dict[str, set] = {
    "color": {
        "red", "blue", "green", "yellow", "black", "white", "gray", "grey", "brown",
        "orange", "pink", "purple", "violet", "gold", "golden", "silver", "beige",
        "tan", "maroon", "navy", "teal", "cyan", "cream", "dark", "light", "bright",
    },
    "material": {
        "wooden", "wood", "metal", "metallic", "plastic", "glass", "leather", "fabric",
        "cloth", "cotton", "denim", "wool", "stone", "brick", "concrete", "paper",
        "rubber", "ceramic", "steel", "iron", "fur", "feathered",
    },
    "size": {
        "small", "tiny", "little", "large", "big", "huge", "tall", "short", "long",
        "wide", "narrow", "thin", "thick", "massive", "miniature", "compact",
    },
    "state": {
        "open", "closed", "broken", "old", "new", "clean", "dirty", "wet", "dry",
        "empty", "full", "lit", "unlit", "parked", "folded", "crowded", "calm",
    },
    "pose": {
        "standing", "sitting", "seated", "lying", "kneeling", "crouching", "leaning",
        "upright", "bent", "facing", "turned",
    },
    "action": {
        "running", "walking", "jumping", "riding", "driving", "eating", "drinking",
        "playing", "holding", "carrying", "pushing", "pulling", "reading", "looking",
        "smiling", "flying", "swimming", "sleeping", "talking", "wearing",
    },
}

# Relation normalization & family taxonomy
RELATION_FAMILIES: Dict[str, str] = {
    # Spatial
    "left of": "spatial", "to the left of": "spatial", "right of": "spatial",
    "to the right of": "spatial", "above": "spatial", "over": "spatial",
    "below": "spatial", "under": "spatial", "underneath": "spatial",
    "behind": "spatial", "in front of": "spatial", "beside": "spatial",
    "next to": "spatial", "near": "spatial", "around": "spatial",
    "between": "spatial", "inside": "spatial", "in": "spatial", "on": "spatial",
    # Interaction
    "holding": "interaction", "carrying": "interaction", "riding": "interaction",
    "driving": "interaction", "pushing": "interaction", "pulling": "interaction",
    "using": "interaction", "playing": "interaction", "eating": "interaction",
    "drinking": "interaction", "wearing": "interaction", "catching": "interaction",
    "throwing": "interaction", "petting": "interaction", "interacting with": "interaction",
    # Contact
    "touching": "contact", "sitting on": "contact", "standing on": "contact",
    "lying on": "contact", "leaning against": "contact", "resting on": "contact",
    "attached to": "contact", "in contact with": "contact",
    # Action
    "running with": "action", "walking with": "action", "chasing": "action",
    "following": "action", "jumping over": "action", "playing with": "action",
    # Directional
    "looking at": "directional", "facing": "directional", "pointing at": "directional",
    "moving toward": "directional", "walking toward": "directional", "oriented toward": "directional",
}

RELATION_SYNONYMS: Dict[str, str] = {
    "is riding": "riding", "rides": "riding",
    "is holding": "holding", "holds": "holding",
    "is carrying": "carrying", "carries": "carrying",
    "is wearing": "wearing", "wears": "wearing",
    "is sitting on": "sitting on", "sits on": "sitting on", "seated on": "sitting on",
    "is standing on": "standing on", "stands on": "standing on",
    "is standing next to": "next to", "standing near": "near",
    "is next to": "next to", "close to": "near", "is beside": "beside",
    "is behind": "behind", "is in front of": "in front of",
    "is to the left of": "left of", "to the left of": "left of",
    "is to the right of": "right of", "to the right of": "right of",
    "is looking at": "looking at", "looks at": "looking at", "watching": "looking at",
    "is pushing": "pushing", "pushes": "pushing",
    "is eating": "eating", "eats": "eating",
    "is playing with": "playing with", "plays with": "playing with",
    "is on": "on", "on top of": "on", "atop": "on",
    "is in": "in", "inside of": "inside",
}

RELATION_OPPOSITES: Dict[str, str] = {
    "left of": "right of",
    "right of": "left of",
    "above": "below",
    "below": "above",
    "over": "under",
    "under": "over",
    "in front of": "behind",
    "behind": "in front of",
}

RELATION_GENERALIZATION: Dict[str, str] = {
    "riding": "interacting with",
    "driving": "interacting with",
    "pushing": "interacting with",
    "pulling": "interacting with",
    "holding": "interacting with",
    "carrying": "interacting with",
    "playing with": "interacting with",
    "eating": "interacting with",
    "drinking": "interacting with",
    "sitting on": "in contact with",
    "standing on": "in contact with",
    "lying on": "in contact with",
    "leaning against": "in contact with",
    "touching": "in contact with",
    "left of": "near",
    "right of": "near",
    "above": "near",
    "below": "near",
    "behind": "near",
    "in front of": "near",
    "beside": "near",
    "next to": "near",
    "looking at": "oriented toward",
    "facing": "oriented toward",
    "moving toward": "oriented toward",
}


def canonicalize_concept(label: str) -> str:
    """Normalize an object label (strip index suffixes, lowercase, map synonyms)."""
    s = label.strip().lower()
    s = re.sub(r"^(a|an|the)\s+", "", s)
    s = re.sub(r"\d+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    if s in SYNONYM_MAP:
        return SYNONYM_MAP[s]
    if s.endswith("s") and len(s) > 3 and s[:-1] in CONCEPT_HIERARCHY:
        return s[:-1]
    return s


def get_superclass(label: str, level: int = 0) -> str:
    """Return grounded superclass for open-set Generalize decision."""
    canon = canonicalize_concept(label)
    chain = CONCEPT_HIERARCHY.get(canon)
    if chain:
        return chain[min(level, len(chain) - 1)]
    return "object"


def is_superclass_of(candidate_super: str, specific: str) -> bool:
    """True if candidate_super is an ancestor of specific in CONCEPT_HIERARCHY."""
    c_sup = canonicalize_concept(candidate_super)
    c_spec = canonicalize_concept(specific)
    if c_sup == c_spec:
        return True
    chain = CONCEPT_HIERARCHY.get(c_spec, [])
    return c_sup in chain


def is_seen_category(label: str) -> bool:
    return canonicalize_concept(label) in COCO_SEEN_CATEGORIES


def classify_attribute(word: str) -> str:
    w = word.strip().lower()
    for attr_type, vocab in ATTRIBUTE_VOCAB.items():
        if w in vocab:
            return attr_type
    return "other"


def extract_attributes_from_text(text: str) -> Dict[str, set]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    out: Dict[str, set] = {k: set() for k in ATTRIBUTE_VOCAB}
    for tok in tokens:
        t = classify_attribute(tok)
        if t != "other":
            out[t].add(tok)
    return out


def canonicalize_relation(pred: str) -> str:
    p = re.sub(r"\s+", " ", pred.strip().lower())
    return RELATION_SYNONYMS.get(p, p)


def get_relation_family(pred: str) -> str:
    p = canonicalize_relation(pred)
    return RELATION_FAMILIES.get(p, "other")


def generalize_relation(pred: str) -> str:
    p = canonicalize_relation(pred)
    return RELATION_GENERALIZATION.get(p, "related to")


def relation_compatible_with_superclass(pred: str, subj_state: str, obj_state: str) -> float:
    """Compatibility score in [0, 1] for keeping relation under generalized/rejected endpoints."""
    if subj_state == "Reject" or obj_state == "Reject":
        return 0.0
    fam = get_relation_family(pred)
    if subj_state == "Preserve" and obj_state == "Preserve":
        return 1.0
    # Spatial & contact relations often remain valid when an endpoint is generalized (e.g. bicycle -> vehicle)
    if fam in ("spatial", "contact"):
        return 0.85
    if fam in ("interaction", "action", "directional"):
        return 0.65 if (subj_state == "Preserve" or obj_state == "Preserve") else 0.40
    return 0.50
