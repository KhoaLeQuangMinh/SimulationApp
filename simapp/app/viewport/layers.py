"""What the 3D view shows and how: layer groups, default visibility, and which layers the cut-away opens.

Layer names are the PreparedCase.anatomy names, plus "liver" and "bed". Pure data, no Qt or VTK.
"""
from __future__ import annotations

# Panel groups, in display order; a name the case lacks is skipped, and an anatomy name not listed goes to "Other"
GROUPS: dict[str, tuple[str, ...]] = {
    "Liver": ("liver", "gallbladder"),
    "Vessels": ("inferior vena cava", "portal + splenic vein", "aorta"),
    "Organs": ("stomach", "duodenum", "pancreas", "spleen", "kidneys", "colon", "small bowel", "heart", "lungs"),
    "Body": ("diaphragm", "body wall (muscle)", "ribs + sternum", "spine + pelvis", "skin"),
    "Room": ("bed",),
}

# Hidden when a case opens: they block the view of the liver
HIDDEN_BY_DEFAULT = frozenset({"small bowel", "heart"})

# The front of the body: the cut-away removes the parts of these in front of the cut
OPENED_BY_CUTAWAY = frozenset({"skin", "body wall (muscle)", "ribs + sternum"})

BED_COLOUR = "#9aa4ad"
BED_WIDTH, BED_LENGTH, BED_THICKNESS = 0.70, 2.20, 0.02     # m, as in the Blender scene


def grouped(names: list[str]) -> dict[str, list[str]]:
    """The case's layer names, by panel group."""
    present, out = set(names), {}
    listed = {n for g in GROUPS.values() for n in g}
    for group, members in GROUPS.items():
        found = [n for n in members if n in present]
        if found:
            out[group] = found
    other = sorted(present - listed)
    if other:
        out["Other"] = other
    return out


def visible_by_default(name: str) -> bool:
    return name not in HIDDEN_BY_DEFAULT
