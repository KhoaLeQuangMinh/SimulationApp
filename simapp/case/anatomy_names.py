"""Standard structure names (TotalSegmentator's) and how case preparation groups them.

A loader for another dataset maps its own label names onto these. Derived structures that no segmentation provides
are written with an "@" prefix: "@wall" (abdominal and chest wall), "@diaphragm".
"""
from __future__ import annotations

LUNGS = ["lung_lower_lobe_left", "lung_lower_lobe_right", "lung_middle_lobe_right", "lung_upper_lobe_left",
         "lung_upper_lobe_right"]
THORAX = LUNGS + ["heart"]

# Everything that is an organ or vessel inside the trunk (not wall)
ORGANS = ["liver", "spleen", "stomach", "small_bowel", "colon", "duodenum", "pancreas", "kidney_left", "kidney_right",
          "gallbladder", "adrenal_gland_left", "adrenal_gland_right", "urinary_bladder", "prostate", "esophagus",
          "heart", "aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein", "iliac_artery_left",
          "iliac_artery_right", "iliac_vena_left", "iliac_vena_right", *LUNGS, "trachea", "spinal_cord",
          "kidney_cyst_left", "kidney_cyst_right", "pulmonary_vein", "atrial_appendage_left", "superior_vena_cava"]

RIBS = [f"rib_{s}_{i}" for s in ("left", "right") for i in range(1, 13)]
VERTEBRAE = [f"vertebrae_{v}" for v in ["C7", *(f"T{i}" for i in range(1, 13)), *(f"L{i}" for i in range(1, 6)), "S1"]]
WALL_MUSCLES = ["autochthon_left", "autochthon_right", "iliopsoas_left", "iliopsoas_right", "gluteus_maximus_left",
                "gluteus_maximus_right", "gluteus_medius_left", "gluteus_medius_right", "gluteus_minimus_left",
                "gluteus_minimus_right"]
WALL_BONES = RIBS + ["sternum", "costal_cartilages", "sacrum", "hip_left", "hip_right", "scapula_left",
                     "scapula_right", "clavicula_left", "clavicula_right"] + VERTEBRAE
WALL_STRUCTURES = WALL_BONES + WALL_MUSCLES            # always part of the wall, never of the cavity

# Display groups: name -> (masks, colour, opacity, max triangles)
DISPLAY_GROUPS = {
    "inferior vena cava": (["inferior_vena_cava"], "#3d5a9e", 1.0, 6000),
    "portal + splenic vein": (["portal_vein_and_splenic_vein"], "#7b5ea7", 1.0, 6000),
    "aorta": (["aorta"], "#c0392b", 1.0, 6000),
    "gallbladder": (["gallbladder"], "#5c8a3a", 1.0, 3000),
    "stomach": (["stomach"], "#d9a066", 0.85, 8000),
    "duodenum": (["duodenum"], "#e0b97a", 0.85, 4000),
    "pancreas": (["pancreas"], "#e8c95a", 0.85, 4000),
    "spleen": (["spleen"], "#8e3b5e", 0.9, 4000),
    "kidneys": (["kidney_left", "kidney_right"], "#9c4a3a", 0.9, 6000),
    "colon": (["colon"], "#c98f6b", 0.6, 12000),
    "small bowel": (["small_bowel"], "#e3a98c", 0.45, 12000),
    "heart": (["heart"], "#a33b3b", 0.5, 6000),
    "lungs": (LUNGS, "#9fb8c9", 0.25, 12000),
    "ribs + sternum": (RIBS + ["sternum", "costal_cartilages"], "#d8d2c4", 1.0, 20000),
    "spine + pelvis": ([f"vertebrae_{v}" for v in ["T7", "T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5",
                                                    "S1"]] + ["sacrum", "hip_left", "hip_right"], "#cfc8b8", 1.0,
                       16000),
}
LIVER_COLOUR = "#b5533c"
WALL_COLOUR, SKIN_COLOUR, DIAPHRAGM_COLOUR = "#b5726a", "#d9b8a0", "#5b9bc4"

# What each liver surface point touches: (label, structures, reach in mm). Order is priority: the first within reach
# wins. The diaphragm sheet is its centre line, ~3 mm above the liver, so it gets a little more reach.
CONTACTS = [
    ("bare area (IVC)", ["inferior_vena_cava"], 5.0),
    ("hilum (portal vein)", ["portal_vein_and_splenic_vein"], 5.0),
    ("diaphragm", ["@diaphragm"], 7.0),
    ("body wall (front / side)", ["@wall"], 5.0),
    ("gallbladder bed", ["gallbladder"], 4.0),
    ("stomach", ["stomach"], 4.0),
    ("duodenum / pancreas", ["duodenum", "pancreas"], 4.0),
    ("right kidney / adrenal", ["kidney_right", "adrenal_gland_right"], 4.0),
    ("colon", ["colon"], 4.0),
]
FREE_SURFACE = "free surface"
CONTACT_NAMES = tuple(c[0] for c in CONTACTS) + (FREE_SURFACE,)

# The liver may occupy: itself, the gallbladder (it moves with it) and the abdominal cavity minus these obstacles
NOT_OBSTACLES = {"liver", "gallbladder"}
OBSTACLES = sorted({n for masks, *_ in DISPLAY_GROUPS.values() for n in masks} - NOT_OBSTACLES
                   | {"adrenal_gland_right", "adrenal_gland_left", "esophagus", "urinary_bladder"})

# The surrounding contents the gas can displace exclude these (they stay in place)
FIXED_IN_PLACE = ["liver", "gallbladder", "kidney_left", "kidney_right", "adrenal_gland_left", "adrenal_gland_right",
                  "aorta", "inferior_vena_cava", "portal_vein_and_splenic_vein", "pancreas", "duodenum", "esophagus"]

# Neighbours that can be made soft (support regions of kind SOFT_CONTACT): region name -> structures
SOFT_NEIGHBOURS = {"stomach": ["stomach"], "kidney_fat": ["kidney_right", "adrenal_gland_right"]}
