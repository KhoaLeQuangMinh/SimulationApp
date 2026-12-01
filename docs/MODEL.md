# SimulationApp: the physical model

Every assumption the simulation makes, its value and where the value comes from. The code's `Parameter` declarations
are the only place values are set (docs/PLAN.md, section 2); this document explains them. When a value changes in the
code, it changes here too.

Units: values are stored in SI units (m, Pa, N/m, kg/m³, s). The window shows mm, kPa, ml and degrees.

---

## 1. The patient and the frames

- **Patient frame:** x toward the patient's right, y toward the front, z toward the head. All data and physics use it,
  in metres, centred on the liver.
- **The CT is already the supine, loaded state.** The patient was scanned lying on their back, so gravity had already
  settled the liver. Applying gravity again counts it twice. The supine run is therefore a check (it should barely
  move), and every other scenario is reported as its difference from the supine run of the same model.

## 2. The liver

| Property | Value | Source |
|---|---|---|
| Model | Tetrahedral finite elements, corotational (large rotations, linear material) | SOFA TetrahedronFEMForceField |
| Young's modulus | 5 kPa (range 1–20) | In-vivo liver is roughly 2–10 kPa (elastography). Human cadaver indentation gives ~2.5 kPa (effective modulus at 1 mm). |
| Poisson ratio | 0.45 (range 0.30–0.49) | Common in liver models (0.45–0.49); nearly incompressible |
| Density | 1060 kg/m³ | Liver tissue |
| Mesh | 8 mm elements (Final), ~15 mm (Interactive) | Final: 18,437 tetrahedra for case s0050 |

## 3. Patient position (gravity)

Gravity in the patient frame for a head-up angle θ and a left-side-down angle φ:
g = 9.81 · (−cos θ sin φ, −cos θ cos φ, −sin θ). Supine is (0, −9.81, 0), straight to the back.
Typical surgical position: head-up 20°, left-down 10°.

## 4. Contact with neighbours

- Frictionless contact between points on the liver surface and the boundary of the space the liver may occupy. That
  space is the abdominal cavity minus every other organ, the abdominal wall and the diaphragm, all held still.
- **Contact points:** 3,000 at Final, spread evenly (surface vertices, then triangle centres beyond that); ~300 at Interactive, weighted toward contact areas. No point is
  placed on a fixed node, because its contact constraint would have zero compliance and the solver would divide by
  zero.
- **Known limit:** sparse points let the surface between them slip into neighbours ("leak"). With 800 points and no
  surrounding support, 8.6 % of the surface leaked by more than 3 mm.
- **Known limit: point contact doesn't converge.** In surgery stage 1, doubling the contact points keeps changing the
  result instead of settling (M3 convergence check, `runs/convergence-*.json`):

  | Contact points | Mean movement from the CT | Rigid leak | Change from the row above (mean / p95) |
  |---|---|---|---|
  | 1,500 | 7.96 mm | 1.97 % | |
  | 3,000 | 7.17 mm | 1.17 % | 1.12 / 2.72 mm |
  | 6,000 | 5.94 mm | 0.73 % | 1.35 / 3.42 mm |

  Accepted as approximate (decision in M3): Final uses 3,000 points, and contact-dominated scenarios carry an
  uncertainty of about **±1.5 mm mean and ±3.5 mm p95** from contact discretisation alone. The supine check isn't
  affected (0.13 mm p95 between 1,500 and 3,000), and the mesh is converged (6 mm vs 8 mm elements: ≤ 0.93 mm p95).
  This is smaller than the model's physical uncertainties (the gas volume alone changes the surgical result from 3.6
  to 6.3 mm mean between 0.75 and 3 L, and the diaphragm shift of section 8 is not modelled). A contact method that covers the surface between points (a
  distance field of the allowed space, or triangle-based collision) is on the roadmap.

## 5. Support from the surrounding contents

- The mobile abdominal contents (bowel, stomach, fat) are treated as a fluid. Their density comes from the CT:
  ρ = 1000 + HU kg/m³, with HU clipped to [−1000, 100], averaged over the mobile contents (969 kg/m³ for s0050).
- They push on the liver surface with hydrostatic pressure p = ρ g (h_top − h). The area-mean pressure is removed: a
  uniform pressure on a closed surface has no net force and would only compress the liver.
- **Effect:** inside the contents the liver carries (1060 − 969) / 1060 ≈ 9 % of its weight. Without this, it sinks
  into the "free" space, which on CT is 57 % fat and 40 % soft tissue, not empty.

## 6. CO2 pneumoperitoneum

- The gas collects at the top of the abdomen (against gravity) and displaces the mobile contents. The gas level is the
  height above which the chosen volume of mobile contents lies. Liver surface above the level loses the contents'
  support.
- **Gas volume:** 1.5 L inside the original abdominal space (sensitivity 0.75–3 L). This is an assumption: the rest of
  the insufflated gas sits in the space made by the lifted wall, which is not simulated.
- The gas pressure itself (12–15 mmHg) acts all over and has no net effect on the liver.
- **Entry port:** the umbilicus, the front midline at the L3/L4 level.

## 7. Support regions (what holds the liver)

Four kinds of region: fixed, spring (both ways), ligament (pull-only), soft contact (press-only). Springs pull nodes
back toward their CT position. SOFA is unstable with per-node stiffness, so each region uses one stiffness, and
pull-only / press-only behaviour switches the region's node list each step.

**No human measurements of liver ligament stiffness exist.** Published models estimate it per patient (Nikolaev &
Cotin, IJCARS 2020; Plantefève et al., Ann Biomed Eng 2016). The values below are order-of-magnitude estimates from the
tissue each attachment is made of, and are meant to be varied. In our runs, scaling all of them by ⅓ or 3 changed the
surgical result by under 1 mm on average.

| Region | Kind | Value | Derivation |
|---|---|---|---|
| IVC + hepatic veins | Spring | 5000 N/m total; the top 25 mm (where the hepatic veins join) weighted ×3 | Three short, wide veins: ~E·A/L with E ~1 MPa (vein wall; swine vena cava 2–10 MPa at high strain), A ~20 mm², L ~10 mm, gives ~2000 N/m each |
| Bare area | Spring, per area | 2.5 kPa over a 1.5 mm layer | Loose connective tissue fusing liver to diaphragm, taken as fat-like |
| Right / left triangular | Ligament | 450 N/m each | Peritoneal double fold ~30 mm wide, ~20 mm long; membrane stiffness from the liver capsule's low-strain tensile response (capsule fails at 0.3 N/mm per width, ~47 % strain) |
| Hepatoduodenal | Ligament | 500 N/m | Estimate; carries the portal vein, hepatic artery and bile duct; never cut in resection |
| Stomach | Soft contact | 1.25 kPa over 50 mm | Human cadaver indentation: stomach ~1.25 kPa effective modulus |
| Kidney fat | Soft contact | 2.5 kPa over 15 mm | In-vivo MRE of fat: shear modulus ~0.75–0.92 kPa, so E ≈ 3G ≈ 2.5 kPa |

**Surgical stages:**
- Stage 1: everything on (falciform cut, as early in most resections).
- Stage 2: left triangular cut (left lateral mobilisation).
- Stage 3: right triangular and bare area cut (right liver mobilisation).

**Known limit:** at the kidney the liver goes through the fat and up to ~6 mm into the kidney itself. The fat
thickness should come from the patient's CT.

## 8. Known gaps against reality

| Gap | Evidence | Effect |
|---|---|---|
| Diaphragm and abdominal wall don't move | In humans the liver moved 45 mm toward the head on average (range 12–78) relative to the spine between the pre-op CT and laparoscopy at 12 mmHg, and lost 12 % of its volume (Surg Endosc 2025, PMC12881121). Causes: breathing phase, muscle relaxation, position, gas pressure. | Whole-liver shift not reproduced |
| Neighbours are rigid (except stomach and kidney fat) | – | All deformation goes into the liver |
| Tilt alone barely moves the liver | The whole bowel pack and the diaphragm shift with tilt in reality | Tilt without CO2 is underestimated |
| Single liver stiffness | Cirrhosis and steatosis change it | No disease variation yet |
| Point contact doesn't converge | Section 4: stage 1 changes by 1.1–1.4 mm mean per doubling of contact points | ±1.5 mm mean, ±3.5 mm p95 in contact-dominated scenarios |

**For comparison:**
- Laparoscopic anterior surface deformation measured in 25 patients: 7.7–12.6 mm at 14 mmHg (Heiselman et al., J Med
  Imaging 2018).
- Liver position change from native state to pneumoperitoneum in pigs: 14.6 ± 0.9 mm (Surg Endosc 2023,
  PMC10881715).
- Our surgical stage 1, relative to supine: 6.4 mm mean, 15.7 mm p95, 18.6 mm max (3,000 contact points; 7.6, 17.2 and 21.0 mm at 1,500).
