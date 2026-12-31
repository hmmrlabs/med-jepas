# E12 Architecture Proposal: PhysJEPA — A Phantom-Aware Factorized Clinical World Model

**Status:** Design RFC grounded in empirical failure modes from E6–E10 (2026-12-31)

---

## 1. The Four Empirical Weaknesses We Directly Measured (E6–E10)

Every architectural decision below targets a specific, measured failure mode from our own Spark runs:

| Observed Weakness | Empirical Evidence on Spark | Why Standard JEPAs Fail Here |
| :--- | :--- | :--- |
| **1. Domain-specialized occlusion brittleness** | `EchoJEPA-ViT-L` beats `V-JEPA 2` on clean echo (`5.29` vs `5.82`), yet **loses** under Blender acoustic shadows (`7.02` vs `6.65` / `6.36`, `+1.73 MAE` drop). | Pretraining on clean hospital cart-echo teaches high-precision cardiac texture shortcuts that break when rib shadows or air gaps delete 25–40% of the fan. |
| **2. Synthetic-to-real appearance collapse** | `echo_phantom_augment` (`8ceffcdb`): frozen `EchoJEPA` scores **`79.5 MAE`** when trained on pure synthetic phantoms (`synth_only`), vs `5.29` on real echo. | Standard JEPA entangles **domain appearance** (speckle texture, probe gain, CG vs real mucosa) with **3D physical dynamics** (chamber contraction, vessel depth, tool motion) in the same latent vector. |
| **3. Untouched pooling-head drift ("Confused Editor")** | E7/E8: unfreezing the last 8 blocks shifted patch tokens without losing information (`R² = 0.91–0.94`), yet Herlev `pooled` dropped `-0.10` to `-0.20` when read through the frozen pooling head. | Attentive/CLS pooling heads overfit to the pretraining token coordinate frame and break under domain or fine-tuning shifts. |
| **4. Trivial spatial masking & unseen occluders** | E8 `self_sigreg` drove predictor loss to `0.01` with zero downstream gain; E6 showed block-masking I-JEPA drops faint signals (`0.56`) while two-view LeJEPA keeps them (`0.90`). | Masking static neighboring patches can be solved by local texture interpolation rather than learning causal 3D structure or occlusion persistence. |

---

## 2. Core Novel Idea: **PhysJEPA** (Factorized Physics + Appearance + Occlusion-Memory JEPA)

To learn jointly from **real clinical video** (`EchoNet-Dynamic`, `EchoNet-LVH`, `Open-POCUS`) AND **procedural Blender phantoms** (`surgical-blender/sb_v3`, `blender-us-aug`, ultrasound heart phantoms) without synthetic-domain collapse, we explicitly **factorize** the latent space into two orthogonal subspaces plus a **causal occlusion-memory predictor**:

```
Input Video Clip X (Real Clinical OR Blender Phantom)
        │
        ▼
  Shared Spatio-Temporal Backbone (ViT + Residual Temporal Blocks)
        │
        ├──► z_phys  (Physics / Geometry / Kinematics subspace, dim D_p)
        │      • Domain-invariant (real & phantom share the SAME physical coordinates)
        │      • Trained with:
        │         (a) Temporal dynamics prediction (diastole <-> systole, tool/camera Δpose)
        │         (b) Paired occlusion invariance: z_phys(Blender-occluded) == z_phys(clean)
        │         (c) Phantom physical supervision when available (exact 3D depth, 3D target pose,
        │             known LVEF / volume curve) ONLY on z_phys!
        │         (d) SIGReg isotropic variance/covariance guard (prevents collapse)
        │
        └──► z_app   (Appearance / Device / Texture nuisance subspace, dim D_a)
               • Absorbs probe vendor, gain, speckle noise, CG vs real mucosa, smoke/glare
               • Trained with orthogonal projection penalty:  || Cov(z_phys, z_app) ||_F^2 -> 0
               • Auxiliary pixel / appearance reconstruction (from z_phys + z_app) lives HERE,
                 so pixel texture never pollutes z_phys!
```

### Why This Directly Solves All Four Weaknesses

1. **Solves Synthetic-to-Real Collapse (`79.5 MAE` → shared physical manifold):**
   * When training on a **mixed batch of real EchoNet/POCUS clips + Blender phantom clips**, `z_app` absorbs the difference between real speckle and Blender rendering, while `z_phys` is forced by **cross-domain orthogonality + shared temporal dynamics + paired occlusion invariance** to encode *only* domain-invariant kinematics (ventricular contraction, depth, 3D occlusion persistence).
   * Downstream clinical probes (LVEF, wall thickness, SERV-CT depth) read **strictly from `meanpool(z_phys)`** — never `z_app`, never an untouched pooling head.

2. **Solves Occlusion Brittleness (`EchoJEPA +1.73 MAE` drop):**
   * **Asymmetric Occlusion-Consistent Target:** During pretraining, the context encoder sees **physically ray-cast Blender occlusions** (acoustic shadow cones, probe-lift dropouts, surgical smoke, sweeping instruments) while the EMA target encoder sees the **unoccluded clean clip**.
   * **Persistent Occlusion Memory (`M_t`):** A lightweight recurrent/cross-attention latent state carries `z_phys` across frames (`t-k → t`) conditioned on camera/probe motion (`Δpose` in endoscopy, cardiac phase `Δt` in echo), so when a rib shadow or tool hides the target at frame `t`, `z_phys` predicts the hidden anatomy from temporal continuity rather than hallucinating from the occluder pixels.

3. **Solves Trivial Masking (E8 `0.01` loss) & Confused Editor (E7):**
   * Replaces static patch interpolation with **hard physical prediction**: (i) long-horizon spatio-temporal tubes (`4–8` frames across systolic/diastolic extrema) + (ii) **real physical occluders** (Blender shadows/smoke/tools) that cannot be interpolated from 1-pixel borders.
   * All evaluation probes use **parameter-free `meanpool(z_phys)`** (or a freshly trained temporal readout on `z_phys`), permanently eliminating untouched pooling-head drift.

---

## 3. Concrete Ablation Roadmap (After #1 `E10a` and #2 `E10b` Land)

1. **Baseline Picture (Running Now):**
   * `#1 (E10a)`: `EchoJEPA-ViT-L` & `V-JEPA 2 ViT-L` adapted with `blender-us-aug/v1` vs `cutout` control.
   * `#2 (E10b)`: `sb_v3 → SERV-CT` zero-shot 3D depth & occlusion transfer.
2. **E12a — Orthogonal `z_phys ⊕ z_app` Factorization Test:**
   * Train `PhysJEPA` jointly on `EchoNet-Dynamic` + `EchoNet-LVH` + `blender-us-aug` + synthetic echo phantoms.
   * **Falsifiable test:** Does `z_phys` allow **zero-shot or 1%-label phantom-to-real transfer** (slashing the `79.5 MAE` synthetic-only gap dramatically) *and* beat unfactorized E10a on **both** clean and Blender-shadowed `EchoNet-Dynamic` + held-out `Pediatric` + `Open-POCUS`?
3. **E12b — Unified Multi-Modality Physical World Model (Ultrasound + Endoscopy):**
   * Test whether a single `z_phys` occlusion-memory backbone trained jointly on **ultrasound occlusion** (`EchoNet` + `blender-us-aug`) and **endoscopic occlusion** (`sb_v3`) exhibits positive cross-modality transfer on **held-out `SERV-CT`** and **`Open-POCUS`**.
