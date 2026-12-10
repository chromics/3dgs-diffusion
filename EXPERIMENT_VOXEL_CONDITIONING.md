# Experiment: VAD-inspired voxel conditioning

Date: 2026-12-10, Asia/Shanghai. Branch: `vad-gs/voxel-conditioning`.
Imported baseline: `17b8f99fcef4497016dd7f5f2be38981eb08e2df`.
Implementation and this experiment record are versioned together in the containing commit.

**Status:** CPU reference and condition adapter implemented; four synthetic CPU tests pass. Real-scene exporter integration, zero-shot inference and benchmark training have not run. Processed scene inputs are pending. Training is deferred at the user's request until the data arrives. No result below is an improvement claim.

## Research question

Does observation-qualified static voxel projection provide more useful LiDAR depth support to the existing four-input Difix teacher than its original sparse point-splat conditions, and does any resulting benefit carry through to ENet's final edited 3D scene?

The proposed mechanism is increased support around measured static surfaces with explicit view eligibility and foreground vetoes. Voxel footprints are a geometric prior, not newly measured surfaces. The current adapter supplies **unknown-colour depth support**, not invented RGB. A larger-point-splat control is needed to distinguish visibility/voxel benefits from simply covering more pixels.

The primary matched-training benchmark asks whether the conditioning is useful after adaptation. An optional additional zero-shot experiment asks whether the existing teacher can use the changed conditions without adaptation. These are different questions: a frozen-model failure can reflect input-distribution mismatch as well as poor geometry.

## Architecture

```mermaid
flowchart TD
    A[Static LiDAR observations in metric world coordinates] --> B[build_grid: occupied cells and union observation membership]
    C[Target camera pose and intrinsics] --> D[rasterize: deterministic ray-box camera-z projection]
    B --> D
    E[Explicit target-view eligibility and foreground/boundary veto] --> D
    D --> F[Voxel depth and global cell IDs]
    G[Original point-splat RGBA and depth] --> H[augment_condition: preserve original pixels; fill eligible empty pixels]
    F --> H
    H --> I[Augmented RGBA, metric depth and provenance sidecar]
    I -. planned exporter integration .-> J[Existing Difix RGB/depth encoding]
    J --> K[Frozen or separately trained Difix teacher]
    L[Same imperfect render and real reference photograph] --> K
    K --> M[Repaired image]
    M -. later downstream evaluation .-> N[ENet feedback and Gaussian edits]
    N --> O[Edited 3D scene rendered at evaluation poses]
```

Solid paths through `augment_condition` describe implemented numerical APIs. The dotted edges are **not yet connected**. The existing Difix/ENet path is upstream code, not a new architecture introduced here.

### Data contracts and scope

| Quantity | Shape / meaning |
|---|---|
| Static points | `xyz[N,3]`, float64 metric world coordinates |
| Observation membership | bool `[N,V]`; supplied by caller, training-only provenance |
| Grid | bounds `[M,3]`, union membership `[M,V]`, point-to-cell `[N]` |
| Camera | rigid metric `c2w[4,4]`, current-resolution `K[3,3]` |
| Pixel veto | bool `[H,W]`; true means abstain |
| Original condition | normalized float `rgba[H,W,4]`, metric camera-z `[H,W]` |
| Projected reference | depth `[H,W]`, invalid 0; global cell IDs `[H,W]`, invalid -1 |

`build_grid` uses floor indexing, including for negative coordinates, and unions member observations. `rasterize` selects eligible cells, rejects cells crossing the near plane and evaluates integer-K rays against cell bounds. The ray is not unit normalized, so its intersection parameter is camera-z, not Euclidean range. Sorted cell IDs and strict nearest-depth replacement give deterministic tie handling. `augment_condition` changes only pixels empty in both original alpha and depth.

The current default adapter near distance is 0.5 m; real-scene acceptance must verify it against the original exporter and record it. Cell edge, static masks, boundary vetoes and target-view eligibility remain uncalibrated. Recorded source-view membership must not be relabelled as observation in an unseen target view. Defining eligibility for shifted targets is an outstanding integration contract, not something this reference infers automatically.

This is a small-ROI serial CPU reference, not a full-scene performance implementation. The caller must exclude moving/ambiguous surfaces and provide trustworthy masks. It cannot recover unobserved vehicle geometry. It does not insert Gaussians, change ENet's sparse architecture or port VAD's MVS module. VAD's literal constant-corner-depth rasterizer is not copied; this adaptation uses ray-box entry depth.

## Code additions and rationale

All paths below are relative to this repository's root. No existing model, exporter or training file has been modified by this experiment yet.

### Occupied cells and observation union

Added [`datasets/tools/voxel_condition.py`](datasets/tools/voxel_condition.py), function `build_grid`:

```python
keys, inverse = np.unique(np.floor((xyz-origin)/edge).astype(np.int64),
                          axis=0, return_inverse=True)
observed = np.zeros((len(keys), membership.shape[1]), dtype=bool)
np.logical_or.at(observed, inverse, membership)
```

This avoids losing a cell's observation flags when multiple input points occupy it. The function returns metric cell bounds, stable sorted keys and point-to-cell indices. It rejects malformed/nonfinite observations rather than silently constructing invalid geometry.

### Deterministic camera-z projection

Added in the same file, function `rasterize`:

```python
for cell in np.flatnonzero(grid['observed'][:, view]):
    lo, hi = grid['lo'][cell], grid['hi'][cell]
    corners = (lo+bits*(hi-lo)-C)@R
    if not (corners[:, 2] > near).all():
        continue
```

Projection occurs only after near-plane validity. Within each projected bounding rectangle, the implementation performs a slab-based ray-box intersection, explicitly handling parallel rays:

```python
direction = R@(invK@np.array([x, y, 1.]))
# ... intersect ray with the three axis-aligned slabs ...
if near < entry <= leave and entry < zbuf[y, x]:
    zbuf[y, x], ids[y, x] = entry, cell
```

The returned ID is the global cell index, not its position within a filtered eligible list. The serial reduction avoids overlapping parallel writes. Cube-front depth can be biased ahead of an actual surface, so geometric accuracy must be evaluated separately from coverage.

### Condition adapter

Added in the same file, function `augment_condition`:

```python
z, ids = rasterize(grid, view, c2w, K, *depth_m.shape, veto, near)
added = (rgba[..., 3] == 0) & (depth_m == 0) & (ids >= 0)
out, depth = rgba.copy(), depth_m.copy()
out[added, :3] = 0  # no extrapolated RGB presented as measurement
out[added, 3] = .5
depth[added] = z[added]
return out, depth, np.where(added, ids, -1)
```

Alpha 0.5 follows the existing exporter's unknown-colour point convention. The sidecar identifies only newly added support. Original coloured/uncoloured point pixels and their depths are retained exactly. These are intermediate normalized arrays, not yet exported model-ready images.

### Tests

Added [`datasets/tools/test_voxel_condition.py`](datasets/tools/test_voxel_condition.py). Tests cover negative-coordinate floor indexing, duplicate-cell observation union, eligibility filtering, nearest-depth occlusion, global IDs, pixel veto, near-crossing abstention, repeatability and preservation of measured condition pixels. An example assertion is:

```python
np.testing.assert_array_equal(out[1, 1], rgba[1, 1])
self.assertEqual(z[1, 1], depth[1, 1])
self.assertEqual(ids[1, 1], -1)
```

Run from the repository root:

```bash
python -m unittest discover -s datasets/tools -p test_voxel_condition.py -v
```

### Existing interfaces to connect next

| Existing source | Planned connection / reason |
|---|---|
| [`datasets/tools/lidar_condition_v2.py`](datasets/tools/lidar_condition_v2.py), `Condition.colour` / `render` | Capture observation provenance; optional static augmentation after the stock render, with an unchanged disabled path and separate output tag |
| [`gsrepair/models/difix/export.py`](gsrepair/models/difix/export.py), `convert` | Preserve its RGB, occupancy and logarithmic inverse-depth encoding; do not feed raw metric depth directly into the teacher |
| [`gsrepair/models/difix/infer.py`](gsrepair/models/difix/infer.py) | Run the same frozen teacher on baseline/control/variant inputs |
| [`gsrepair/models/difix/train.py`](gsrepair/models/difix/train.py) | Later matched training using separately generated pair manifests |
| [`gsrepair/models/enet/prep.py`](gsrepair/models/enet/prep.py) and [`gsrepair/models/enet/rollout.py`](gsrepair/models/enet/rollout.py) | Later regenerate teacher targets/features and assess consequences for 3D edits |

Integration must handle the exporter's source-frame exclusions, camera timing, object occlusion and exact intrinsics. No held-out target photograph may colour construction points. Target images used for scoring must not supply training geometry or tuning decisions.

## Results

**Priority update, 2026-12-10:** the matched-training benchmark is the primary experiment once data and runtime prerequisites are ready. Zero-shot is an optional additional experiment, not a prerequisite or gate for benchmark training. Neither experiment has run.

### Benchmark Results

**Pending dataset transfer and protocol verification; no benchmark training or evaluation has run.** The benchmark here means the friend's declared processed Waymo scenes/pairs and held-out protocol, not a claim of reproducing a separate public leaderboard. Model weights/results alone do not provide the initial scene checkpoints, processed sensor inputs or training pair caches.

#### Baseline checkpoint and recorded training method

The imported teacher's receipt is [`gsrepair/weights/difix/run.json`](gsrepair/weights/difix/run.json); checkpoint hashes are in [`gsrepair/weights/manifest.json`](gsrepair/weights/manifest.json). It records `runs/lidar2d_ng_mix`, completed step 3000, tag `v2_src0_ds2_f0-100`, side pairs `data/pairs_v2.json` and front pairs `data/front_pairs.json`. Those paths describe the friend's run and do not establish that its data is present locally.

| Setting | Recorded receipt / source |
|---|---|
| Inputs | Four: render, reference RGB, LiDAR RGB, encoded LiDAR depth |
| Initialization | `DifixFT` starts from `nvidia/difix_ref`, not the saved 3000-step teacher |
| Optimizer | AdamW, LR 5e-6, betas (0.9, 0.999), weight decay 1e-2, epsilon 1e-8 |
| Updates / batch | 3000; micro-batch 1, accumulation 4 |
| Scheduling | 500-step linear warmup, then constant LR |
| Sampling | Alternating side/front micro-batches: two of each per update |
| Loss | View-0 L2 + VGG LPIPS; Gram starts at 1,000,000, effectively disabled for this run |
| Numerics | bf16 autocast, UNet gradient checkpointing, gradient-norm clipping at 1 |
| Input size / seed | 512 x 768; seed 0 |
| Validation / saving | Every 500 steps, 40 validation examples; save at 2000 and final 3000; final checkpoint rather than best-val selection |
| Recorded draws | 6000 side + 6000 front; receipt includes draw-order SHA1s |

Training source: [`gsrepair/models/difix/train.py`](gsrepair/models/difix/train.py); model/initialization: [`gsrepair/models/difix/difix.py`](gsrepair/models/difix/difix.py). Exact pretrained assets, pair identities, encoding and dependency versions must be verified before claiming a matched reproduction.

#### Planned matched comparison

First reproduce a nominal teacher with the original conditions. Train a voxel-conditioned teacher from the **same initial difix_ref state**, with the same pair order, seed, losses, optimizer, trainable parameters and 3000-update budget. Change only the declared conditioning construction. Include the point-spreading control where feasible. Freeze voxel settings using training-side checks before reading test outcomes. Preserve original files and write new manifests/output roots.

Compare the original friend's saved checkpoint, our reproduced nominal and the trained variant on the same held-out observations. The reproduced nominal is necessary to distinguish module effects from reproduction differences. Starting a variant from his final teacher and training extra steps would be a continuation experiment; it requires an equally continued nominal control and must not be labelled a matched from-initialization comparison. The current script has no declared final-teacher resume option; adding one would require a separate explicit implementation.

For the final **3D scene-refinement** claim, a later stage must evaluate ENet under matched downstream preparation/training. The friend's Stage-22 ENet protocol is separate: [`gsrepair/results/protocol.json`](gsrepair/results/protocol.json) and [`gsrepair/models/enet/protocol.py`](gsrepair/models/enet/protocol.py) define 34 train / 6 validation / 8 sealed-test scenes, 2000 updates and architecture/feature/edit-depth arms. Do not confuse that split or update count with Difix's training. Select and freeze a single ENet arm before outcome inspection; compare identical initial scene checkpoints and the same sky/rigid-edit policy. Regenerate affected teacher targets and feature caches rather than reusing stale ones.

Report real held-out RGB metrics, fixed static/vehicle regions, coverage/depth diagnostics, paired variability, preprocessing/training cost and failures. Label agreement with Difix targets as teacher agreement, not independent ground truth. New camera poses lacking real photographs cannot receive ground-truth shifted-view PSNR/SSIM/LPIPS.

| Comparison | Result |
|---|---|
| Friend's saved teacher, rerun on agreed benchmark | Pending |
| Matched nominal teacher reproduction | Pending |
| Voxel-conditioned teacher | Pending |
| Coverage-control teacher | Pending |
| Matched final ENet scene quality | Deferred until matched teacher benchmark and data readiness |

**Analysis:** pending. Acceptance requires improvement beyond nominal variability and coverage controls without unacceptable regression. A gain confined to static conditioning or 2D teacher images must be reported at that scope, not as recovered vehicle geometry or an improved end-to-end GenRe checkpoint.

### Zero-Shot Results ? Optional Additional Experiment

#### Execution preflight — 2026-12-10

**Blocked before model inference; no zero-shot output or quality metrics exist.** A read-only check using key-based SSH confirmed the Difix artifact download receipt contains the 3,467,967,251-byte teacher checkpoint with SHA-256 `94b870675b577fa93254d7620d33a9a1a9d85a45a47490aa1aa94d1235527abb`. The ENet artifact batch stopped on an SSL error; ENet is not required for the initial teacher screen.

The checked server checkout has no `gsrepair/data/`, no `data/waymo/processed/training/`, and no `gsrepair/holdout_runs/`. The default external `~/aris_experiments/Difix3D` dependency is also absent. Available environments are the historical DeSiRe environments, not a verified Difix runtime. The numerical reference has not yet been connected to a real-scene exporter. Consequently a checkpoint alone cannot run the specified before/after comparison. No Slurm GPU was reserved for a job that cannot yet consume valid inputs.

The local CPU suite was rerun: **4 tests passed in 0.232 seconds**. This is synthetic implementation validation only, not a substitute zero-shot result. A minimal next input package is one matching imperfect render/reference pair plus its original conditions, calibrated static LiDAR observations, observation eligibility and foreground veto. A pre-rendered image pair without these geometric inputs can test baseline Difix, but cannot construct the voxel variant. The full benchmark transfer is unnecessary for that bounded sample.

Analysis: no inference conclusion is possible. Resolve sample availability, integration and isolated runtime dependencies, then run the paired frozen-teacher job through Slurm.

**Pending: no real-scene inference or before/after images produced.** Four CPU tests pass; this establishes limited numerical correctness, not rendering quality or model improvement.

Planned screen: use one available validation scene/window, identical render/reference images and the exact saved four-input Difix weights. Compare original point-splat conditions, a simple larger-splat coverage control and the voxel variant. Keep inference settings, poses, timestamps, resizing and image encoding identical. Record checkpoint/cache/source hashes, added/common support, depth disagreements, boundary/foreground errors, runtime and memory. Save failures as well as favourable examples.

For target poses with real matching photographs, report PSNR/SSIM/LPIPS on fixed masks and full images. Virtual shifted views without matching photographs receive qualitative comparisons and explicitly labelled teacher/consistency diagnostics, not ground-truth image metrics. A change in Difix output alone does not establish better 3D geometry or final ENet quality.

| Output | Current result |
|---|---|
| CPU geometry/adapter tests | 4 passed |
| Real-scene projection correctness | Not run |
| Frozen Difix baseline/control/variant | Not run |
| Downstream edited-scene comparison | Not run |

**Analysis:** pending actual outputs. Positive zero-shot behaviour would motivate adaptation; negative behaviour may reflect projection errors or changed input distribution. Neither outcome alone settles the trained method's value.

## Attribution and reproducibility

See [`PROJECT_PROVENANCE.md`](PROJECT_PROVENANCE.md). VincentMa123's imported code/history and upstream licenses remain intact. The voxel reference is a project addition committed as `chromics`. Keep dataset/checkpoint hashes, branch/run commits, camera and mask provenance, training manifests and evaluator settings with every result. GPU execution uses university Slurm allocations; no training is authorized merely by an illustrative command or pending result table in this document.
