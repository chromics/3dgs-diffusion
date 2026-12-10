# 3dgs-diffusion: project provenance

This independent project preserves DriveStudio and VincentMa123's thesis history. It is not an official GenRe or VAD-GS implementation.

## Imported baseline

Source: https://github.com/VincentMa123/drivestudio/tree/thesis
Pinned commit: 17b8f99fcef4497016dd7f5f2be38981eb08e2df.
VincentMa123's gsrepair/Difix/ENet code and metadata retain their original commit attribution. DriveStudio/OmniRe and other upstream authors retain their history and licenses. Existing LICENSE files are preserved. Model weights and datasets are separate artifacts; this repository does not grant new rights to them.

## Project branches

- main: imported thesis baseline, with original history intact.
- vad-gs/voxel-conditioning: Charissa (GitHub chromics)'s VAD-inspired static voxel-conditioning adaptation.
- Future VAD-GS modules use vad-gs/<module> branches.

The friend's thesis is a Git branch in his DriveStudio repository, not a separate repository. This public repository separates our project development; upstream remains read-only.

## Current addition and limitations

New files: datasets/tools/voxel_condition.py and test_voxel_condition.py. CPU reference implements metric occupied cells, union observation membership, deterministic ray-box camera-z projection and an unknown-colour condition adapter. It borrows the visibility/voxel concept from VAD-GS, not its source rasterizer. VAD-GS source: https://github.com/YikangZhang1641/VAD-GS.

Four CPU tests pass. No real-scene exporter integration, GPU inference, training, geometry improvement or benchmark reproduction is claimed. Processed scene inputs are pending. The original Difix/ENet weights remain baseline artifacts and must not be attributed to this addition.

Project additions are committed as chromics; imported authorship is never rewritten. GitHub contribution-graph display has branch/platform rules and is distinct from commit authorship.

## Commit policy

Each meaningful code update is a new commit containing the corresponding update to EXPERIMENT_VOXEL_CONDITIONING.md (or the relevant experiment document). Keep implementation, validation status and experiment interpretation together. Avoid self-references to the containing commit hash. Do not commit or push future results awaiting user review until the user authorizes it. The initial code and experiment-document commits were combined at the user's explicit request; imported baseline history remains unchanged.
