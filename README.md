# Kidney_stone_prediction

## Original Phase 1

The dataset has four image-level labels and no patient IDs. Use Python 3.13 from
the repository root. Phase 1 was tested on Windows with the pinned dependencies
in requirements.txt. The dependency installation command is needed only for a
fresh environment.

    python -m pip install -r requirements.txt
    python -m src.kidney_ct phase1 --config configs/config.yaml
    python -m pytest

The config points to the discovered source directory and defines the working
paths, expected counts, seed, split proportions, and Hamming thresholds. The
CLI checks available space, copies each image with its original file extension,
verifies SHA-256, and checks that the copy decodes. On interruption, run the
same command to resume. Verified destinations are kept in place. A destination
with different bytes is reported as a failure and must be resolved before the
split is generated. The working volume needs hard-link support for publishing
staged copies without overwriting an existing file. Windows paths use extended
path syntax when operating on files.

### Reversing source file protection on Windows

Phase 1 sets the read-only attribute on each successfully verified source file.
To reverse that change, run the following from the repository root in PowerShell.

    $raw = python -c "import sys; from pathlib import Path; from src.kidney_ct.config import Settings; sys.stdout.write(str(Settings.load(Path('configs/config.yaml')).raw))"
    Get-ChildItem -LiteralPath $raw -Recurse -File | ForEach-Object { $_.IsReadOnly = $false }

### Duplicate and split rules

- The removal tier requires matching SHA-256 hashes of either the file bytes or
  the decoded pixel buffer, including its dimensions and mode. The lowest new
  index is the representative, with the new path as the tie breaker.
  A re-encoding qualifies for removal when it preserves the decoded pixels.
- Perceptual hashes use a 32 × 32 grayscale image, a low-frequency 8 × 8 DCT
  block, and a median threshold. The removal Hamming setting is a candidate
  bound and still requires hash-confirmed identity. Perceptual equality alone
  belongs to the grouping tier.
- The grouping threshold links all qualifying pairs into connected components.
  Retained members of a single-label component share a split. A component
  containing multiple labels is excluded in full, with an empty split and its
  conflict recorded in the duplicate log.
- Use only rows with is_duplicate_excluded set to false as model data. Both
  tasks use the same split table. Stratification is by the retained image counts
  in each class, with whole groups as assignment units. The split audit verifies
  duplicate-group isolation. Patient-level separation cannot be verified.

### Phase 1 output

| Path | Contents |
|---|---|
| project_data/metadata/copy_manifest.csv | Source-to-working paths, SHA-256, sizes, dimensions, and channels |
| project_data/metadata/duplicates_h6_rejected.csv | Archived Hamming-6 duplicate groups, removal representatives, and exclusion evidence |
| project_data/metadata/splits_h6_rejected.csv | Archived Hamming-6 split, including excluded images |
| project_data/metadata/dedup_sensitivity.csv | Cumulative pair and group statistics and exclusions by class at each tested threshold |
| outputs/figures/class_counts.png | Raw, after-removal, and retained class counts |
| outputs/figures/dup_samples.png | Seeded, side-by-side pairs in each Hamming band |
| outputs/runs/ | Timestamped config, pip freeze, Git provenance, run log, and summary |

The sensitivity table counts each unordered pair once, including removal-tier
copies, and counts connected components of at least two images as groups
formed. The reported largest size includes singleton components. The class
exclusion counts combine removal-tier copies and the remaining members of
mixed-label groups, so no image is counted twice.

## Phase 1b

Phase 1b uses the verified working images and copy manifest. Run it from the
repository root. The original Hamming-6 artifacts are retained under their
archived filenames. Use the refreshed splits.csv for any subsequent work.

    python -m src.kidney_ct phase1b --config configs/config.yaml
    python -m pytest

The evidence-only mode estimates the pixel similarities and writes its results
inside a timestamped run directory. The prepare-commit mode publishes the
metadata needed to commit a threshold decision before the final gzip export.

    python -m src.kidney_ct phase1b --config configs/config.yaml --evidence-only
    python -m src.kidney_ct phase1b --config configs/config.yaml --prepare-commit

### Similarity

Each CT is decoded to grayscale. The descriptor crops the bounding box of the
largest 4-connected component above the configured intensity threshold. It
falls back to the full image if the box spans less than the configured
fraction on either axis. The crop is Lanczos-resized and letterboxed with
black padding. The centered float32 vector is divided by its L2 norm, which is
equivalent to a z-score divided by the square root of the pixel count. Its dot
product with another normalized vector is Pearson NCC.

The evidence pHash is computed independently on the full grayscale image.
It Lanczos-resizes to 32 × 32, applies an orthonormal DCT, and compares the top
left 8 × 8 coefficients, including DC, with their median using a strict
greater-than comparison. The resulting 64 bits define the Hamming evidence
bands. All unordered pairs are compared for NCC, independent of pHash.

The same-label NCC histogram has a broad shoulder from about 0.95 to 0.98 and
rises again close to 1.0. The shallow dips do not identify a clear separating
valley. The run therefore uses provisional NCC 0.98 for grouping and 0.995 for
mixed-label conflicts. The exhaustive scan found zero mixed-label pairs at
NCC 0.98 or above. The thresholds are recorded in the YAML configuration for
review alongside the sampled pairs and the split audit.

### Clusters and exclusions

Byte-identical copies keep their original removal decisions. A mixed-label
pair is flagged only at or above the configured conflict threshold. Both
endpoints are excluded, and the duplicate log records a row for each endpoint.
The split table gives label_conflict precedence when a byte-identical copy
also belongs to a qualifying mixed-label pair.

Connected components use same-label pairs at or above the configured NCC
group threshold. Oversized components are cut into size-bounded clusters
using an average-linkage dendrogram over precomputed 1 − NCC distances.
Clusters connected by a direct threshold edge share a split assignment.
This keeps every such edge within a split even when the dendrogram cuts it
between smaller clusters. The exhaustive post-split audit checks both the
same-label grouping threshold and the any-label conflict threshold.

| Phase 1b artifact | Contents |
|---|---|
| project_data/metadata/splits.csv | Shared split assignments, group sizes, and exclusions |
| project_data/metadata/duplicates.csv | Byte-identity removals and pairwise conflict evidence |
| project_data/metadata/ncc_by_hamming.csv | Exact NCC quantiles, counts, and dimension agreement for each evidence band |
| project_data/metadata/nearest_train_ncc.csv | Maximum NCC to training for each validation and test image |
| project_data/metadata/pair_similarity.csv.gz | Pairs at or above the effective export floor, with pHash and label and dimension agreement |
| project_data/metadata/descriptor_cache.npy | Cache keyed by the manifest, working-file metadata, descriptor configuration, and dependencies |
| outputs/figures/ | NCC histograms, seeded samples, mixed-label pairs, and nearest training pairs |
| outputs/runs/ | Run config snapshot, pip freeze, Git provenance, runtime, thresholds, and audit checksums |
