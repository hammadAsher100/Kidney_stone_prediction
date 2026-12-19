# Renal cyst reference review

**Status at handoff** — 42 pending, zero independently confirmed. No disagreement measurements against a qualified reader exist. The study has no basis for a new training run. E0 remains deployed with historical validation mean Dice 0.30565 against automatic masks. The [previous study](SUPERVISION.md) found no convincing benefit from downweighting disputed cases relative to a matched control.

## Reviewer instructions

Send only the [private v2 package](outputs/cyst_reference_pack/IndependentReview-v2.zip) through an approved private channel with a secure reply destination. It contains the standalone reader and [one-page checklist](REVIEWER_START.txt). The file contains original rendered CT images. Do not distribute the internal key, result sheets or research reports to the reader before completion. Do not send this coordinator document.

Expected SHA256 is `3f90099f622c623cf1099255f3da02e782894a5f45cd0c5da040b2bdfdfd0c7a`. The first ZIP remains archived. Use **Next pending** for unread frames. A partial export requires confirmation. Request the latest review.json only, then verify the identity and reading process separately.

1. Open CystReview.html in a desktop browser. No installation, server or internet connection is required. A new read starts with all cases pending. The neutral IDs conceal original file names, class, selection reason and split.
2. Assess each displayed frame independently for a visible renal cyst. Use **Present**, **Absent** or **Uncertain**. Leave unread frames pending. If image quality, anatomy or competing explanations prevent a confident call, explain the uncertainty. Flag cases needing adjudication. These rendered frames lack a full examination and calibrated CT intensities.
3. For each visible cyst, select **New center** and click its approximate center. Select the active location, then **Box** and click two opposite corners around its visible extent when confident. For a confident boundary use **Boundary** and click successive vertices around the center. The outline closes automatically. Do not repeat the starting point. Do not cross edges. Keep the contour inside its box. Skip unsupported geometry. Never guess a boundary to complete a record.
4. Use **Hide marks** to recheck the source. **Undo** reverses the last geometry or status change on this frame. To replace a lesion, remove it and mark it again. Check all lesions before moving on. Record laterality only if supported and document limitations in notes.
5. Supply your accountable reviewer ID or name, role and review date. Attest to an independent first read only if accurate. Save progress before leaving the tab. Resume your own downloaded JSON in the same reader. No automatic upload or persistent autosave occurs. **Export review** produces review.json. Return that file privately. Save a separate progress copy for corrections. Never add patient identifiers to notes.

## Coordinator instructions

The [internal key](outputs/cyst_reference_pack/key.json) separates 34 historical cases from eight reserve cases. The historical sample has 22 linked disagreements, four candidate misses, four ranking failures and four negative controls. The reserve comes from separate Cyst-class training groups outside the current segmentation cohort and original round-one links. It lacks independent negatives. It is unsuitable for estimating population specificity or proving patient-level generalization. Earlier exposure to other workflows is unknown. Related frames are not independent observations.

Keep reserve files access-controlled outside model development. The importer necessarily separates a mixed submission. Its output uses separate directories, not an operating-system access control boundary. The comparison program never opens reserve responses. Do not use their statuses, geometry or scores to choose models. Do not move any case between partitions. Keep original submissions and all versions in secure storage. No private review data belongs in Git.

### Rebuild and import

Use the existing project environment from the repository root. The frozen case mapping and original blind JPEGs are prerequisites. The existing CSV workflow remains point-only. Its responses cannot be promoted by this tool.

```powershell
python scripts/reference_review.py package
python scripts/reference_review.py import review.json v1
Get-FileHash outputs/cyst_reference_pack/releases/v1/historical/annotations.json -Algorithm SHA256
```

The builder checks the frozen key, training eligibility, group links, direct duplicate audit and image hashes. Use a new version number for every completed submission or correction. Versions are independent snapshots. Do not merge partial reviews by silently filling in earlier answers. The importer rejects drafts and checks native geometry, hashes, date and self-attestation. A submitted record does not establish credentials or clinical verification.

Native pixel indices start at zero from the top left. Both box corners are inclusive. Polygons require a simple nonzero-area contour around their associated center. Only complete sets of contours produce an indexed PNG (0 background, 1 foreground). An explicit absence produces an empty mask. Uncertain and incomplete geometry never imply an empty reference. Ambiguous submissions remain flagged and excluded from scoring. No source mask is edited.

### Confirmation and comparison

A separate accountable coordinator must verify the reader's actual professional qualifications, independent reading conditions and the integrity of the returned file before documenting this externally. Do not use the template as confirmation. Copy it into a private record, fill in the actual values, and set each check true only if supported. Use the SHA256 of the historical annotations file, lowercase. The software validates the record and its binding to that file. It cannot authenticate people or establish expertise.

```json
{
  "annotations_sha256": "",
  "confirmed_by": "",
  "date": "",
  "evidence_reference": "",
  "qualification_checked": false,
  "independence_checked": false
}
```

Dates use YYYY-MM-DD. Store the external evidence securely. Use a record reference without personal details in the report. After confirmation run `python scripts/reference_compare.py v1 confirmation.json`. The historical directory receives comparison.json once. Preserve the confirmation and corresponding version together. No approval or model promotion is automatic.

### Interpretation

- Presence agreement uses determinate, unflagged cases only. The report gives pending, uncertain, ambiguous and scored counts. Flags can overlap.
- Each original eight-connected component supplies an automatic box. Reviewed boxes take precedence over contour extents. Matching maximizes one-to-one assignments at IoU ≥ .1, then overlap. For point-only records it requires containment in the automatic box. A point supplies no extent. Report strict hits at .5 and mean matched box IoU with misses counted as zero. Distances compare the reviewed point with the matched automatic foreground centroid in native pixels.
- Missing reviewed locations and unmatched automatic components are relative to this read. Adjacent lesions may merge in a component. These counts cannot establish a clinical false-positive rate. Report source strata and inspect individual cases.
- Dice requires complete geometry or explicit absence and skips jointly empty masks. A positive frame without all contours contributes no mask score. The program checks the stored PNG against the submitted geometry.
- The fixed heatmap comparison classifies a frame as a first hit, a ranking miss if only proposal two or three reaches IoU 0.1, or a proposal miss if none does. This uses any lesion and requires all reviewed lesions to have an extent. The transitions describe frame-level agreement only. Negative, flagged, uncertain and partially localized frames do not contribute. Baseline detector archive SHA256 was `0acd1945001e792c997f223aa28bba05b179d31d8c760bb7967f4d2b1f1f5084`. Check the recorded digest before interpreting results.
- The [external evidence review](EXTERNAL_REFERENCES.md) sets out the decision rules for any next experiment. No local submission or qualification confirmation exists.
- For historical Cyst cases the report pairs archived top-one heatmap overlap and E0 Dice against old and reviewed references where possible. Distinguish misses that disappear after independent review from misses persisting at the confirmed site. Do not assign causality from a selected disagreement sample. Review disagreements between readers separately and retain all provenance.

No training is authorized by a successful import alone. If confirmed development labels support a specific hypothesis, fix the plan before training. Hold linked groups out together, compare E0 and the prior heatmap under consistent conditions, and evaluate candidate recall at matched false-proposal budgets alongside sensitivity, Dice, precision and Normal foreground. Freeze choices before any future reserved evaluation. The sealed final test partition remains closed.

## Software checks

```powershell
python -m pytest -q
python scripts/check_reference_reader.py
# With the existing app on port 8594
python scripts/browser_research_smoke.py
python scripts/check_gallery.py
```

The offline reader test creates a synthetic image in a temporary directory. The synthetic import and comparison tests use temporary fixtures. They create no real reviews.

All 216 tests passed. Offline Chromium rendered all 42 neutral v2 frames with source-matched hashes, native dimensions and pending status. Synthetic drawing, multiple lesions, duplicate-center rejection, save, resume, export and mask reconstruction passed. The deployed application passed upload, classification, segmentation, overlays, downloads, charts, mobile navigation and the eight-example gallery in three modes.
