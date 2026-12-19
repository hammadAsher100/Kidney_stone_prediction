## Localization research follow-up

Branch codex/segmentation-localization began at d31b9beac83c3ed8b4f768d0c69e464063044ce8. The earlier workspace history remains local. The Examples gallery passed desktop and mobile checks for eight validation images, two distinct groups per class, with original, predicted and reference views.

The diagnostic separates pixels on overlapping components from disconnected false regions. It marks empty kidney prompts as unknown. The replay verifies frozen validation membership and hashes against the archive before opening images. Two synthetic tests passed for connectivity, misses and unknown regions. Diagnostic kidney prompts never determine model outputs.

### Frozen CPU ablations

A 192-tree component filter trained on 200 Cysts across 164 linked training groups reduced Dice in all five held-out folds. On validation it increased channel Dice to 0.13313 while reducing overlap from 5/19 to 3/19. Reject it. Changing the E0 input alone to 768 pixels lost all Cyst detections and reduced Stone Dice to 0.30257. Reject both changes.

A different hypothesis was to preserve every nonempty E0 Tumor mask and rescue only empty cases with A epoch 6. This raised mean Dice to 0.34202 versus 0.30565 with four gains and no Dice declines. Requiring component support in a horizontal reflection reduced the additional false pixels from 9,928 to 6,882 with unchanged overlap. This is exploratory. The 79-slice paired replay, timing data and intervals are in outputs/localization_study. Four new tests passed. No deployed settings changed.

### Transfer check for the selective Tumor fallback

The fixed rule was replayed on 18 moderate-tier training slices in 13 connected groups, excluding the high-tier A segmentation pool and original round-one training groups. All routed to Tumor. Four triggered rescue, none gained overlap and one added 612 false pixels. Both methods scored Tumor Dice 0.44621 and detected 10/18. The classifier may have seen these training images. This check is neither a patient-independent holdout nor a substitute for external validation. Keep E0. The check verified unique paths and reconciled false-pixel changes against the totals in outputs/localization_study/transfer.json.
