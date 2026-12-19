## Localization research follow-up

Branch codex/segmentation-localization began at d31b9beac83c3ed8b4f768d0c69e464063044ce8. The earlier workspace history remains local. The Examples gallery passed desktop and mobile checks for eight validation images, two distinct groups per class, with original, predicted and reference views.

The diagnostic separates pixels on overlapping components from disconnected false regions. It marks empty kidney prompts as unknown. The replay verifies frozen validation membership and hashes against the archive before opening images. Two synthetic tests passed for connectivity, misses and unknown regions. Diagnostic kidney prompts never determine model outputs.
