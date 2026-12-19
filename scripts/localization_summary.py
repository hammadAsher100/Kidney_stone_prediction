"""Export aggregate-only experiment evidence. Never embed case identifiers or CT data."""
import csv
import hashlib
from pathlib import Path

from localization_cases import ROOT,OUT,read,check,NAMES


def main():
    comparisons = read(OUT/"comparison.json")
    comparisons["Aligned"] = read(OUT/"phase.json")
    probe = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]
    study = read(ROOT/"outputs/gpu/colab/validation.json")
    if study["checkpoint"]!=probe["segmenter"] or study["split"]!=probe["split"]:
        raise ValueError("Changed protocol")
    check(ROOT/"outputs/gpu/colab/A/last.ckpt",study["tumor_routing"]["A"]["sha256"])
    check(OUT/"filter/trees.npz",read(OUT/"filter.json")["sha256"])
    for arm in "ABC":
        check(ROOT/f"outputs/gpu/colab/{arm}/best_checkpoint.pt",
              study["arms"][arm]["runtime"]["best_checkpoint_sha256"])
    records = []
    for arm,r in comparisons.items():
        for channel in NAMES[1:]:
            m = r["classes"][channel]
            lo,hi = r["ci"][channel]
            records.append(dict(arm=arm,channel=channel,**m,
                                dice_delta_low=lo,dice_delta_high=hi,small_stone=r["small"],
                                normal_fp=r["normal_fp"],macro_dice=r["dice"],macro_iou=r["iou"],
                                macro_delta_low=r["ci"]["mean"][0],macro_delta_high=r["ci"]["mean"][1],
                                improved_channel_cases=r["improved"],worse_channel_cases=r["worse"],
                                mean_cpu_ms=r["mean_ms"]))
    path = ROOT/"localization_metrics.csv"
    with path.open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records),hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
