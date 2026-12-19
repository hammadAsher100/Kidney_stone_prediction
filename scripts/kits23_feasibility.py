"""Read five public KiTS23 training masks and range-check scan headers, never local CTs."""
from hashlib import sha256
import io
import json
import zlib

import nibabel as nib
import numpy as np
import requests

MASK_REV = "c1088353084c17b8882a11db71429e7c022b7785"
SCAN_REV = "65f1f295873a326230153c7e1de0c7dba10f0b29"
MASK_URL = f"https://raw.githubusercontent.com/neheller/kits23/{MASK_REV}/dataset"
SCAN_URL = f"https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/{SCAN_REV}/images"


def fetch(url, header=False):
    headers = {"Range": "bytes=0-4095"} if header else {}
    with requests.get(url, headers=headers, stream=True, timeout=30) as response:
        response.raise_for_status()
        if header and (response.status_code != 206 or
                       not response.headers.get("Content-Range", "").startswith("bytes 0-4095/")):
            raise ValueError("Expected a bounded scan header")
        raw = response.raw.read(4097 if header else 8_000_001)
        if (header and len(raw) != 4096) or len(raw) > 8_000_000:
            raise ValueError("Outside transfer budget")
        return raw


def summarize(mask, header):
    if (len(mask.shape) != 3 or mask.shape != header.get_data_shape() or
            not np.allclose(mask.affine, header.get_best_affine(), atol=1e-4, rtol=0)):
        raise ValueError("Incompatible grids")
    axis = nib.aff2axcodes(mask.affine)
    axial = next(i for i, code in enumerate(axis) if code in ("S", "I"))
    counts = np.zeros(4, dtype=np.int64)
    slices = 0
    for plane in np.moveaxis(np.asanyarray(mask.dataobj), axial, 0):
        if not np.issubdtype(plane.dtype, np.integer) or plane.min() < 0 or plane.max() > 3:
            raise ValueError("Unexpected mask values")
        histogram = np.bincount(plane.ravel().astype(np.int32), minlength=4)
        counts += histogram
        slices += int(histogram[3] > 0)
    return dict(shape=list(mask.shape), axes="".join(axis), voxel_counts=counts.tolist(),
                cyst_axial_slices=slices)


def probe(case):
    raw = fetch(f"{MASK_URL}/{case}/segmentation.nii.gz")
    scan = fetch(f"{SCAN_URL}/{case}.nii.gz", header=True)
    header = nib.Nifti1Header.from_fileobj(io.BytesIO(zlib.decompressobj(31).decompress(scan, 348)))
    decoder = zlib.decompressobj(31)
    data = decoder.decompress(raw, 512 * 1024**2)
    if not decoder.eof:
        raise ValueError("Oversized or incomplete mask")
    mask = nib.Nifti1Image.from_bytes(data)
    return dict(case=case, mask_bytes=len(raw), mask_sha256=sha256(raw).hexdigest(),
                header_prefix_sha256=sha256(scan).hexdigest(), **summarize(mask, header))


if __name__ == "__main__":
    print(json.dumps(dict(mask_revision=MASK_REV, scan_revision=SCAN_REV,
                          cases=[probe(f"case_{i:05d}") for i in range(5)]), indent=2))
