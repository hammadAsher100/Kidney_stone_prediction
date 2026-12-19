import nibabel as nib
import numpy as np
import pytest

from scripts.kits23_feasibility import summarize


def test_axial_count_follows_physical_orientation():
    affine = np.eye(4)[[2, 1, 0, 3]]
    data = np.zeros((4, 3, 2), np.uint8)
    data[0, :, :] = 3
    data[1, :, :] = 2
    mask = nib.Nifti1Image(data, affine)
    result = summarize(mask, mask.header)
    assert result["cyst_axial_slices"] == 1
    assert result["voxel_counts"] == [12, 0, 6, 6]
    with pytest.raises(ValueError, match="grids"):
        summarize(mask, nib.Nifti1Image(data, np.eye(4)).header)
    data[0, 0, 0] = 4
    with pytest.raises(ValueError, match="values"):
        summarize(mask, mask.header)
