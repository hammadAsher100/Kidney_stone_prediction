import torch
from scripts.localization_phase import aligned


def test_inverse_shift_has_no_border_wrap_or_missing_coverage():
    x = torch.arange(32*64,dtype=torch.float32).reshape(1,1,32,64)
    native,mean = aligned(torch.nn.Identity(),x)
    assert torch.equal(x[0],native)
    assert torch.equal(native,mean)


def test_stride_phase_reduces_grid_oscillation():
    x = torch.ones(1,1,64,64)
    def stripes(t):
        result = t.clone()
        result[...,::32] = 0
        return result
    native,mean = aligned(stripes,x)
    assert native[0,0,0] == 0 and mean[0,0,0] == .5
    assert mean[0,0,-1] == 1
