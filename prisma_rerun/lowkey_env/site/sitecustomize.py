# When LK_AC=1, affine_grid and grid_sample use align_corners=True for calls that do not pass it.
# calls that pass it explicitly (torchvision, timm) are unchanged. Nothing happens when LK_AC is not 1.
import os
if os.environ.get('LK_AC') == '1':
    try:
        import torch.nn.functional as _F
        if not getattr(_F, '_lk_ac', False):
            _ag, _gs = _F.affine_grid, _F.grid_sample
            def affine_grid(theta, size, align_corners=True):
                return _ag(theta, size, align_corners=align_corners)
            def grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=True):
                return _gs(input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
            _F.affine_grid, _F.grid_sample, _F._lk_ac = affine_grid, grid_sample, True
    except ModuleNotFoundError:
        pass
