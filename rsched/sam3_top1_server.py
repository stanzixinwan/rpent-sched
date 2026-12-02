"""SAM3 server with the top-1 selection done on the GPU (experiment X14).

The stock server (rpent.robots.components.sam3_server, Sam3Facade._select_top)
copies every candidate mask to the host as float32 -- 200 x 1024 x 1024 x 4 B =
839 MB per text prompt -- and then keeps only the argmax-score mask. Into fresh
pageable memory that copy takes up to ~2.5 s on Jetson Thor and ~0.5 s on A100.

This wrapper picks the argmax on the GPU and copies only that mask, as bool
(~1 MB). The returned Sam3Result is the same: same index, score, box and mask
(`mask > 0`). RS_SAM3_TOP1_CHECK=1 also runs the stock selection on every call
and raises if the two results differ (for the equivalence check; it brings the
big copy back, so never time with it).

    python -m rsched.sam3_top1_server --cuda-device 0 --transport http --port ...
"""
from __future__ import annotations

import os

import numpy as np
from rpent.robots.components import sam3_server as _stock

Sam3Result = _stock.Sam3Result
_stock_select_top = _stock.Sam3Facade._select_top


def _select_top_gpu(*, masks, scores, boxes, min_score: float):
    import torch

    if not (isinstance(masks, torch.Tensor) and isinstance(scores, torch.Tensor)):
        return _stock_select_top(masks=masks, scores=scores, boxes=boxes, min_score=min_score)
    if masks.numel() == 0 or scores.numel() == 0:
        return Sam3Result(found=False, reason="SAM3 returned no candidate")
    flat = scores.detach().reshape(-1)
    m = masks.detach()
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    if m.ndim == 2:
        m = m[None]
    if m.ndim != 3 or m.shape[0] != flat.shape[0]:
        raise RuntimeError(f"unexpected SAM3 candidate shapes: masks={tuple(masks.shape)}, scores={tuple(scores.shape)}")

    # argmax over float32, as the stock path does after .float().cpu()
    index = int(torch.argmax(flat.float()).item())
    score = float(flat[index].float().item())
    box = None
    if boxes is not None:
        b = boxes if isinstance(boxes, np.ndarray) else boxes.detach()
        if b.ndim >= 2 and index < b.shape[0]:
            row = b[index].reshape(-1)[:4]
            row = row if isinstance(row, np.ndarray) else row.float().cpu().numpy()
            box = [float(v) for v in row]
    if score < min_score:
        return Sam3Result(found=False, score=score, box=box,
                          reason=f"top score {score:.3f} is below min_score {min_score:.3f}")

    mask = (m[index].float() > 0).cpu().numpy()  # one H x W bool mask
    if mask.ndim != 2 or not mask.any():
        return Sam3Result(found=False, score=score, box=box, reason="SAM3 returned an empty mask")
    return Sam3Result(found=True, score=score, box=box,
                      mask_png_base64=_stock._encode_mask_png(mask),
                      mask_shape=[int(mask.shape[0]), int(mask.shape[1])])


def _select_top_checked(*, masks, scores, boxes, min_score: float):
    new = _select_top_gpu(masks=masks, scores=scores, boxes=boxes, min_score=min_score)
    old = _stock_select_top(masks=masks, scores=scores, boxes=boxes, min_score=min_score)
    a, b = new.to_dict(), old.to_dict()
    if a.keys() != b.keys() or any(
        (abs(a[k] - b[k]) > 1e-6 if isinstance(a[k], float) else a[k] != b[k]) for k in a if k != "box"
    ) or (a.get("box") is not None and not np.allclose(a["box"], b["box"], atol=1e-4)):
        raise AssertionError(f"top-1 selection differs from the stock path: new={a} old={b}")
    return new


_stock.Sam3Facade._select_top = staticmethod(
    _select_top_checked if os.environ.get("RS_SAM3_TOP1_CHECK") == "1" else _select_top_gpu)


if __name__ == "__main__":
    _stock.main()
