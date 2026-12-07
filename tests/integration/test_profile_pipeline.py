from __future__ import annotations

from wsi_patching.core import PatchExtractor, WSIGrid
from wsi_patching.writers import NumpyStreamWriter


def test_stream_profile_reports_every_stage(synthetic_slide):
    path, slide_id = synthetic_slide
    p = (
        WSIGrid(slides=[path], resolution=0, unit="level", use_gpu=False)
        .then(PatchExtractor(tile_size=128, stride=128, max_batch_size=4))
        .to(NumpyStreamWriter(layout="NHWC"))
    )
    list(p.stream(profile=True))

    prof = p.get_profile()
    assert {k: v["yields"] for k, v in prof["by_stage"].items()} == {"WSIGrid": 1, "PatchExtractor": 4}
    assert prof["by_slide"][slide_id].keys() == prof["by_stage"].keys()
    assert all(v["wall_time_sec"] > 0 for v in prof["by_stage"].values())
