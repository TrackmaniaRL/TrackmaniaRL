from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_neural_gif_is_bounded_looping_and_has_no_private_metadata() -> None:
    path = ROOT / "docs/assets/trackmaniarl-neural-flow.gif"
    assert path.stat().st_size < 10 * 1024**2
    with Image.open(path) as image:
        assert image.size == (400, 225)
        assert image.n_frames == 1263
        assert image.info["loop"] == 0
        duration = 0
        for index in range(image.n_frames):
            image.seek(index)
            assert not {"comment", "exif", "xmp", "icc_profile"} & image.info.keys()
            assert not image.getexif()
            assert image.info["duration"] in {30, 40}
            duration += image.info["duration"]
        assert duration == 42100
