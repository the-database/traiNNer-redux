from pathlib import Path

import msgspec
import pytest
from traiNNer.utils.options import yaml_load
from traiNNer.utils.redux_options import ValOptions

TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "options/_templates/train/SPAN/SPAN_S_fidelity.yml"
)


def decode_val(tile_size: int, tile_overlap: int) -> ValOptions:
    yaml = (
        "val_enabled: true\n"
        "save_img: false\n"
        f"tile_size: {tile_size}\n"
        f"tile_overlap: {tile_overlap}\n"
    )
    return msgspec.yaml.decode(yaml, type=ValOptions, strict=True)


@pytest.mark.parametrize(("tile_size", "tile_overlap"), [(64, 64), (64, 100)])
def test_overlap_not_smaller_than_tile_is_rejected(
    tile_size: int, tile_overlap: int
) -> None:
    with pytest.raises(msgspec.ValidationError) as exc_info:
        decode_val(tile_size, tile_overlap)
    message = str(exc_info.value)
    assert f"tile_overlap ({tile_overlap})" in message
    assert f"tile_size ({tile_size})" in message


@pytest.mark.parametrize("tile_overlap", [-8, -32])
def test_negative_overlap_is_rejected(tile_overlap: int) -> None:
    # A negative overlap leaves gaps between tiles with a blend weight of 0,
    # which made the validation output NaN.
    with pytest.raises(msgspec.ValidationError, match=r">= 0.*tile_overlap"):
        decode_val(64, tile_overlap)


@pytest.mark.parametrize(
    ("tile_size", "tile_overlap"),
    [
        (64, 8),  # tiling on, valid overlap
        (64, 63),  # largest valid overlap
        (0, 8),  # tiling off, overlap unused
        (0, 100),  # tiling off, overlap unused even if larger
    ],
)
def test_valid_or_unused_overlap_is_accepted(tile_size: int, tile_overlap: int) -> None:
    val = decode_val(tile_size, tile_overlap)
    assert val.tile_size == tile_size
    assert val.tile_overlap == tile_overlap


def test_full_config_load_rejects_overlap(tmp_path: Path) -> None:
    contents = TEMPLATE.read_text(encoding="utf-8")
    assert "tile_size: 0" in contents
    config = tmp_path / "config.yml"
    config.write_text(
        contents.replace("tile_size: 0", "tile_size: 8", 1), encoding="utf-8"
    )
    with pytest.raises(msgspec.ValidationError, match=r"tile_overlap \(8\).*\$\.val"):
        yaml_load(str(config))
