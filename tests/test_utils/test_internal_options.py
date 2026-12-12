"""ReduxOptions fields that the code fills in (auto_resume, rank, ...) can't be
set in a config, where they used to be silently overwritten, and the schema
doesn't offer them."""

import json
from pathlib import Path

import pytest
from traiNNer.utils.options import yaml_load
from traiNNer.utils.redux_options import INTERNAL_FIELDS, ReduxOptions

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "options" / "_templates" / "train" / "SPAN" / "SPAN_S_fidelity.yml"


def test_internal_fields_are_fields() -> None:
    assert INTERNAL_FIELDS <= set(ReduxOptions.__struct_fields__)


@pytest.mark.parametrize(
    ("key", "value"), [("auto_resume", "true"), ("start_iter", "1000"), ("rank", "1")]
)
def test_internal_field_in_a_config_is_rejected(
    tmp_path: Path, key: str, value: str
) -> None:
    config = tmp_path / "config.yml"
    config.write_text(
        TEMPLATE.read_text(encoding="utf-8") + f"\n{key}: {value}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=rf"sets {key}, which can.t"):
        yaml_load(str(config))


def test_template_loads() -> None:
    opt, _ = yaml_load(str(TEMPLATE))
    assert opt.auto_resume is None


def test_schema_leaves_internal_fields_out() -> None:
    schema = json.loads(
        (REPO / "schemas" / "redux-config.schema.json").read_text(encoding="utf-8")
    )
    properties = schema["$defs"]["ReduxOptions"]["properties"]
    assert "train" in properties
    assert not INTERNAL_FIELDS & properties.keys()
