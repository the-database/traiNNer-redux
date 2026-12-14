import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from traiNNer.archs import ARCH_REGISTRY, SPANDREL_REGISTRY, TESTARCH_REGISTRY
from traiNNer.archs.arch_info import (
    ALL_ARCHS,
    DEPRECATED_ARCHS,
    arch_folder_name,
    template_filename,
)
from traiNNer.utils.options import (
    ConfigKind,
    assert_not_using_template,
    create_config,
    list_variants,
    yaml_load,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A minimal repo root containing only the SPAN templates."""
    for kind in ("train", "test", "onnx"):
        shutil.copytree(
            REPO_ROOT / "options/_templates" / kind / "SPAN",
            tmp_path / "options/_templates" / kind / "SPAN",
        )
    return tmp_path


def test_every_variant_has_all_training_templates() -> None:
    missing = [
        f"{arch_folder_name(arch)}/{template_filename(variant, otf, fromscratch)}"
        for arch in ALL_ARCHS
        for variant in arch["names"]
        if variant.lower() not in DEPRECATED_ARCHS
        for otf in (False, True)
        for fromscratch in (False, True)
        if not (
            REPO_ROOT
            / "options/_templates/train"
            / arch_folder_name(arch)
            / template_filename(variant, otf, fromscratch)
        ).is_file()
    ]
    assert missing == []


def test_deprecated_archs_have_no_training_templates() -> None:
    leftover = [
        f"{arch_folder_name(arch)}/{template_filename(variant, otf, fromscratch)}"
        for arch in ALL_ARCHS
        for variant in arch["names"]
        if variant.lower() in DEPRECATED_ARCHS
        for otf in (False, True)
        for fromscratch in (False, True)
        if (
            REPO_ROOT
            / "options/_templates/train"
            / arch_folder_name(arch)
            / template_filename(variant, otf, fromscratch)
        ).is_file()
    ]
    assert leftover == []


def test_deprecated_archs_are_still_registered() -> None:
    # Deprecated archs must keep loading so existing models still work.
    variants = {n.lower() for arch in ALL_ARCHS for n in arch["names"]}
    for name, reason in DEPRECATED_ARCHS.items():
        assert reason
        assert name in variants
        assert (
            name in SPANDREL_REGISTRY
            or name in ARCH_REGISTRY
            or name in TESTARCH_REGISTRY
        )


@pytest.mark.parametrize("variant", sorted(DEPRECATED_ARCHS))
def test_new_rejects_deprecated_variant(root: Path, variant: str) -> None:
    with pytest.raises(ValueError, match="is deprecated"):
        create_config(root, variant.upper())
    assert not (root / "options/train").exists()


def test_variant_list_hides_deprecated_archs() -> None:
    listed = {
        name.strip()
        for line in list_variants().splitlines()
        for name in line.split(":", 1)[1].split(",")
    }
    assert listed.isdisjoint(DEPRECATED_ARCHS)


def test_variant_names_are_unique_case_insensitively() -> None:
    names = [n.lower() for arch in ALL_ARCHS for n in arch["names"]]
    assert len(names) == len(set(names))


def test_creates_config_with_name_and_scale(root: Path) -> None:
    out = create_config(root, "SPAN_s", scale=2, name="2x_test")

    assert out == root / "options/train/SPAN/2x_test.yml"
    template = (root / "options/_templates/train/SPAN/SPAN_S_fidelity.yml").read_text()
    created = out.read_text().splitlines()
    assert created[0] == (
        "# Created from options/_templates/train/SPAN/SPAN_S_fidelity.yml "
        "by train.py --new"
    )
    # Only the name and scale lines differ; the scale comment is kept.
    changed = [
        (a, b)
        for a, b in zip(template.splitlines(), created[1:], strict=True)
        if a != b
    ]
    assert changed == [
        ("name: 4x_SPAN_S", "name: 2x_test"),
        ("scale: 4  # 1, 2, 3, 4, 8", "scale: 2  # 1, 2, 3, 4, 8"),
    ]

    opt, _ = yaml_load(str(out))
    assert opt.name == "2x_test"
    assert opt.scale == 2


@pytest.mark.parametrize(
    ("gan", "otf", "template"),
    [
        (False, False, "SPAN_fidelity.yml"),
        (True, False, "SPAN_gan.yml"),
        (False, True, "SPAN_OTF_fidelity.yml"),
        (True, True, "SPAN_OTF_gan.yml"),
    ],
)
def test_gan_and_otf_select_template(
    root: Path, gan: bool, otf: bool, template: str
) -> None:
    out = create_config(root, "span", name="test", gan=gan, otf=otf)
    assert template in out.read_text().splitlines()[0]
    opt, _ = yaml_load(str(out))
    assert opt.high_order_degradation == otf


def test_default_name_follows_scale(root: Path) -> None:
    out = create_config(root, "span", scale=2, otf=True, gan=True)
    assert out.name == "2x_SPAN_OTF_finetune.yml"


def test_rejects_unsupported_scale(root: Path) -> None:
    with pytest.raises(ValueError, match="does not support scale 5"):
        create_config(root, "span", scale=5)


def test_unknown_variant_suggests_close_matches(root: Path) -> None:
    with pytest.raises(ValueError, match="Did you mean: span_s"):
        create_config(root, "spn_s")


def test_rejects_names_with_paths(root: Path) -> None:
    with pytest.raises(ValueError, match="Invalid name"):
        create_config(root, "span", name="../escape")


def test_does_not_overwrite(root: Path) -> None:
    create_config(root, "span", name="test")
    with pytest.raises(FileExistsError):
        create_config(root, "span", name="test")


@pytest.mark.parametrize(
    ("kind", "script"), [("test", "test.py"), ("onnx", "convert_to_onnx.py")]
)
def test_creates_test_and_onnx_configs(
    root: Path, kind: ConfigKind, script: str
) -> None:
    out = create_config(root, "SPAN_s", kind, scale=2, name="2x_test")

    assert out == root / "options" / kind / "SPAN/2x_test.yml"
    template = (root / "options/_templates" / kind / "SPAN/SPAN_S.yml").read_text(
        encoding="utf-8"
    )
    created = out.read_text(encoding="utf-8").splitlines()
    assert created[0] == (
        f"# Created from options/_templates/{kind}/SPAN/SPAN_S.yml by {script} --new"
    )
    changed = [
        (a, b)
        for a, b in zip(template.splitlines(), created[1:], strict=True)
        if a != b
    ]
    assert changed == [
        ("name: 4x_SPAN_S", "name: 2x_test"),
        ("scale: 4  # 1, 2, 3, 4, 8", "scale: 2  # 1, 2, 3, 4, 8"),
    ]

    opt, _ = yaml_load(str(out))
    assert opt.name == "2x_test"
    assert opt.scale == 2
    assert (opt.onnx is not None) == (kind == "onnx")


@pytest.mark.parametrize("kind", ["test", "onnx"])
def test_test_and_onnx_reject_gan_and_otf(root: Path, kind: ConfigKind) -> None:
    with pytest.raises(ValueError, match="only used for training configs"):
        create_config(root, "span", kind, gan=True)
    with pytest.raises(ValueError, match="only used for training configs"):
        create_config(root, "span", kind, otf=True)
    assert not (root / "options" / kind).exists()


@pytest.mark.parametrize("kind", ["test", "onnx"])
def test_test_and_onnx_unknown_variant(root: Path, kind: ConfigKind) -> None:
    with pytest.raises(ValueError, match="Did you mean: span_s"):
        create_config(root, "spn_s", kind)


@pytest.mark.parametrize("kind", ["test", "onnx"])
def test_test_and_onnx_do_not_overwrite(root: Path, kind: ConfigKind) -> None:
    out = create_config(root, "span", kind, name="test")
    out.write_text("edited")
    with pytest.raises(FileExistsError):
        create_config(root, "span", kind, name="test")
    assert out.read_text() == "edited"


@pytest.mark.parametrize(
    ("template", "command"),
    [
        ("train/SPAN/SPAN_S_fidelity.yml", "train.py --new span_s --name"),
        ("train/SPAN/SPAN_S_OTF_gan.yml", "train.py --new span_s --otf --gan --name"),
        ("test/SPAN/SPAN_S.yml", "test.py --new span_s --name"),
        ("onnx/SPAN/SPAN_S.yml", "convert_to_onnx.py --new span_s --name"),
    ],
)
def test_using_template_suggests_new_command(
    template: str, command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = REPO_ROOT / "options/_templates" / template
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["script.py", "-opt", str(path)])
    with pytest.raises(RuntimeError) as e:
        assert_not_using_template(str(path))
    assert f"python {command} my_model" in str(e.value)


@pytest.mark.parametrize(
    "template",
    [
        # Templates that aren't named after a variant --new accepts.
        "train/DocRes/DocRes_fidelity.yml",
        "train/HEART/HEART_OTF_gan.yml",
        "train/NERVE/NERVE_fidelity.yml",
        "onnx/HEART/HEART.yml",
        "onnx/NERVE/NERVE.yml",
    ],
)
def test_using_template_without_variant_suggests_copy_only(
    template: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = REPO_ROOT / "options/_templates" / template
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["script.py", "-opt", str(path)])
    with pytest.raises(RuntimeError) as e:
        assert_not_using_template(str(path))
    message = str(e.value)
    assert "--new" not in message
    assert "Copy the template to another folder first" in message
    assert f"custom_{path.name}" in message


# The modules convert_to_onnx.py imports from the onnx extra.
ONNX_EXTRA_MODULES = (
    "onnx",
    "onnxruntime",
    "onnxconverter_common",
    "onnxslim",
    "modelopt",
)


@pytest.mark.parametrize(
    ("script", "group_title"),
    [
        ("test.py", "create a new test config"),
        ("convert_to_onnx.py", "create a new ONNX conversion config"),
    ],
)
def test_script_offers_new_for_its_config_kind(script: str, group_title: str) -> None:
    if script == "convert_to_onnx.py":
        missing = [m for m in ONNX_EXTRA_MODULES if importlib.util.find_spec(m) is None]
        if missing:
            pytest.skip(f"onnx extra not installed: {', '.join(missing)}")
    # Run from the repo root, as users do: check_dependencies reads pyproject.toml
    # from the working directory.
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / script), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert f"{group_title}:" in result.stdout
    assert "--gan" not in result.stdout
    assert "--auto_resume" not in result.stdout
