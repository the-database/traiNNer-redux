import inspect
import typing
from collections.abc import Callable
from inspect import signature

from torch import nn
from traiNNer.archs import ARCH_REGISTRY, SPANDREL_REGISTRY
from traiNNer.archs.arch_info import DEPRECATED_ARCHS
from traiNNer.utils.misc import is_json_compatible

EXCLUDE_BENCHMARK_ARCHS = {
    "artcnn",
    "dct",
    "eimn",
    "hat",
    "swinir",
    "swin2sr",
    "lmlt",
    "vggfeatureextractor",
}
FILTERED_REGISTRY = [
    (name, arch)
    for name, arch in list(SPANDREL_REGISTRY) + list(ARCH_REGISTRY)
    if name not in EXCLUDE_BENCHMARK_ARCHS and name not in DEPRECATED_ARCHS
]


def function_to_markdown(func: Callable, header: str) -> str:
    # Start building the Markdown output
    md = [f"#### {header}", ""]

    try:
        sig = signature(func)
        md.append("")
        md.append("```yaml")
        md.append(f"type: {header}")
        for param_name, param in sig.parameters.items():
            pd = param.default
            # print(header, param_name, pd)
            if param_name == "scale":
                continue
            if isinstance(pd, tuple):
                pd = list(pd)
            elif isinstance(pd, bool):
                pd = str(pd).lower()
            elif pd is None:
                pd = "~"
            if param_name == "self" or not is_json_compatible(pd):
                print("skip", param_name, pd)
                continue
            param_doc = (
                f"{param_name}: {pd}"
                if pd is not param.empty
                else f"{param_name}: {param.annotation}"
            )

            md.append(f"{param_doc}")
        md.append("```")
    except Exception as e:  # noqa: BLE001 - document what we can, skip the rest
        print(e)
        md.append("No parameter information available.")

    # Join the Markdown lines into a single string
    return "\n".join(md)


def class_to_markdown(cls: type, header: str) -> str:
    """
    Converts a Python class's docstring and its parameters' docstrings into Markdown format.

    Args:
        cls (type): The class to document.

    Returns:
        str: A string containing the Markdown documentation for the class.
    """

    # Document the `__init__` method if available
    init_method = getattr(cls, "__init__", None)
    assert init_method is not None
    return function_to_markdown(init_method, header)


def arch_class_name(arch: Callable | type) -> str:
    """Name of the class an arch builds, used to group the docs.

    Read from the factory's return annotation where it names a class, so
    documenting an arch doesn't build it (or need its optional dependencies).
    """
    if not inspect.isfunction(arch):
        return arch.__name__
    try:
        ret = typing.get_type_hints(arch).get("return")
    except NameError:
        # A quoted annotation naming a class from an optional dependency.
        ret = signature(arch).return_annotation
    if isinstance(ret, str):
        return ret.rsplit(".", 1)[-1]
    if isinstance(ret, type) and ret is not nn.Module:
        return ret.__name__
    # The class depends on the arguments (e.g. realcugan's scale), so build it.
    return arch(scale=4).__class__.__name__


def callable_to_markdown(callable: Callable | type, header: str) -> str:
    if inspect.isfunction(callable):
        return function_to_markdown(callable, header)
    assert isinstance(callable, type)
    return class_to_markdown(callable, header)


documented_archs = set()

discriminators = {
    "dunet",
    "metagan2",
    "multiscalepatchgandiscriminatorsn",
    "patchgandiscriminatorsn",
    "unetdiscriminatorsn",
    "vggstylediscriminator",
}

g_docs = {}
d_docs = {}

if __name__ == "__main__":
    output_path = "docs/source/arch_reference.md"

    for _, arch in FILTERED_REGISTRY:
        cls_key = arch_class_name(arch)
        doc = d_docs if cls_key.lower() in discriminators else g_docs

        if cls_key not in doc:
            doc[cls_key] = {}

        arch_key = arch.__name__.lower()
        print(arch_key)
        markdown = callable_to_markdown(arch, arch_key)
        doc[cls_key][arch_key] = markdown

    with open(output_path, "w") as fout:
        fout.write("# Architecture reference\n")
        fout.write(
            "This page lists all available parameters for each architecture in traiNNer-redux. While the default configs use the official defaults and shouldn't need to be modified by most users, advanced users may wish to inspect or modify architectures to train to their liking. Please keep in mind that changing parameters for generator architectures can affect compatibility with using pretrain models.\n"
        )
        fout.write("## Generator architectures (`network_g`)\n")
        for arch_group, doc_dict in sorted(g_docs.items()):
            fout.write(f"### {arch_group}\n")
            for _, arch_md in sorted(doc_dict.items()):
                fout.write(f"{arch_md}\n")

        fout.write("## Discriminator architectures (`network_d`)\n")
        for arch_group, doc_dict in sorted(d_docs.items()):
            fout.write(f"### {arch_group}\n")
            for _, arch_md in sorted(doc_dict.items()):
                fout.write(f"{arch_md}\n")
