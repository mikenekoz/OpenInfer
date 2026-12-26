"""Ops that are only declared: enough to trace a model with."""

import tempfile
from pathlib import Path

import openinfer as oi

_FILES = tempfile.TemporaryDirectory()


def source(signature, *options, attrs="", name="made_up"):
    path = Path(_FILES.name) / f"{name}.cu"
    strings = ", ".join(f'"{s}"' for s in (signature, *options))
    path.write_text(f"#include <nothing.h>\nOI_OP({strings})\n" + (f"OI_ATTRS {{ {attrs} }};\n" if attrs else ""))
    return path


def declare(name, signature, *options, attrs="", **types):
    return oi.op(source(signature, *options, attrs=attrs, name=name), **types)
