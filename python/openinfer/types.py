"""Element types: tensor dtypes and attrs scalar types.

Names match the Rust side (`openinfer_api::dtype::DType::name`, `AttrScalar::name`).
"""

from __future__ import annotations


class ScalarType:
    """A named element type. `tensor`: usable as a tensor dtype; `attr`: usable in attrs."""

    __slots__ = ("name", "tensor", "attr")

    def __init__(self, name: str, *, tensor: bool, attr: bool):
        self.name = name
        self.tensor = tensor
        self.attr = attr

    def __repr__(self) -> str:
        return f"oi.{self.name if self.name != 'bool' else 'bool_'}"


def _t(name: str, attr: bool = False) -> ScalarType:
    return ScalarType(name, tensor=True, attr=attr)


f32 = _t("f32", attr=True)
f16 = _t("f16")
bf16 = _t("bf16")
f8e4m3 = _t("f8e4m3")
f8e5m2 = _t("f8e5m2")
i8 = _t("i8")
u8 = _t("u8")
i32 = _t("i32", attr=True)
i64 = _t("i64", attr=True)
bool_ = _t("bool", attr=True)
f4e2m1 = _t("f4e2m1")
i4 = _t("i4")
u4 = _t("u4")
f8e8m0 = _t("f8e8m0")
# attrs-only scalars
u32 = ScalarType("u32", tensor=False, attr=True)
f64 = ScalarType("f64", tensor=False, attr=True)

DTYPES = (f32, f16, bf16, f8e4m3, f8e5m2, i8, u8, i32, i64, bool_, f4e2m1, i4, u4, f8e8m0)


def check_dtype(t: object, what: str) -> ScalarType:
    if not isinstance(t, ScalarType) or not t.tensor:
        raise TypeError(f"{what}: expected a tensor dtype such as oi.bf16, got {t!r}")
    return t


class Array:
    """A fixed-length array field in attrs: `oi.array(oi.i32, 3)` is `int32_t[3]`."""

    __slots__ = ("scalar", "length")

    def __init__(self, scalar: ScalarType, length: int):
        if not isinstance(scalar, ScalarType) or not scalar.attr:
            raise TypeError(f"array element must be an attrs scalar type, got {scalar!r}")
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise ValueError(f"array length must be a positive int, got {length!r}")
        self.scalar = scalar
        self.length = length

    def __repr__(self) -> str:
        return f"oi.array({self.scalar!r}, {self.length})"


def array(scalar: ScalarType, length: int) -> Array:
    return Array(scalar, length)


class Attrs:
    """The attrs layout of an op: ordered fields, laid out like a C struct.

    `oi.Attrs(eps=oi.f32, weight_offset_one=oi.i32)` is
    `struct { float eps; int32_t weight_offset_one; }`. Field order is argument order.
    """

    __slots__ = ("fields",)

    def __init__(self, **fields: ScalarType | Array):
        for name, ty in fields.items():
            if isinstance(ty, Array):
                continue
            if not isinstance(ty, ScalarType) or not ty.attr:
                raise TypeError(
                    f"attrs field {name!r}: expected one of oi.i32, oi.i64, oi.u32, oi.f32, oi.f64, "
                    f"oi.bool_ or oi.array(...), got {ty!r}"
                )
        self.fields: dict[str, ScalarType | Array] = dict(fields)

    def to_json(self) -> list:
        return [
            [name, [ty.scalar.name, ty.length] if isinstance(ty, Array) else ty.name]
            for name, ty in self.fields.items()
        ]

    def check(self, op: str, values: dict) -> dict:
        """Check values against the layout; returns them in field order."""
        missing = [n for n in self.fields if n not in values]
        extra = [n for n in values if n not in self.fields]
        if missing:
            raise TypeError(f"op {op!r}: attrs {missing} have no value")
        if extra:
            raise TypeError(f"op {op!r}: unknown attrs {extra} (declared: {list(self.fields)})")
        out = {}
        for name, ty in self.fields.items():
            v = values[name]
            if isinstance(ty, Array):
                if not isinstance(v, (list, tuple)) or len(v) != ty.length:
                    raise TypeError(f"op {op!r}: attr {name!r} must be a list of {ty.length} values, got {v!r}")
                out[name] = [_scalar(op, f"{name}[{i}]", ty.scalar, x) for i, x in enumerate(v)]
            else:
                out[name] = _scalar(op, name, ty, v)
        return out

    def __repr__(self) -> str:
        return "oi.Attrs(" + ", ".join(f"{n}={t!r}" for n, t in self.fields.items()) + ")"


_INT_RANGE = {"i32": (-(2**31), 2**31 - 1), "i64": (-(2**63), 2**63 - 1), "u32": (0, 2**32 - 1)}


def _scalar(op: str, name: str, ty: ScalarType, v: object):
    if ty.name == "bool":
        if not isinstance(v, bool):
            raise TypeError(f"op {op!r}: attr {name!r} must be a bool, got {v!r}")
        return v
    if isinstance(v, bool):
        raise TypeError(f"op {op!r}: attr {name!r} must be a number, got {v!r}")
    if ty.name in _INT_RANGE:
        if not isinstance(v, int):
            raise TypeError(f"op {op!r}: attr {name!r} must be an int, got {v!r}")
        lo, hi = _INT_RANGE[ty.name]
        if not lo <= v <= hi:
            raise ValueError(f"op {op!r}: attr {name!r} = {v} does not fit in {ty.name}")
        return v
    if not isinstance(v, (int, float)):
        raise TypeError(f"op {op!r}: attr {name!r} must be a number, got {v!r}")
    return float(v)
