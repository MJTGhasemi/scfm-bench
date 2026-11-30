"""The split record: which barcodes are train, val and test."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


class SplitError(ValueError):
    """Raised when a split is empty or leaks cells between sides."""


@dataclass(frozen=True)
class Split:
    """Barcodes for each side of a split. Validated on construction.

    Raises:
        SplitError: if a side is empty, repeats a barcode, or shares one with another side.
    """

    name: str
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def __post_init__(self) -> None:
        sides = {"train": self.train, "val": self.val, "test": self.test}
        for side, barcodes in sides.items():
            if not barcodes:
                raise SplitError(f"split {self.name!r}: {side} is empty")
            if len(set(barcodes)) != len(barcodes):
                raise SplitError(f"split {self.name!r}: {side} repeats a barcode")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared = set(sides[a]) & set(sides[b])
            if shared:
                raise SplitError(
                    f"split {self.name!r}: {len(shared)} barcodes appear in both {a} and {b}, "
                    f"for example {sorted(shared)[:3]}"
                )

    def sha256(self) -> str:
        """Hash of the split contents, independent of barcode order within a side."""
        digest = hashlib.sha256()
        for side in (self.train, self.val, self.test):
            digest.update("\n".join(sorted(side)).encode())
            digest.update(b"\x00")
        return digest.hexdigest()
