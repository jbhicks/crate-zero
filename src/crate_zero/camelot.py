"""Camelot wheel harmonic mixing helpers."""

from __future__ import annotations

from dataclasses import dataclass


# Pitch-class index: C=0 ... B=11
_MAJOR_CAMELOT = {
    0: "8B",   # C
    1: "3B",   # C# / Db
    2: "10B",  # D
    3: "5B",   # D# / Eb
    4: "12B",  # E
    5: "7B",   # F
    6: "2B",   # F# / Gb
    7: "9B",   # G
    8: "4B",   # G# / Ab
    9: "11B",  # A
    10: "6B",  # A# / Bb
    11: "1B",  # B
}

_MINOR_CAMELOT = {
    0: "5A",   # C
    1: "12A",  # C#
    2: "7A",   # D
    3: "2A",   # D#
    4: "9A",   # E
    5: "4A",   # F
    6: "11A",  # F#
    7: "6A",   # G
    8: "1A",   # G#
    9: "8A",   # A
    10: "3A",  # A#
    11: "10A", # B
}

_CAMELOT_TO_TONIC = {
    "1A": (8, "minor"),
    "1B": (11, "major"),
    "2A": (3, "minor"),
    "2B": (6, "major"),
    "3A": (10, "minor"),
    "3B": (1, "major"),
    "4A": (5, "minor"),
    "4B": (8, "major"),
    "5A": (0, "minor"),
    "5B": (3, "major"),
    "6A": (7, "minor"),
    "6B": (10, "major"),
    "7A": (2, "minor"),
    "7B": (5, "major"),
    "8A": (9, "minor"),
    "8B": (0, "major"),
    "9A": (4, "minor"),
    "9B": (7, "major"),
    "10A": (11, "minor"),
    "10B": (2, "major"),
    "11A": (6, "minor"),
    "11B": (9, "major"),
    "12A": (1, "minor"),
    "12B": (4, "major"),
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

ALL_CAMELOT_KEYS = tuple(f"{n}{m}" for n in range(1, 13) for m in ("A", "B"))


@dataclass(frozen=True)
class CamelotKey:
    number: int
    mode: str  # "A" minor, "B" major

    @property
    def code(self) -> str:
        return f"{self.number}{self.mode}"

    @property
    def is_minor(self) -> bool:
        return self.mode == "A"

    def __str__(self) -> str:
        return self.code


def parse_camelot(value: str) -> CamelotKey:
    key = value.strip().upper()
    if len(key) < 2 or key[-1] not in {"A", "B"}:
        raise ValueError(f"invalid Camelot key: {value}")
    number = int(key[:-1])
    if number < 1 or number > 12:
        raise ValueError(f"invalid Camelot key: {value}")
    return CamelotKey(number=number, mode=key[-1])


def wrap_number(number: int) -> int:
    return ((number - 1) % 12) + 1


def compatible_keys(key: str | CamelotKey) -> list[str]:
    """Same key, ±1 wheel step, and relative major/minor."""

    parsed = parse_camelot(key) if isinstance(key, str) else key
    relative_mode = "B" if parsed.mode == "A" else "A"
    keys = [
        parsed.code,
        f"{wrap_number(parsed.number - 1)}{parsed.mode}",
        f"{wrap_number(parsed.number + 1)}{parsed.mode}",
        f"{parsed.number}{relative_mode}",
    ]
    # Preserve order, drop duplicates.
    seen: set[str] = set()
    ordered: list[str] = []
    for item in keys:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def is_compatible(a: str, b: str) -> bool:
    return parse_camelot(b).code in compatible_keys(a)


def camelot_distance(a: str, b: str) -> int:
    """Minimum wheel steps treating relative major/minor as distance 0 extra."""

    ka, kb = parse_camelot(a), parse_camelot(b)
    if ka.code == kb.code:
        return 0
    if ka.number == kb.number:
        return 0  # relative major/minor
    delta = abs(ka.number - kb.number)
    wheel = min(delta, 12 - delta)
    if ka.mode != kb.mode:
        # Change mode then walk, or walk then change mode.
        return wheel  # relative of a neighbor is still a harmonic neighbor-ish
    return wheel


def key_to_camelot(tonic_pc: int, mode: str) -> str:
    pc = int(tonic_pc) % 12
    if mode.lower().startswith("min"):
        return _MINOR_CAMELOT[pc]
    return _MAJOR_CAMELOT[pc]


def camelot_to_tonic(key: str) -> tuple[int, str]:
    code = parse_camelot(key).code
    return _CAMELOT_TO_TONIC[code]


def camelot_to_label(key: str) -> str:
    pc, mode = camelot_to_tonic(key)
    name = NOTE_NAMES[pc]
    quality = "minor" if mode == "minor" else "major"
    return f"{name} {quality}"


def midi_tonic(key: str, octave: int = 3) -> int:
    pc, _mode = camelot_to_tonic(key)
    return 12 * (octave + 1) + pc
