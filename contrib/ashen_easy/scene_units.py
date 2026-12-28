"""scene_units -- units/conventions helpers split out of scene_easy
(wave33 cold-import RAM).  Loaded lazily via scene_easy.__getattr__
on first use; every name is re-exported from scene_easy unchanged,
so ``scene_easy.to_metres`` etc. behave exactly as before.  The
make_scene hero path never loads this module.
"""
from __future__ import annotations

import math

try:
    from .scene_easy import (COLORS, LIGHTING_PRESETS,
                             MATERIAL_PRESETS, SHAPES, VIEW_PRESETS,
                             EasyError, _finite_number, _unknown, _vec3)
except ImportError:  # scene_easy imported as a top-level module
    from scene_easy import (COLORS, LIGHTING_PRESETS,
                            MATERIAL_PRESETS, SHAPES, VIEW_PRESETS,
                            EasyError, _finite_number, _unknown, _vec3)


# --------------------------------------------------------------------------
# Units & conventions -- the one place agents can read them as data.
# Lengths are metres, angles degrees, times seconds, world is Z-up and
# the ground top is z=0 (an item's ``at`` is its base, in metres).
# --------------------------------------------------------------------------
UNITS = {
    "length": "metres",
    "angle": "degrees",
    "time": "seconds",
    "up_axis": "z",
    "ground_z": 0.0,
    "position": "base of the object, [x, y, z] in metres",
    "rotation": "[x, y, z] in degrees",
}

_LENGTH_TO_METRES = {"mm": 0.001, "millimetre": 0.001, "millimetres": 0.001,
                     "cm": 0.01, "centimetre": 0.01, "centimetres": 0.01,
                     "m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0,
                     "meters": 1.0, "km": 1000.0, "kilometre": 1000.0,
                     "kilometres": 1000.0, "in": 0.0254, "inch": 0.0254,
                     "inches": 0.0254, "ft": 0.3048, "foot": 0.3048,
                     "feet": 0.3048}
_TIME_TO_SECONDS = {"ms": 0.001, "millisecond": 0.001, "milliseconds": 0.001,
                    "s": 1.0, "second": 1.0, "seconds": 1.0,
                    "min": 60.0, "minute": 60.0, "minutes": 60.0,
                    "h": 3600.0, "hour": 3600.0, "hours": 3600.0}


def conventions():
    """Units/conventions as a plain dict (a copy; mutating it is safe)."""
    return dict(UNITS)


def to_metres(value, unit="m"):
    """Convert a length to metres: to_metres(250, 'cm') == 2.5."""
    key = str(unit).strip().lower()
    if key not in _LENGTH_TO_METRES:
        raise _unknown("length unit", unit, _LENGTH_TO_METRES)
    return _finite_number(value, "length", "to_metres(2.5, 'm')") \
        * _LENGTH_TO_METRES[key]


def from_metres(value, unit="cm"):
    """Convert metres to another length unit: from_metres(2.5, 'cm') == 250."""
    key = str(unit).strip().lower()
    if key not in _LENGTH_TO_METRES:
        raise _unknown("length unit", unit, _LENGTH_TO_METRES)
    return _finite_number(value, "length in metres", "from_metres(2.5, 'cm')") \
        / _LENGTH_TO_METRES[key]


def to_degrees(value, unit="rad"):
    """Convert an angle to degrees (unit: 'rad', 'deg' or 'turn')."""
    v = _finite_number(value, "angle", "to_degrees(1.57, 'rad')")
    key = str(unit).strip().lower()
    if key in ("deg", "degree", "degrees"):
        return v
    if key in ("rad", "radian", "radians"):
        return math.degrees(v)
    if key in ("turn", "turns", "rev", "revolution", "revolutions"):
        return v * 360.0
    raise _unknown("angle unit", unit, ("deg", "rad", "turn"))


def to_radians(degrees):
    """Convert degrees (the angle unit everywhere here) to radians."""
    return math.radians(_finite_number(degrees, "angle in degrees",
                                       "to_radians(90)"))


def to_seconds(value, unit="s", fps=24.0):
    """Convert a duration to seconds; unit 'frames' needs fps (default 24)."""
    v = _finite_number(value, "duration", "to_seconds(48, 'frames', fps=24)")
    key = str(unit).strip().lower()
    if key in ("frame", "frames", "f"):
        rate = _finite_number(fps, "frames per second", "fps=24")
        if rate <= 0:
            raise EasyError(f"fps must be positive, got {fps!r}. Example: fps=24.",
                            code="E_BAD_FPS", what="bad fps", where="fps",
                            fix="pass a positive frame rate", try_this="fps=24")
        return v / rate
    if key not in _TIME_TO_SECONDS:
        raise _unknown("time unit", unit, tuple(_TIME_TO_SECONDS) + ("frames",))
    return v * _TIME_TO_SECONDS[key]


def up_vector():
    """World up: +Z. Ground top is z=0; bigger z is higher."""
    return (0.0, 0.0, 1.0)


def height_of(point):
    """Height above the ground (z=0) of an [x, y, z] point, in metres."""
    return _vec3(point, "point", "[0, 0, 1.5]")[2]


def y_up_to_z_up(point):
    """Convert a Y-up point (x right, y up, z toward viewer) to Z-up here.

    (x, y, z) -> (x, -z, y): the old up (y) becomes height (z), and the
    old toward-viewer axis becomes -y, so 'forward' stays forward.
    """
    x, y, z = _vec3(point, "Y-up point", "[1, 2, 3]")
    return (x, -z, y)


def lighting_presets():
    """Lighting preset vocabulary: every valid ``lighting=`` name, sorted.
    Each name builds via ``make_scene(..., lighting=name)``."""
    return sorted(LIGHTING_PRESETS)


def plain_english_names():
    """Every plain-English name an agent may use, by category.

    Shapes, colours, materials, lighting and camera views are ordinary
    lowercase words (no codes/abbreviations to memorise); unknown names
    raise a structured EasyError suggesting the closest valid word.
    """
    return {
        "shapes": list(SHAPES),
        "colors": sorted(COLORS),
        "materials": sorted(MATERIAL_PRESETS),
        "lighting": sorted(LIGHTING_PRESETS),
        "cameras": sorted(VIEW_PRESETS),
    }


