"""Find the best rectangular platform shapes for a build area or a target speed.

Top speed in 2.1 depends on thrust and foundation weight only. So the search fixes the tiles you need for buildings and
tries every width and thruster count, with the shortest platform that fits them.
"""

import math
from dataclasses import dataclass

from src.space_platform.physics import (
    DEFAULT_THRUSTER,
    HUB_SIZE,
    THRUSTERS,
    Design,
    Motion,
    Rules,
)

# Whole rows of tiles mean shapes with the same build area differ slightly in size. Shapes this close to the lightest
# count as equally light, so the narrowest one wins rather than one that saves a tile or two
TILE_SLACK = 1.02
# The compact design is the narrowest one that keeps this much of the best speed
COMPACT_SPEED_SHARE = 0.9


@dataclass(frozen=True)
class Constraints:
    """What a platform has to satisfy."""

    usable_tiles: int = 0  # tiles needed besides the hub and thrusters
    quality: int = 0
    fill: float = 1.0
    edge_margin: int = 2  # tiles of the south edge kept free of thrusters
    max_width: int = 60
    min_length: int = HUB_SIZE
    max_thrusters: int | None = None
    thruster: str = DEFAULT_THRUSTER


@dataclass(frozen=True)
class Candidate:
    """A design and its top speed in km/s."""

    design: Design
    top_speed: float


def _candidate(c: Constraints, width: int, thrusters: int, rules: Rules) -> Candidate:
    """The shortest platform of a given width and thruster count with enough room."""
    kind = THRUSTERS[c.thruster]
    tiles = c.usable_tiles + HUB_SIZE**2 + thrusters * kind.tiles
    length = max(c.min_length, kind.min_platform_length, math.ceil(tiles / width))
    design = Design(width, length, thrusters, c.quality, c.fill, c.thruster)
    return Candidate(design, Motion(design, rules).top_speed)


def candidates(c: Constraints, rules: Rules = Rules.WEIGHT_DRAG) -> list[Candidate]:
    """Every width and thruster count that fits the constraints, narrowest first."""
    found = []
    for width in range(HUB_SIZE, c.max_width + 1):
        most = THRUSTERS[c.thruster].max_in_row(width, c.edge_margin)
        if c.max_thrusters is not None:
            most = min(most, c.max_thrusters)
        found += [_candidate(c, width, n, rules) for n in range(1, most + 1)]
    if not found:
        raise ValueError("No platform fits: allow a wider platform or a smaller edge margin")
    return found


def best_by(options: list[Candidate], attribute: str) -> list[Candidate]:
    """The fastest candidate for each value of a design attribute, in increasing order of it."""
    best: dict[int, Candidate] = {}
    for cand in options:
        key = getattr(cand.design, attribute)
        if key not in best or cand.top_speed > best[key].top_speed:
            best[key] = cand
    return [best[k] for k in sorted(best)]


def fastest(options: list[Candidate]) -> Candidate:
    """The candidate with the highest top speed."""
    return max(options, key=lambda cand: cand.top_speed)


def compact(options: list[Candidate]) -> Candidate:
    """The narrowest candidate that keeps most of the best speed, which has fewer asteroids to deal with."""
    enough = COMPACT_SPEED_SHARE * fastest(options).top_speed
    narrowest = min(cand.design.width for cand in options if cand.top_speed >= enough)
    return fastest([cand for cand in options if cand.design.width == narrowest])


def smallest_for_speed(options: list[Candidate], target_speed: float) -> Candidate | None:
    """The candidate with the fewest thrusters, then the least foundation, that reaches a speed. None if none does."""
    reaching = [cand for cand in options if cand.top_speed >= target_speed]
    if not reaching:
        return None
    fewest = min(cand.design.thrusters for cand in reaching)
    reaching = [cand for cand in reaching if cand.design.thrusters == fewest]
    light = TILE_SLACK * min(cand.design.tiles for cand in reaching)
    return min((cand for cand in reaching if cand.design.tiles <= light), key=lambda cand: cand.design.width)
