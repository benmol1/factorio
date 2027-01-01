"""API routes for the space platform designer."""

from dataclasses import asdict, replace
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import AfterValidator, BaseModel, Field, model_validator

from src.quality.utils import NUM_TIERS
from src.space_platform.optimiser import (
    Candidate,
    Constraints,
    best_by,
    candidates,
    compact,
    fastest,
    smallest_for_speed,
)
from src.space_platform.physics import (
    DEFAULT_THRUSTER,
    HUB_SIZE,
    ROUTES,
    THRUSTERS,
    Design,
    Motion,
    Rules,
    asteroid_exposure,
    trip_time,
)

CURVE_POINTS = 81
# The curves run for this many time constants, by when a platform is within 0.1% of its top speed
CURVE_TIME_CONSTANTS = 4
SWEEP_MAX_WIDTH = 100
SWEEP_MAX_LENGTH = 200
MAX_SIZE = 1000

router = APIRouter(prefix="/api/platform")

Width = Annotated[int, Field(ge=HUB_SIZE, le=MAX_SIZE)]
Length = Annotated[int, Field(ge=HUB_SIZE, le=MAX_SIZE)]
Quality = Annotated[int, Field(ge=0, le=NUM_TIERS - 1)]
Fill = Annotated[float, Field(gt=0, le=1)]
Margin = Annotated[int, Field(ge=0, le=MAX_SIZE)]


def _known_thruster(key: str) -> str:
    if key not in THRUSTERS:
        raise ValueError(f"Unknown thruster '{key}'")
    return key


Thruster = Annotated[str, AfterValidator(_known_thruster)]


class DesignRequest(BaseModel):
    """One platform."""

    width: Width = 14
    length: Length = 60
    thrusters: Annotated[int, Field(ge=1)] = 3
    thruster: Thruster = DEFAULT_THRUSTER
    quality: Quality = 0
    fill: Fill = 1.0

    @model_validator(mode="after")
    def check_buildable(self):
        """Reject more thrusters than fit."""
        self.design()
        return self

    def design(self) -> Design:
        """As the design the physics takes."""
        return Design(**self.model_dump())


class EvaluateRequest(BaseModel):
    """Designs to compare. The width and length sweeps are for the first one."""

    designs: Annotated[list[DesignRequest], Field(min_length=1, max_length=4)]
    edge_margin: Margin = 2
    route: str = "nauvis-vulcanus"

    @model_validator(mode="after")
    def check_route(self):
        """Reject unknown routes."""
        if self.route not in ROUTES:
            raise ValueError(f"Unknown route '{self.route}'")
        return self


class OptimiseRequest(BaseModel):
    """What the optimiser should aim for, and its limits."""

    mode: Literal["area", "speed"] = "area"
    usable_tiles: Annotated[int, Field(ge=0, le=100_000)] = 700
    target_speed: Annotated[float, Field(gt=0)] = 200
    thruster: Thruster = DEFAULT_THRUSTER
    quality: Quality = 0
    fill: Fill = 1.0
    edge_margin: Margin = 2
    max_width: Annotated[int, Field(ge=HUB_SIZE, le=200)] = 60
    min_length: Length = HUB_SIZE
    max_thrusters: Annotated[int, Field(ge=1)] | None = None


def route_data() -> dict:
    """Route names and lengths for the frontend's dropdown."""
    return {key: {"name": r.name, "length": r.length} for key, r in ROUTES.items()}


def thruster_data() -> dict:
    """Thruster types for the frontend's dropdown and labels."""
    return {key: asdict(t) for key, t in THRUSTERS.items()}


def _trips(design: Design, motion: Motion) -> dict:
    """Time in seconds and fuel (and the same of oxidizer) for each route. Null where the platform can't get there."""
    times = {key: trip_time(motion, route) for key, route in ROUTES.items()}
    return {key: {"time": t, "fuel": None if t is None else t * design.fluid_rate} for key, t in times.items()}


def _throttle_sweep(design: Design, route: str) -> list[dict]:
    """Speed and fuel use at each fill level that changes anything, under the 2.1 rules."""
    rows = []
    for fill in np.linspace(design.thruster_type.low.fill, design.thruster_type.high.fill, 71):
        d = replace(design, fill=float(fill))
        motion = Motion(d)
        time = trip_time(motion, ROUTES[route])
        rows.append(
            {
                "fill": round(float(fill), 4),
                "top_speed": motion.top_speed,
                "trip_time": time,
                "trip_fuel": None if time is None else time * d.fluid_rate,
            }
        )
    return rows


def _width_sweep(design: Design, margin: int) -> list[dict]:
    """Top speed of platforms as long as this one, at each width that fits exactly one more thruster."""
    kind = design.thruster_type
    first = max(1, kind.max_in_row(HUB_SIZE, margin))
    rows = []
    for n in range(first, kind.max_in_row(SWEEP_MAX_WIDTH, margin) + 1):
        width = max(HUB_SIZE, n * kind.width + margin)
        d = replace(design, width=width, thrusters=n)
        rows.append({"width": width, "thrusters": n, "top_speed": {r.value: Motion(d, r).top_speed for r in Rules}})
    return rows


def _length_sweep(design: Design) -> list[dict]:
    """Top speed of this platform at other lengths, which changes nothing but its weight."""
    last = max(SWEEP_MAX_LENGTH, 2 * design.length)
    lengths = sorted(
        {*np.linspace(design.thruster_type.min_platform_length, last, CURVE_POINTS).astype(int).tolist(), design.length}
    )
    rows = []
    for length in lengths:
        d = replace(design, length=length)
        speeds = {r.value: Motion(d, r).top_speed for r in Rules}
        rows.append({"length": length, "weight": d.weight, "top_speed": speeds})
    return rows


@router.post("/evaluate")
def evaluate(req: EvaluateRequest) -> dict:
    """Stats and curves for each design, under the 2.1 and 2.0 rules. The curves share one time axis."""
    designs = [d.design() for d in req.designs]
    motions = [{rules: Motion(d, rules) for rules in Rules} for d in designs]
    moving = [m.time_constant for by_rules in motions for m in by_rules.values() if m.top_speed > 0]
    times = np.linspace(0, CURVE_TIME_CONSTANTS * max(moving, default=1), CURVE_POINTS)

    results = []
    for design, by_rules in zip(designs, motions, strict=True):
        rules_out = {}
        for rules, motion in by_rules.items():
            top = motion.top_speed
            speeds = np.linspace(0, top, CURVE_POINTS)
            rules_out[rules.value] = {
                "top_speed": top,
                # Below the static drag the platform sits still rather than going backwards
                "launch_acceleration": max(0.0, float(motion.acceleration(0))),
                "time_to_90": motion.time_to(0.9 * top) if top > 0 else None,
                "exposure": asteroid_exposure(design.width, top),
                "speed_curve": motion.speed_at(times).tolist(),
                "acceleration_curve": {
                    "speed": speeds.tolist(),
                    "acceleration": np.maximum(0, motion.acceleration(speeds)).tolist(),
                },
                "trips": _trips(design, motion),
            }
        results.append(
            {
                "tiles": design.tiles,
                "usable_tiles": design.usable_tiles,
                "weight": design.weight,
                # The expression's thrust is per tick; the game's tooltips show it per second
                "thrust_mn": design.thrust * 60 / 1000,
                "efficiency": design.efficiency,
                "fluid_rate": design.fluid_rate,
                "rules": rules_out,
                "throttle": _throttle_sweep(design, req.route),
            }
        )
    return {
        "times": times.tolist(),
        "designs": results,
        "width_sweep": _width_sweep(designs[0], req.edge_margin),
        "length_sweep": _length_sweep(designs[0]),
    }


def _candidate_data(cand: Candidate | None) -> dict | None:
    if cand is None:
        return None
    d = cand.design
    return {
        "width": d.width,
        "length": d.length,
        "thrusters": d.thrusters,
        "tiles": d.tiles,
        "usable_tiles": d.usable_tiles,
        "weight": d.weight,
        "top_speed": cand.top_speed,
        "exposure": asteroid_exposure(d.width, cand.top_speed),
    }


@router.post("/optimise")
def optimise(req: OptimiseRequest) -> dict:
    """Search every width and thruster count for the best shapes under the 2.1 rules."""
    constraints = Constraints(**req.model_dump(exclude={"mode", "target_speed"}))
    try:
        options = candidates(constraints)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    old = {c.design.width: c.top_speed for c in best_by(candidates(constraints, Rules.WIDTH_DRAG), "width")}
    best = fastest(options) if req.mode == "area" else smallest_for_speed(options, req.target_speed)
    return {
        "best": _candidate_data(best),
        "fastest": _candidate_data(fastest(options)),
        "compact": _candidate_data(compact(options)),
        "by_thrusters": [_candidate_data(c) for c in best_by(options, "thrusters")],
        "by_width": [
            {"width": c.design.width, "thrusters": c.design.thrusters, "2.1": c.top_speed, "2.0": old[c.design.width]}
            for c in best_by(options, "width")
        ],
    }
