"""Speed, acceleration and fuel use of Space Age platforms.

The constants come from the game's own data (github.com/wube/factorio-data). The acceleration of a platform is
`space_platform_acceleration_expression` in core/prototypes/utility-constants.lua, evaluated every tick:

    2.1.21 on:  (thrust / (1 + weight / 10000000) - ((90 * speed^2) * (weight / 200)^0.8 + 10000)) / weight / 60
    before:     (thrust / (1 + weight / 10000000) - ((1500 * speed^2 + 1500 * speed) * width / 2 + 10000)) / weight / 60

with thrust in kN, weight in kg, width in tiles and speed in km/tick. Weight is the foundation tiles and the hub only:
buildings and cargo don't count.

Both versions have the form `net force = drive - b * speed - c * speed^2`, so the motion has an exact solution and
nothing here is stepped tick by tick.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

TICKS_PER_SECOND = 60

TILE_WEIGHT = 200  # kg
HUB_WEIGHT = 40_000  # kg
HUB_SIZE = 8  # tiles, square

QUALITY_MULTIPLIERS = [1.0, 1.3, 1.6, 1.9, 2.5]

BASE_FLUID_RATE = 60  # units/s of fuel, and the same of oxidizer, at 100% usage and normal quality
# Thrust in the game's expression (kN, per tick) is the joules of fuel and oxidizer burned that tick, times efficiency
THRUST_PER_KW = 1000 / TICKS_PER_SECOND

STATIC_DRAG = 10_000  # kN
WEIGHT_PENALTY_SCALE = 10_000_000  # kg


@dataclass(frozen=True)
class PerformancePoint:
    """How a thruster does at one fill level, as in the game's ThrusterPerformancePoint."""

    fill: float
    usage: float  # fluid use relative to BASE_FLUID_RATE
    efficiency: float  # share of the fluids' energy that becomes thrust


@dataclass(frozen=True)
class ThrusterType:
    """A kind of thruster. Its use of fluid and efficiency are linear between its two points and flat outside them."""

    name: str
    icon: str
    fuel: str
    oxidizer: str
    fuel_value: int  # kJ in a unit of fuel, and the same in a unit of oxidizer
    width: int  # tiles
    length: int  # tiles of foundation; the exhaust south of it has to be empty space
    low: PerformancePoint
    high: PerformancePoint

    @property
    def tiles(self) -> int:
        """Foundation tiles one thruster covers."""
        return self.width * self.length

    @property
    def min_platform_length(self) -> int:
        """Shortest platform with room for the hub and a row of these."""
        return HUB_SIZE + self.length

    def _between(self, fill: float, low: float, high: float) -> float:
        fraction = (fill - self.low.fill) / (self.high.fill - self.low.fill)
        return low + (high - low) * min(1.0, max(0.0, fraction))

    def usage(self, fill: float) -> float:
        """Fluid use relative to the base rate. An empty thruster is off."""
        return 0.0 if fill <= 0 else self._between(fill, self.low.usage, self.high.usage)

    def efficiency(self, fill: float) -> float:
        """Share of the fluids' energy that becomes thrust."""
        return self._between(fill, self.low.efficiency, self.high.efficiency)

    def max_in_row(self, platform_width: int, margin: int = 0) -> int:
        """How many fit side by side, leaving `margin` tiles of the south edge free in total."""
        return max(0, (platform_width - margin) // self.width)


DEFAULT_THRUSTER = "thruster"
THRUSTERS: dict[str, ThrusterType] = {
    # space-age/prototypes/entity/entities.lua
    DEFAULT_THRUSTER: ThrusterType(
        "Thruster",
        icon="thruster",
        fuel="Thruster fuel",
        oxidizer="Thruster oxidizer",
        fuel_value=50,
        width=4,
        length=5,
        low=PerformancePoint(fill=0.1, usage=0.1, efficiency=1.0),
        high=PerformancePoint(fill=0.8, usage=2.0, efficiency=0.51),
    ),
    # Planet Vesta mod (skewer_planet_vesta 2.1.29), prototypes/fusion_thruster.lua and fluid-gases.lua, with the
    # startup setting that restores the original, stronger version off
    "vesta-fusion-thruster": ThrusterType(
        "Fusion thruster",
        icon="fusion_thruster",
        fuel="Plasma fuel",
        oxidizer="Fluorofuel",
        fuel_value=1000,
        width=3,
        length=3,
        low=PerformancePoint(fill=0.1, usage=0.07, efficiency=1.0),
        high=PerformancePoint(fill=0.8, usage=1.2, efficiency=0.5),
    ),
}


class Rules(StrEnum):
    """Which version's drag formula to use."""

    WEIGHT_DRAG = "2.1"  # from 2.1.21
    WIDTH_DRAG = "2.0"  # up to 2.1.20


@dataclass(frozen=True)
class Design:
    """A rectangular platform with a single row of thrusters along its south edge."""

    width: int
    length: int
    thrusters: int
    quality: int = 0
    fill: float = 1.0  # level of the emptier of the thrusters' two tanks, 0-1
    thruster: str = DEFAULT_THRUSTER  # key of THRUSTERS

    def __post_init__(self):
        """Reject platforms that can't be built."""
        if self.thruster not in THRUSTERS:
            raise ValueError(f"Unknown thruster '{self.thruster}'")
        if self.width < HUB_SIZE:
            raise ValueError(f"The platform must be at least {HUB_SIZE} tiles wide to fit the hub")
        shortest, most = self.thruster_type.min_platform_length, self.thruster_type.max_in_row(self.width)
        if self.length < shortest:
            raise ValueError(f"The platform must be at least {shortest} tiles long to fit the hub and thrusters")
        if self.thrusters < 1:
            raise ValueError("The platform needs at least 1 thruster")
        if self.thrusters > most:
            raise ValueError(f"Only {most} thrusters fit in a row on a {self.width}-wide platform")

    @property
    def thruster_type(self) -> ThrusterType:
        """The kind of thruster used."""
        return THRUSTERS[self.thruster]

    @property
    def tiles(self) -> int:
        """Foundation tiles."""
        return self.width * self.length

    @property
    def usable_tiles(self) -> int:
        """Foundation tiles left over after the hub and the thrusters."""
        return self.tiles - HUB_SIZE**2 - self.thrusters * self.thruster_type.tiles

    @property
    def weight(self) -> int:
        """Weight in kg."""
        return self.tiles * TILE_WEIGHT + HUB_WEIGHT

    @property
    def fluid_rate(self) -> float:
        """Units/s of fuel used by all the thrusters. They use the same amount of oxidizer."""
        per_thruster = BASE_FLUID_RATE * QUALITY_MULTIPLIERS[self.quality] * self.thruster_type.usage(self.fill)
        return self.thrusters * per_thruster

    @property
    def efficiency(self) -> float:
        """Share of the fluids' energy that becomes thrust."""
        return self.thruster_type.efficiency(self.fill)

    @property
    def thrust(self) -> float:
        """Total thrust in the units of the game's expression: kN, applied per tick (so 1/60 of the in-game figure)."""
        power = self.fluid_rate * 2 * self.thruster_type.fuel_value  # kW, from the fuel and the oxidizer
        return power * self.efficiency * THRUST_PER_KW


def _log_cosh(x):
    """log(cosh(x)) that doesn't overflow for large x."""
    return x + np.log1p(np.exp(-2 * x)) - math.log(2)


class Motion:
    """How a platform under full thrust speeds up from a standstill.

    Speeds are in km/s and are the platform's own speed. The speed the game shows also includes the pull of the nearest
    planet, which is `Route.gravity_from` lower in the first half of a trip and `Route.gravity_to` higher in the second.
    """

    def __init__(self, design: Design, rules: Rules = Rules.WEIGHT_DRAG):
        """Work out the forces on a design under one version's rules."""
        if rules == Rules.WEIGHT_DRAG:
            self._b, self._c = 0.0, 90 * (design.weight / 200) ** 0.8
        else:
            self._b = self._c = 1500 * design.width / 2
        self._weight = design.weight
        self._drive = design.thrust / (1 + design.weight / WEIGHT_PENALTY_SCALE) - STATIC_DRAG
        # With h = b / 2c, the speed plus h follows a tanh curve that levels off at _limit. Both are in km/tick
        self._h = self._b / (2 * self._c)
        self._limit = math.sqrt(self._h**2 + max(0.0, self._drive) / self._c)

    @property
    def top_speed(self) -> float:
        """Speed in km/s where drag cancels the thrust. Zero if the thrust can't overcome the static drag."""
        return 0.0 if self._drive <= 0 else (self._limit - self._h) * TICKS_PER_SECOND

    @property
    def time_constant(self) -> float:
        """Seconds the platform takes to get most of the way (76% in 2.1) to its top speed."""
        return self._weight / (self._c * self._limit)

    @property
    def _phase(self) -> float:
        return math.atanh(self._h / self._limit)

    def acceleration(self, speed):
        """Acceleration in km/s² at a speed in km/s."""
        s = np.asarray(speed) / TICKS_PER_SECOND
        return (self._drive - self._b * s - self._c * s**2) / self._weight * TICKS_PER_SECOND

    def speed_at(self, time):
        """Speed in km/s this many seconds after the thrusters start."""
        if self.top_speed == 0:
            return np.zeros_like(np.asarray(time, dtype=float))
        u = self._limit * np.tanh(np.asarray(time) / self.time_constant + self._phase)
        return (u - self._h) * TICKS_PER_SECOND

    def time_to(self, speed: float) -> float:
        """Seconds to reach a speed in km/s. Infinite at or above the top speed."""
        if speed <= 0:
            return 0.0
        if speed >= self.top_speed:
            return math.inf
        u = speed / TICKS_PER_SECOND + self._h
        return self.time_constant * (math.atanh(u / self._limit) - self._phase)

    def distance_at(self, time: float) -> float:
        """Km covered this many seconds after the thrusters start, ignoring gravity."""
        if self.top_speed == 0:
            return 0.0
        tau = self.time_constant
        travelled = self._limit * tau * (_log_cosh(time / tau + self._phase) - _log_cosh(self._phase))
        return float(travelled - self._h * time) * TICKS_PER_SECOND


@dataclass(frozen=True)
class Route:
    """A space connection, from space-age/prototypes/planet/planet.lua."""

    name: str
    length: float  # km
    # Pull towards each end in km/s. It's negative for the solar system edge and shattered planet, which push away
    gravity_from: float = 10
    gravity_to: float = 10


ROUTES: dict[str, Route] = {
    "nauvis-vulcanus": Route("Nauvis ↔ Vulcanus", 15_000),
    "nauvis-gleba": Route("Nauvis ↔ Gleba", 15_000),
    "nauvis-fulgora": Route("Nauvis ↔ Fulgora", 15_000),
    "vulcanus-gleba": Route("Vulcanus ↔ Gleba", 15_000),
    "gleba-fulgora": Route("Gleba ↔ Fulgora", 15_000),
    "gleba-aquilo": Route("Gleba ↔ Aquilo", 30_000),
    "fulgora-aquilo": Route("Fulgora ↔ Aquilo", 30_000),
    "aquilo-solar-system-edge": Route("Aquilo → Solar system edge", 100_000, gravity_to=-10),
    "solar-system-edge-shattered-planet": Route(
        "Solar system edge → Shattered planet", 4_000_000, gravity_from=-10, gravity_to=-10
    ),
}


def _time_to_cover(motion: Motion, start: float, distance: float, pull: float) -> float:
    """The time at which a platform has covered `distance` km since time `start`, moving `pull` km/s faster."""
    origin = motion.distance_at(start)

    def covered(t: float) -> float:
        return motion.distance_at(t) - origin + pull * (t - start)

    low, high = start, start + 1.0
    while covered(high) < distance:
        low, high = high, start + 2 * (high - start)
    while high - low > 1e-6 * max(1.0, high):
        mid = (low + high) / 2
        low, high = (mid, high) if covered(mid) < distance else (low, mid)
    return high


def trip_time(motion: Motion, route: Route) -> float | None:
    """Seconds from a standing start to the end of a route, or None if the platform can't make the trip.

    Platforms don't brake, so they arrive at full speed.
    """
    # It has to outrun the pull back at the start, and the push back from the edge or shattered planet at the end
    if motion.top_speed <= max(route.gravity_from, -route.gravity_to, 0) * (1 + 1e-9):
        return None
    leaves_at = motion.time_to(route.gravity_from)
    halfway = _time_to_cover(motion, leaves_at, route.length / 2, -route.gravity_from)
    return _time_to_cover(motion, halfway, route.length / 2, route.gravity_to)


def asteroid_exposure(width: int, top_speed: float) -> float:
    """Rough index of how many asteroids reach the platform per second. 1 is a 14-wide platform at 100 km/s.

    This is an approximation, not a game formula. The platform sweeps an area proportional to its width times its speed,
    so that is how many asteroids it meets. It ignores the sides, asteroid sizes and differences between routes.
    """
    return width * top_speed / (14 * 100)
