"""Tests for the space platform physics, optimiser and API."""

import math

import pytest
from fastapi.testclient import TestClient

from src.space_platform.optimiser import Constraints, candidates, compact, fastest, smallest_for_speed
from src.space_platform.physics import ROUTES, THRUSTERS, Design, Motion, Rules, trip_time
from src.web.app import app

client = TestClient(app)


def game_acceleration(rules, thrust, weight, width, speed):
    """The game's own expression: change in km/tick per tick, for positive speeds."""
    if rules == Rules.WEIGHT_DRAG:
        drag = (90 * speed * speed) * ((weight / 200) ** 0.80) + 10000
    else:
        drag = (1500 * speed * speed + 1500 * abs(speed)) * (width * 0.5) + 10000
    return (thrust / (1 + weight / 10000000) - drag) / weight / 60


@pytest.mark.parametrize(
    ("quality", "fill", "giganewtons", "fluid"),
    [(0, 0.1, 0.6, 6), (0, 0.5, 5.12, 71.14), (0, 0.8, 6.12, 120), (4, 1.0, 15.3, 300)],
)
def test_thruster_matches_wiki_table(quality, fill, giganewtons, fluid):
    """Thrust and fluid use match the wiki's performance table."""
    d = Design(14, 60, 1, quality, fill)
    assert d.thrust * 60 / 1e6 == pytest.approx(giganewtons, abs=0.005)
    assert d.fluid_rate == pytest.approx(fluid, abs=0.005)


@pytest.mark.parametrize(("quality", "giganewtons", "fluid"), [(0, 72, 72), (4, 180, 180)])
def test_fusion_thruster_matches_in_game_figures(quality, giganewtons, fluid):
    """Maximum thrust matches the game, which shows 72 GN and 179 GN (it seems to round down)."""
    d = Design(14, 60, 1, quality, thruster="vesta-fusion-thruster")
    assert d.thrust * 60 / 1e6 == pytest.approx(giganewtons)
    assert d.fluid_rate == pytest.approx(fluid)


def test_evaluate_api_compares_thruster_types():
    """A fusion design and a standard one can be compared, and fusion is faster."""
    shape = {"width": 14, "length": 60, "thrusters": 3}
    designs = [{**shape, "thruster": "vesta-fusion-thruster"}, shape]
    fusion, standard = client.post("/api/platform/evaluate", json={"designs": designs}).json()["designs"]
    assert fusion["usable_tiles"] == standard["usable_tiles"] + 3 * (20 - 9)
    assert fusion["rules"]["2.1"]["top_speed"] > 3 * standard["rules"]["2.1"]["top_speed"]


def test_old_rules_match_wiki_worked_example():
    """17 wide, 1002.8 t, 4 legendary thrusters: 469.73 km/s shown in the first half, so 479.73 before gravity."""

    class WikiDesign(Design):
        weight = 1_002_800

    motion = Motion(WikiDesign(17, 60, 4, 4), Rules.WIDTH_DRAG)
    assert motion.top_speed == pytest.approx(479.73, abs=0.01)


@pytest.mark.parametrize("rules", list(Rules))
def test_motion_matches_stepping_the_game_expression(rules):
    """The exact solution agrees with running the game's formula tick by tick, including a whole trip."""
    d = Design(22, 50, 5, quality=2, fill=0.6)
    motion = Motion(d, rules)
    speed, position, ticks = 0.0, 0.0, 0
    route = ROUTES["nauvis-vulcanus"]
    while position < route.length:
        speed += game_acceleration(rules, d.thrust, d.weight, d.width, speed)
        ticks += 1
        pull = -10 if position < route.length / 2 else 10
        position = max(0.0, position + speed + pull / 60)
        if ticks in (60, 600):
            assert motion.speed_at(ticks / 60) == pytest.approx(speed * 60, rel=5e-3)
    assert motion.top_speed == pytest.approx(speed * 60, rel=1e-3)
    assert trip_time(motion, route) == pytest.approx(ticks / 60, rel=2e-3)


def test_width_only_matters_through_weight_in_new_rules():
    """Two shapes with the same tiles and thrusters go the same speed in 2.1, but not in 2.0."""
    narrow, wide = Design(14, 60, 3), Design(28, 30, 3)
    assert Motion(narrow).top_speed == Motion(wide).top_speed
    assert Motion(narrow, Rules.WIDTH_DRAG).top_speed > Motion(wide, Rules.WIDTH_DRAG).top_speed


def test_too_little_thrust_goes_nowhere():
    """One normal thruster at minimum fill can't beat the static drag."""
    motion = Motion(Design(14, 60, 1, fill=0.1))
    assert motion.top_speed == 0
    assert all(trip_time(motion, r) is None for r in ROUTES.values())


def test_time_to_inverts_speed():
    """time_to is the inverse of speed_at."""
    for rules in Rules:
        motion = Motion(Design(14, 60, 3), rules)
        assert motion.speed_at(motion.time_to(50)) == pytest.approx(50)
        assert motion.time_to(motion.top_speed) == math.inf


def test_margin_gives_familiar_layouts():
    """A 2-tile margin fits 3 thrusters on 14 tiles and 5 on 22."""
    assert THRUSTERS["thruster"].max_in_row(14, 2) == 3
    assert THRUSTERS["thruster"].max_in_row(22, 2) == 5


def test_candidates_meet_constraints():
    """Every shape has the build area asked for and stays within the limits."""
    c = Constraints(usable_tiles=700, max_width=40, min_length=25, max_thrusters=6)
    options = candidates(c)
    assert all(o.design.usable_tiles >= 700 and o.design.length >= 25 for o in options)
    assert max(o.design.width for o in options) == 40
    assert max(o.design.thrusters for o in options) == 6


def test_optimum_flips_from_narrow_to_wide():
    """For a fixed build area the fastest 2.1 platform has many thrusters, and a narrower one gets close."""
    c = Constraints(usable_tiles=700, min_length=20)
    best = fastest(candidates(c))
    assert best.design.thrusters >= 10
    small = compact(candidates(c))
    assert small.design.width < best.design.width
    assert small.top_speed >= 0.9 * best.top_speed


def test_smallest_for_speed_is_minimal():
    """It reaches the target, and no design with fewer thrusters does."""
    options = candidates(Constraints(usable_tiles=700))
    found = smallest_for_speed(options, 180)
    assert found.top_speed >= 180
    assert all(o.top_speed < 180 for o in options if o.design.thrusters < found.design.thrusters)
    assert smallest_for_speed(options, 10_000) is None


def test_evaluate_api():
    """The endpoint returns matching curves and stats for every design."""
    designs = [{"width": 14, "length": 60, "thrusters": 3}, {"width": 22, "length": 60, "thrusters": 5}]
    data = client.post("/api/platform/evaluate", json={"designs": designs}).json()
    assert len(data["designs"]) == 2
    for d in data["designs"]:
        new = d["rules"]["2.1"]
        assert len(new["speed_curve"]) == len(data["times"])
        assert new["speed_curve"][-1] <= new["top_speed"]
        assert new["acceleration_curve"]["acceleration"][-1] == pytest.approx(0, abs=1e-9)
        assert d["throttle"][-1]["top_speed"] == pytest.approx(new["top_speed"])
    here = next(r for r in data["length_sweep"] if r["length"] == 60)
    assert here["top_speed"]["2.1"] == data["designs"][0]["rules"]["2.1"]["top_speed"]
    assert data["designs"][0]["weight"] == 14 * 60 * 200 + 40_000


def test_evaluate_api_handles_platform_that_cannot_move():
    """A design without enough thrust still gets a response, with no trips."""
    res = client.post("/api/platform/evaluate", json={"designs": [{"thrusters": 1, "fill": 0.1}]})
    assert res.status_code == 200
    rules = res.json()["designs"][0]["rules"]["2.1"]
    assert rules["top_speed"] == 0
    assert rules["trips"]["nauvis-gleba"]["time"] is None


@pytest.mark.parametrize(
    "bad", [{"width": 14, "thrusters": 4}, {"width": 7}, {"length": 10}, {"fill": 0}, {"thruster": "warp-drive"}]
)
def test_evaluate_api_rejects_unbuildable(bad):
    """Designs that can't be built are rejected with a message."""
    assert client.post("/api/platform/evaluate", json={"designs": [bad]}).status_code == 422


def test_optimise_api():
    """Both modes work, and an unreachable target still reports the fastest design."""
    area = client.post("/api/platform/optimise", json={"mode": "area", "usable_tiles": 700}).json()
    assert area["best"] == area["fastest"]
    speed = client.post("/api/platform/optimise", json={"mode": "speed", "target_speed": 150}).json()
    assert speed["best"]["top_speed"] >= 150
    impossible = client.post("/api/platform/optimise", json={"mode": "speed", "target_speed": 9999}).json()
    assert impossible["best"] is None
    assert impossible["fastest"]["top_speed"] > 0
    assert client.post("/api/platform/optimise", json={"max_width": 8, "edge_margin": 6}).status_code == 422
