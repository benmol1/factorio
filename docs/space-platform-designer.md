# Space platform designer: status and next steps

Last updated 1 January 2027. Branch: `claude/eager-ptolemy-3qo585` (no pull request yet).

## Where things stand

The **Space platform** tab works for the standard Space Age thruster, at all five qualities. Usage and the drag formulas
are in the [README](../README.md#space-platform-designer).

The **Vesta fusion thruster is not added yet**. The code supports several thruster types, but Vesta's stats are missing.

| Part | File |
|------|------|
| Speed, acceleration, trips, fuel, thruster types, routes | `src/space_platform/physics.py` |
| Shape search (build area or target speed) | `src/space_platform/optimiser.py` |
| API: `/api/platform/evaluate`, `/api/platform/optimise` | `src/web/platform_api.py` |
| Tab, and the chart component it uses | `src/web/static/platform.js`, `charts.js` |
| Tests | `tests/test_space_platform.py` |

## Next step: the Vesta fusion thruster

### What's needed from Ben

One of these, best first:

1. The mod zip, `skewer_planet_vesta_2.1.37.zip` or whichever version is installed, from the Factorio mods folder
   (`%APPDATA%\Factorio\mods` on Windows).
2. The contents of `prototypes/fusion_thruster.lua` from that zip.
3. A screenshot of its Factoriopedia page, plus its size in tiles. This is less precise.

Also: is the startup setting that restores the original, stronger fusion thruster (`ske_fusion_thruster_og`) turned on?
It's off by default. Its values are in `prototypes/fusion_thruster_og.lua`.

### Then

1. Add an entry to `THRUSTERS` in `physics.py`. The dropdown, charts, trips and optimiser pick it up from there.
   - `low` and `high` come from `min_performance` and `max_performance` (`fluid_volume` → `fill`, `fluid_usage` →
     `usage`, `effectivity` → `efficiency`).
   - `width` and `length` come from `collision_box` and the first of the `tile_buildability_rules`.
   - `fuel` and `oxidizer` come from the fluid box filters. The changelog calls them Plasma Fuel and Fluorofuel.
2. Check that the fluids' properties don't change the thrust. The changelog mentions lowering their fuel value, and
   the model assumes 1 unit/s at 100% efficiency gives 0.1 GN, as for the standard thruster.
3. Check that quality scales it like the standard thruster (1, 1.3, 1.6, 1.9 and 2.5×).
4. Add an icon to `src/web/static/icons/`, and check the mod's licence covers using it.
5. Add tests: thrust and fluid use against the in-game figures, and a mixed comparison of the two types.
6. Check in the browser: fill level hint, fuel names, and a fusion design against a pinned standard one.
7. Update the README.

### Already tried

- The mod portal (`mods.factorio.com`, now allowed in the cloud environment) shows the changelog and discussions, but
  downloads need a Factorio login. The changelog only says "Nerfed Fusion Thruster" (2.0.17) and "Further adjustments"
  (2.0.33). None of the 50 discussions found gives figures.
- The GitHub repo `td4cSkewer/FactorioModPlanetVesta` is empty.
- The separate [Fusion Thruster mod](https://github.com/drhaber/fusion-thruster) that Vesta borrowed from has public
  defaults. **Don't use them for Vesta**, which has changed its version since:

  | | Fill | Fluid usage | Efficiency |
  |---|---|---|---|
  | Min | 0.1 | 0.05 | 0.25 |
  | Max | 1.0 | 2 | 1.4 |

  By the formula above that peaks at 16.8 GN at normal quality, against 6.12 GN for the standard thruster. It's 3 tiles
  wide. Efficiency rises with fill level, the opposite of the standard thruster; the fill level hint handles both.

## How far to trust the numbers

- The formulas, thruster stats, weights and route lengths come from Wube's
  [factorio-data](https://github.com/wube/factorio-data), at version 2.1.28.
- The tests check the results against the game's expression stepped tick by tick, the wiki's thruster table, and the
  wiki's worked example for the 2.0 rules.
- **Nothing has been checked in a live game.** Comparing a real platform's top speed with the tab would settle it.
  Allow for the game showing 10 km/s less when leaving a planet and 10 km/s more when approaching one.
- Asteroid exposure is a rough estimate (width × speed), not a game formula.

## Ideas for later

Not started, and only worth doing if they'd be useful:

- Stacked thruster rows, and platforms that aren't rectangles. Cut-outs save weight, so they now add speed.
- The time thrusters take to fill, which makes real launches slower.
- The assembler and recycler tabs scroll sideways on phones. That was there before this work.
