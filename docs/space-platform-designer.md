# Space platform designer: status and next steps

Last updated 1 January 2027. Branch: `claude/eager-ptolemy-3qo585` (no pull request yet).

## Where things stand

The **Space platform** tab works for the standard Space Age thruster and the Vesta mod's fusion thruster, at all five
qualities. Usage and the drag formulas are in the [README](../README.md#space-platform-designer).

| Part | File |
|------|------|
| Speed, acceleration, trips, fuel, thruster types, routes | `src/space_platform/physics.py` |
| Shape search (build area or target speed) | `src/space_platform/optimiser.py` |
| API: `/api/platform/evaluate`, `/api/platform/optimise` | `src/web/platform_api.py` |
| Tab, and the chart component it uses | `src/web/static/platform.js`, `charts.js` |
| Tests | `tests/test_space_platform.py` |

## The Vesta fusion thruster

The stats come from `skewer_planet_vesta_2.1.29.zip`, the version installed on Ben's PC: `prototypes/fusion_thruster.lua`
for the thruster and `prototypes/fluid-gases.lua` for the fuels. Check them again when the mod updates.

| | Standard | Fusion | Fusion, original |
|---|---|---|---|
| Size (tiles) | 4 × 5 | 3 × 3 | 3 × 3 |
| Fluid usage at 10% / 80% fill | 0.1 / 2 | 0.07 / 1.2 | 0.07 / 1.5 |
| Efficiency at 10% / 80% fill | 1 / 0.51 | 1 / 0.5 | 1 / 0.6 |
| Fuel value of each fluid | 50 kJ | 1000 kJ | 1000 kJ |
| Maximum thrust, normal quality | 6.12 GN | 72 GN | 108 GN (calculated) |

- **Thrust scales with fuel value.** The game's docs don't say so, but Ben read about 72 GN (normal) and 179 GN
  (legendary) in the game. That matches the formula with fuel value, and is 20 times what it gives without. It also shows
  that quality scales this thruster like the standard one.
- **The original version isn't in the designer.** It needs the `ske_fusion_thruster_og` startup setting, which is off in
  Ben's game.
- **The icon is the mod's own** (`fusion-thruster.png` from `skewer_planet_vesta_assets`; the changelog credits Snouz for
  the thruster's graphics). No licence file was found in the zips, so Ben is asking the mod's author for permission. If
  it's refused, delete `fusion_thruster.png` and set the icon back to `thruster` in `physics.py`.

## How far to trust the numbers

- The formulas, thruster stats, weights and route lengths come from Wube's
  [factorio-data](https://github.com/wube/factorio-data), at version 2.1.28.
- The tests check the results against the game's expression stepped tick by tick, the wiki's thruster table, and the
  wiki's worked example for the 2.0 rules.
- The fusion thruster's maximum thrust matches the game. **Speeds and trip times haven't been checked there.** Comparing
  a real platform's top speed with the tab would settle it.
  Allow for the game showing 10 km/s less when leaving a planet and 10 km/s more when approaching one.
- Asteroid exposure is a rough estimate (width × speed), not a game formula.

## Ideas for later

Not started, and only worth doing if they'd be useful:

- Stacked thruster rows, and platforms that aren't rectangles. Cut-outs save weight, so they now add speed.
- The time thrusters take to fill, which makes real launches slower.
- The assembler and recycler tabs scroll sideways on phones. That was there before this work.
