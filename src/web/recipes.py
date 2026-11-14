"""Factorio: Space Age recipe data, taken from the wiki (https://wiki.factorio.com)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    """An item's display name and icon. Fluids have no quality and can't be recycled."""

    name: str
    icon: str
    fluid: bool = False


@dataclass(frozen=True)
class Recipe:
    """A recipe's inputs, outputs, the machines (keys of MACHINES) that can craft it, and its in-game tab.

    Every item has at most one *recyclable* recipe, and that one defines what recycling the item returns. Alternative
    recipes (e.g. foundry casting) set `recyclable=False`: they can craft the item, but never define its recycling.
    `recycle_time` is the base time of the recycling craft, for when it isn't the usual `time / 16`.
    """

    name: str
    time: float
    ingredients: dict[str, float]
    products: dict[str, float]
    machines: tuple[str, ...]
    group: str
    recyclable: bool = True
    recycle_time: float | None = None

    def ratio(self, ingredient: str) -> float:
        """Products per unit of one ingredient, as used by the assembler loop."""
        return sum(self.products.values()) / self.ingredients[ingredient]


ITEMS = {
    "advanced-circuit": Item("Advanced circuit", "advanced_circuit"),
    "ammonia": Item("Ammonia", "ammonia", fluid=True),
    "battery": Item("Battery", "battery"),
    "biter-egg": Item("Biter egg", "biter_egg"),
    "bulk-inserter": Item("Bulk inserter", "bulk_inserter"),
    "carbon": Item("Carbon", "carbon"),
    "carbon-fiber": Item("Carbon fiber", "carbon_fiber"),
    "coal": Item("Coal", "coal"),
    "copper-cable": Item("Copper cable", "copper_cable"),
    "copper-plate": Item("Copper plate", "copper_plate"),
    "electrolyte": Item("Electrolyte", "electrolyte", fluid=True),
    "electromagnetic-plant": Item("Electromagnetic plant", "electromagnetic_plant"),
    "electronic-circuit": Item("Electronic circuit", "electronic_circuit"),
    "fast-inserter": Item("Fast inserter", "fast_inserter"),
    "express-underground-belt": Item("Express underground belt", "express_underground_belt"),
    "fast-underground-belt": Item("Fast underground belt", "fast_underground_belt"),
    "fluorine": Item("Fluorine", "fluorine", fluid=True),
    "fluoroketone-cold": Item("Fluoroketone (cold)", "fluoroketone_cold", fluid=True),
    "fluoroketone-hot": Item("Fluoroketone (hot)", "fluoroketone_hot", fluid=True),
    "foundry": Item("Foundry", "foundry"),
    "grenade": Item("Grenade", "grenade"),
    "holmium-plate": Item("Holmium plate", "holmium_plate"),
    "iron-gear-wheel": Item("Iron gear wheel", "iron_gear_wheel"),
    "inserter": Item("Inserter", "inserter"),
    "iron-plate": Item("Iron plate", "iron_plate"),
    "light-oil": Item("Light oil", "light_oil", fluid=True),
    "lava": Item("Lava", "lava", fluid=True),
    "lithium": Item("Lithium", "lithium"),
    "lithium-brine": Item("Lithium brine", "lithium_brine", fluid=True),
    "lithium-plate": Item("Lithium plate", "lithium_plate"),
    "low-density-structure": Item("Low density structure", "low_density_structure"),
    "lubricant": Item("Lubricant", "lubricant", fluid=True),
    "molten-copper": Item("Molten copper", "molten_copper", fluid=True),
    "molten-iron": Item("Molten iron", "molten_iron", fluid=True),
    "pipe": Item("Pipe", "pipe"),
    "pipe-to-ground": Item("Pipe to ground", "pipe_to_ground"),
    "plastic-bar": Item("Plastic bar", "plastic_bar"),
    "processing-unit": Item("Processing unit", "processing_unit"),
    "quantum-processor": Item("Quantum processor", "quantum_processor"),
    "refined-concrete": Item("Refined concrete", "refined_concrete"),
    "solid-fuel": Item("Solid fuel", "solid_fuel"),
    "steel-plate": Item("Steel plate", "steel_plate"),
    "stone": Item("Stone", "stone"),
    "sulfur": Item("Sulfur", "sulfur"),
    "sulfuric-acid": Item("Sulfuric acid", "sulfuric_acid", fluid=True),
    "supercapacitor": Item("Supercapacitor", "supercapacitor"),
    "superconductor": Item("Superconductor", "superconductor"),
    "toolbelt-equipment": Item("Toolbelt equipment", "toolbelt_equipment"),
    "tungsten-carbide": Item("Tungsten carbide", "tungsten_carbide"),
    "tungsten-ore": Item("Tungsten ore", "tungsten_ore"),
    "tungsten-plate": Item("Tungsten plate", "tungsten_plate"),
    "turbo-underground-belt": Item("Turbo underground belt", "turbo_underground_belt"),
    "underground-belt": Item("Underground belt", "underground_belt"),
    "water": Item("Water", "water", fluid=True),
    "yumako-mash": Item("Yumako mash", "yumako_mash"),
    "agricultural-science-pack": Item("Agricultural science pack", "agricultural_science_pack"),
    "agricultural-tower": Item("Agricultural tower", "agricultural_tower"),
    "artificial-jellynut-soil": Item("Artificial jellynut soil", "artificial_jellynut_soil"),
    "artificial-yumako-soil": Item("Artificial yumako soil", "artificial_yumako_soil"),
    "bioflux": Item("Bioflux", "bioflux"),
    "biochamber": Item("Biochamber", "biochamber"),
    "copper-bacteria": Item("Copper bacteria", "copper_bacteria"),
    "iron-bacteria": Item("Iron bacteria", "iron_bacteria"),
    "jelly": Item("Jelly", "jelly"),
    "jellynut": Item("Jellynut", "jellynut"),
    "jellynut-seed": Item("Jellynut seed", "jellynut_seed"),
    "landfill": Item("Landfill", "landfill"),
    "nutrients": Item("Nutrients", "nutrients"),
    "pentapod-egg": Item("Pentapod egg", "pentapod_egg"),
    "rocket-fuel": Item("Rocket fuel", "rocket_fuel"),
    "spoilage": Item("Spoilage", "spoilage"),
    "stack-inserter": Item("Stack inserter", "stack_inserter"),
    "yumako": Item("Yumako", "yumako"),
    "yumako-seed": Item("Yumako seed", "yumako_seed"),
    "piercing-rounds-magazine": Item("Piercing rounds magazine", "piercing_rounds_magazine"),
    "uranium-238": Item("Uranium-238", "uranium_238"),
    "uranium-rounds-magazine": Item("Uranium rounds magazine", "uranium_rounds_magazine"),
}

ASSEMBLERS = ("assembling-machine-3",)

# The in-game crafting tabs, in the order the recipe picker lists them
GROUPS = ("Production", "Logistics", "Intermediate", "Science", "Combat", "Fluids")

RECIPES = {
    "advanced-circuit": Recipe(
        "Advanced circuit",
        time=6,
        ingredients={"copper-cable": 4, "electronic-circuit": 2, "plastic-bar": 2},
        products={"advanced-circuit": 1},
        machines=(*ASSEMBLERS, "electromagnetic-plant"),
        group="Intermediate",
    ),
    "casting-copper-cable": Recipe(
        "Casting copper cable",
        time=1,
        ingredients={"molten-copper": 5},
        products={"copper-cable": 2},
        machines=("foundry",),
        group="Intermediate",
        recyclable=False,
    ),
    "copper-cable": Recipe(
        "Copper cable",
        time=0.5,
        ingredients={"copper-plate": 1},
        products={"copper-cable": 2},
        machines=(*ASSEMBLERS, "electromagnetic-plant"),
        group="Intermediate",
    ),
    "electronic-circuit": Recipe(
        "Electronic circuit",
        time=0.5,
        ingredients={"copper-cable": 3, "iron-plate": 1},
        products={"electronic-circuit": 1},
        machines=(*ASSEMBLERS, "electromagnetic-plant"),
        group="Intermediate",
    ),
    "processing-unit": Recipe(
        "Processing unit",
        time=10,
        ingredients={"electronic-circuit": 20, "advanced-circuit": 2, "sulfuric-acid": 5},
        products={"processing-unit": 1},
        machines=(*ASSEMBLERS, "electromagnetic-plant"),
        group="Intermediate",
    ),
    "quantum-processor": Recipe(
        "Quantum processor",
        time=30,
        ingredients={
            "carbon-fiber": 1,
            "fluoroketone-cold": 10,
            "lithium-plate": 2,
            "processing-unit": 1,
            "superconductor": 1,
            "tungsten-carbide": 1,
        },
        products={"quantum-processor": 1, "fluoroketone-hot": 5},
        machines=("electromagnetic-plant",),
        group="Intermediate",
    ),
    "casting-low-density-structure": Recipe(
        "Casting low density structure",
        time=15,
        ingredients={"molten-iron": 80, "molten-copper": 250, "plastic-bar": 5},
        products={"low-density-structure": 1},
        machines=("foundry",),
        group="Intermediate",
        recyclable=False,
    ),
    "molten-iron-from-lava": Recipe(
        # Unverified against the game: 500 lava -> 250 molten iron + 10 stone, 16 s
        "Molten iron from lava",
        time=16,
        ingredients={"lava": 500},
        products={"molten-iron": 250, "stone": 10},
        machines=("foundry",),
        group="Fluids",
    ),
    "casting-pipe": Recipe(
        "Casting pipe",
        time=1,
        ingredients={"molten-iron": 10},
        products={"pipe": 1},
        machines=("foundry",),
        group="Logistics",
        recyclable=False,
    ),
    "casting-pipe-to-ground": Recipe(
        "Casting pipe to ground",
        time=1,
        ingredients={"pipe": 10, "molten-iron": 50},
        products={"pipe-to-ground": 2},
        machines=("foundry",),
        group="Logistics",
        recyclable=False,
    ),
    "coal-synthesis": Recipe(
        "Coal synthesis",
        time=2,
        ingredients={"sulfur": 1, "carbon": 5, "water": 10},
        products={"coal": 1},
        machines=("chemical-plant",),
        group="Intermediate",
    ),
    "electromagnetic-plant": Recipe(
        "Electromagnetic plant",
        time=10,
        ingredients={"holmium-plate": 150, "processing-unit": 50, "refined-concrete": 50, "steel-plate": 50},
        products={"electromagnetic-plant": 1},
        machines=(*ASSEMBLERS, "electromagnetic-plant", "foundry"),
        group="Production",
    ),
    "foundry": Recipe(
        "Foundry",
        time=10,
        ingredients={
            "electronic-circuit": 30,
            "lubricant": 20,
            "refined-concrete": 20,
            "steel-plate": 50,
            "tungsten-carbide": 50,
        },
        products={"foundry": 1},
        machines=(*ASSEMBLERS, "foundry"),
        group="Production",
    ),
    "fast-underground-belt": Recipe(
        "Fast underground belt",
        time=2,
        ingredients={"iron-gear-wheel": 40, "underground-belt": 2},
        products={"fast-underground-belt": 2},
        machines=(*ASSEMBLERS, "foundry"),
        group="Logistics",
    ),
    "express-underground-belt": Recipe(
        "Express underground belt",
        time=2,
        ingredients={"iron-gear-wheel": 80, "fast-underground-belt": 2, "lubricant": 40},
        products={"express-underground-belt": 2},
        machines=(*ASSEMBLERS, "foundry"),
        group="Logistics",
    ),
    "turbo-underground-belt": Recipe(
        "Turbo underground belt",
        time=2,
        ingredients={"tungsten-plate": 40, "express-underground-belt": 2, "lubricant": 40},
        products={"turbo-underground-belt": 2},
        machines=("foundry",),
        group="Logistics",
    ),
    "grenade": Recipe(
        "Grenade",
        time=8,
        ingredients={"coal": 10, "iron-plate": 5},
        products={"grenade": 1},
        machines=ASSEMBLERS,
        group="Combat",
    ),
    "uranium-rounds-magazine": Recipe(
        "Uranium rounds magazine",
        time=10,
        ingredients={"piercing-rounds-magazine": 1, "uranium-238": 1},
        products={"uranium-rounds-magazine": 1},
        machines=ASSEMBLERS,
        group="Combat",
    ),
    "low-density-structure": Recipe(
        "Low density structure",
        time=15,
        ingredients={"copper-plate": 20, "steel-plate": 2, "plastic-bar": 5},
        products={"low-density-structure": 1},
        machines=(*ASSEMBLERS, "foundry"),
        group="Intermediate",
    ),
    "pipe": Recipe(
        "Pipe",
        time=0.5,
        ingredients={"iron-plate": 1},
        products={"pipe": 1},
        machines=(*ASSEMBLERS, "foundry"),
        group="Logistics",
    ),
    "pipe-to-ground": Recipe(
        "Pipe to ground",
        time=0.5,
        ingredients={"iron-plate": 5, "pipe": 10},
        products={"pipe-to-ground": 2},
        machines=(*ASSEMBLERS, "foundry"),
        group="Logistics",
    ),
    "battery": Recipe(
        "Battery",
        time=4,
        ingredients={"sulfuric-acid": 20, "iron-plate": 1, "copper-plate": 1},
        products={"battery": 1},
        machines=("chemical-plant", "cryogenic-plant"),
        group="Intermediate",
    ),
    "fluoroketone-cold": Recipe(
        "Fluoroketone (cold)",
        time=5,
        ingredients={"fluoroketone-hot": 10},
        products={"fluoroketone-cold": 10},
        machines=("cryogenic-plant",),
        group="Fluids",
    ),
    "fluoroketone-hot": Recipe(
        "Fluoroketone (hot)",
        time=10,
        ingredients={"ammonia": 50, "fluorine": 50, "lithium": 1, "solid-fuel": 1},
        products={"fluoroketone-hot": 50},
        machines=("cryogenic-plant",),
        group="Fluids",
    ),
    "lithium": Recipe(
        "Lithium",
        time=20,
        ingredients={"ammonia": 50, "holmium-plate": 1, "lithium-brine": 50},
        products={"lithium": 5},
        machines=("chemical-plant", "cryogenic-plant"),
        group="Intermediate",
    ),
    "lithium-plate": Recipe(
        "Lithium plate",
        time=6.4,
        ingredients={"lithium": 1},
        products={"lithium-plate": 1},
        machines=("electric-furnace",),
        group="Intermediate",
    ),
    "sulfuric-acid": Recipe(
        "Sulfuric acid",
        time=1,
        ingredients={"iron-plate": 1, "sulfur": 5, "water": 100},
        products={"sulfuric-acid": 50},
        machines=("chemical-plant",),
        group="Fluids",
    ),
    "supercapacitor": Recipe(
        "Supercapacitor",
        time=10,
        ingredients={"battery": 1, "electrolyte": 10, "electronic-circuit": 4, "holmium-plate": 2, "superconductor": 2},
        products={"supercapacitor": 1},
        machines=("electromagnetic-plant",),
        group="Intermediate",
    ),
    "superconductor": Recipe(
        "Superconductor",
        time=5,
        ingredients={"copper-plate": 1, "holmium-plate": 1, "light-oil": 5, "plastic-bar": 1},
        products={"superconductor": 2},
        machines=("electromagnetic-plant",),
        group="Intermediate",
    ),
    "tungsten-carbide": Recipe(
        "Tungsten carbide",
        time=1,
        ingredients={"carbon": 1, "sulfuric-acid": 10, "tungsten-ore": 2},
        products={"tungsten-carbide": 1},
        machines=(*ASSEMBLERS, "foundry"),
        group="Intermediate",
    ),
    "carbon-fiber": Recipe(
        "Carbon fiber",
        time=5,
        ingredients={"carbon": 1, "yumako-mash": 10},
        products={"carbon-fiber": 1},
        machines=("biochamber",),
        group="Intermediate",
    ),
    "toolbelt-equipment": Recipe(
        "Toolbelt equipment",
        time=10,
        ingredients={"advanced-circuit": 3, "carbon-fiber": 10},
        products={"toolbelt-equipment": 1},
        machines=(*ASSEMBLERS, "foundry"),
        group="Combat",
    ),
    "yumako-processing": Recipe(
        "Yumako processing",
        time=1,
        ingredients={"yumako": 1},
        products={"yumako-mash": 2, "yumako-seed": 0.02},
        machines=(*ASSEMBLERS, "biochamber"),
        group="Intermediate",
        recyclable=False,
    ),
    "jellynut-processing": Recipe(
        "Jellynut processing",
        time=1,
        ingredients={"jellynut": 1},
        products={"jelly": 4, "jellynut-seed": 0.02},
        machines=(*ASSEMBLERS, "biochamber"),
        group="Intermediate",
        recyclable=False,
    ),
    "bioflux": Recipe(
        "Bioflux",
        time=6,
        ingredients={"yumako-mash": 15, "jelly": 12},
        products={"bioflux": 4},
        machines=("biochamber",),
        group="Intermediate",
    ),
    "pentapod-egg": Recipe(
        "Pentapod egg",
        time=15,
        ingredients={"nutrients": 30, "pentapod-egg": 1, "water": 60},
        products={"pentapod-egg": 2},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "agricultural-science-pack": Recipe(
        "Agricultural science pack",
        time=4,
        ingredients={"bioflux": 1, "pentapod-egg": 1},
        products={"agricultural-science-pack": 1},
        machines=("biochamber",),
        group="Science",
    ),
    "iron-bacteria": Recipe(
        "Iron bacteria",
        time=1,
        ingredients={"jelly": 6},
        products={"iron-bacteria": 0.1, "spoilage": 4},
        machines=(*ASSEMBLERS, "biochamber"),
        group="Intermediate",
        recyclable=False,
    ),
    "copper-bacteria": Recipe(
        "Copper bacteria",
        time=1,
        ingredients={"yumako-mash": 3},
        products={"copper-bacteria": 0.1, "spoilage": 1},
        machines=(*ASSEMBLERS, "biochamber"),
        group="Intermediate",
        recyclable=False,
    ),
    "iron-bacteria-cultivation": Recipe(
        "Iron bacteria cultivation",
        time=4,
        ingredients={"iron-bacteria": 1, "bioflux": 1},
        products={"iron-bacteria": 4},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "copper-bacteria-cultivation": Recipe(
        "Copper bacteria cultivation",
        time=4,
        ingredients={"copper-bacteria": 1, "bioflux": 1},
        products={"copper-bacteria": 4},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "nutrients-from-yumako-mash": Recipe(
        "Nutrients from yumako mash",
        time=4,
        ingredients={"yumako-mash": 4},
        products={"nutrients": 6},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "nutrients-from-bioflux": Recipe(
        "Nutrients from bioflux",
        time=2,
        ingredients={"bioflux": 5},
        products={"nutrients": 40},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "nutrients-from-spoilage": Recipe(
        "Nutrients from spoilage",
        time=2,
        ingredients={"spoilage": 10},
        products={"nutrients": 1},
        machines=(*ASSEMBLERS, "biochamber"),
        group="Intermediate",
        recyclable=False,
    ),
    "nutrients-from-biter-egg": Recipe(
        "Nutrients from biter egg",
        time=2,
        ingredients={"biter-egg": 1},
        products={"nutrients": 20},
        machines=(*ASSEMBLERS, "biochamber"),
        group="Intermediate",
        recyclable=False,
    ),
    "rocket-fuel-from-jelly": Recipe(
        "Rocket fuel from jelly",
        time=10,
        ingredients={"bioflux": 2, "jelly": 30, "water": 30},
        products={"rocket-fuel": 1},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "bioplastic": Recipe(
        "Bioplastic",
        time=2,
        ingredients={"yumako-mash": 4, "bioflux": 1},
        products={"plastic-bar": 3},
        machines=("biochamber",),
        group="Intermediate",
        recyclable=False,
    ),
    "biolubricant": Recipe(
        "Biolubricant",
        time=3,
        ingredients={"jelly": 60},
        products={"lubricant": 20},
        machines=("biochamber",),
        group="Fluids",
        recyclable=False,
    ),
    "artificial-yumako-soil": Recipe(
        "Artificial yumako soil",
        time=2,
        ingredients={"landfill": 5, "nutrients": 50, "yumako-seed": 2},
        products={"artificial-yumako-soil": 10},
        machines=ASSEMBLERS,
        group="Intermediate",
    ),
    "artificial-jellynut-soil": Recipe(
        "Artificial jellynut soil",
        time=2,
        ingredients={"landfill": 5, "nutrients": 50, "jellynut-seed": 2},
        products={"artificial-jellynut-soil": 10},
        machines=ASSEMBLERS,
        group="Intermediate",
    ),
    "agricultural-tower": Recipe(
        "Agricultural tower",
        time=10,
        ingredients={"electronic-circuit": 3, "landfill": 1, "spoilage": 20, "steel-plate": 10},
        products={"agricultural-tower": 1},
        machines=ASSEMBLERS,
        group="Production",
    ),
    "biochamber": Recipe(
        "Biochamber",
        time=20,
        ingredients={"electronic-circuit": 5, "iron-plate": 20, "landfill": 1, "nutrients": 5, "pentapod-egg": 1},
        products={"biochamber": 1},
        machines=("biochamber", *ASSEMBLERS),
        group="Production",
    ),
    "inserter": Recipe(
        "Inserter",
        time=0.5,
        ingredients={"electronic-circuit": 1, "iron-gear-wheel": 1, "iron-plate": 1},
        products={"inserter": 1},
        machines=ASSEMBLERS,
        group="Logistics",
    ),
    "fast-inserter": Recipe(
        "Fast inserter",
        time=0.5,
        ingredients={"electronic-circuit": 2, "inserter": 1, "iron-plate": 2},
        products={"fast-inserter": 1},
        machines=ASSEMBLERS,
        group="Logistics",
    ),
    "bulk-inserter": Recipe(
        "Bulk inserter",
        time=0.5,
        ingredients={"advanced-circuit": 1, "electronic-circuit": 15, "fast-inserter": 1, "iron-gear-wheel": 15},
        products={"bulk-inserter": 1},
        machines=ASSEMBLERS,
        group="Logistics",
    ),
    "stack-inserter": Recipe(
        "Stack inserter",
        time=0.5,
        ingredients={"bulk-inserter": 1, "carbon-fiber": 2, "jelly": 10, "processing-unit": 1},
        products={"stack-inserter": 1},
        machines=ASSEMBLERS,
        group="Logistics",
    ),
}


# Items worth upcycling in a pure recycler loop (one that just recycles the item back into itself), with the
# crafting time the recycler's time is derived from. Neither has a recipe the recycler reverses.
LOOP_ITEMS = {"tungsten-ore": 1.0, "biter-egg": 10.0, "uranium-238": 12.0}  # U-238: uranium processing's 12 s

RECYCLE_YIELD = 0.25
RECYCLE_TIME_FACTOR = 1 / 16


@dataclass(frozen=True)
class Recycling:
    """What a recycler does with an item, derived from the item's one recyclable recipe."""

    item: str
    recipe: str
    # Items consumed by one recycling craft, which is how many of the item the recipe makes
    items_per_craft: float
    # Base time of one recycling craft in seconds
    time: float
    # Items returned per ONE item recycled (expected value; fluids are never returned)
    outputs: dict[str, float]

    @property
    def time_per_item(self) -> float:
        """Base time to recycle a single item, the unit the quality loops work in."""
        return self.time / self.items_per_craft


def _build_recycling() -> dict[str, Recycling]:
    """Derive the recycling of every item from its recyclable recipe, checking that there is only one."""
    res: dict[str, Recycling] = {}
    for key, recipe in RECIPES.items():
        if not recipe.recyclable:
            continue
        for item, amount in recipe.products.items():
            if ITEMS[item].fluid:
                continue
            assert item not in res, f"{item} has two recyclable recipes: {res[item].recipe} and {key}"
            res[item] = Recycling(
                item=item,
                recipe=key,
                items_per_craft=amount,
                time=recipe.recycle_time if recipe.recycle_time is not None else recipe.time * RECYCLE_TIME_FACTOR,
                outputs={
                    ingredient: RECYCLE_YIELD * n / amount
                    for ingredient, n in recipe.ingredients.items()
                    if not ITEMS[ingredient].fluid
                },
            )
    return res


RECYCLING = _build_recycling()


def recycling(item: str) -> Recycling:
    """The recycling of an item, i.e. what one recycler craft consumes, returns and how long it takes."""
    return RECYCLING[item]


def recipe_data() -> dict:
    """Serialisable recipes and items, for the frontend's recipe picker."""
    return {
        "items": {key: {"name": i.name, "icon": i.icon} for key, i in ITEMS.items()},
        "groups": list(GROUPS),
        "loop_items": LOOP_ITEMS,
        "recipes": {
            key: {
                "name": r.name,
                "time": r.time,
                "ingredients": r.ingredients,
                "products": r.products,
                "machines": list(r.machines),
                "group": r.group,
                "icon": ITEMS[next(iter(r.products))].icon,
            }
            for key, r in RECIPES.items()
        },
    }
