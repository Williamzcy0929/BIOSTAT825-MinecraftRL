"""Policy inputs derived exclusively from RGB, player inventory, actions and time."""

import numpy as np

HORIZON = 18000
ITEMS = (
    ("diamond_sword", 1),
    ("bow", 1),
    ("diamond_pickaxe", 1),
    ("cobblestone", 256),
    ("cooked_beef", 32),
    ("water_bucket", 1),
    ("golden_apple", 8),
    ("white_bed", 4),
    ("tnt", 64),
    ("arrow", 1),
)
DURABLE = (
    "diamond_sword",
    "bow",
    "diamond_pickaxe",
    "flint_and_steel",
    "diamond_helmet",
    "diamond_chestplate",
    "diamond_leggings",
    "diamond_boots",
)
STATE_SIZE = 3 + len(ITEMS) + len(DURABLE) + 1 + 9 + 3 + 49


def item_name(stack):
    return stack["item"].removeprefix("minecraft:")


def selected(player):
    return next(
        (
            item_name(s)
            for s in player["stacks"]
            if s["slot"] == player["selected_slot"]
        ),
        "",
    )


def state(player, ticks, held, since_flint, action):
    stacks = player["stacks"]
    counts = [
        sum(s["count"] for s in stacks if item_name(s) == item) / maximum
        for item, maximum in ITEMS
    ]
    durable = [
        max(
            (
                1 - s["damage"] / s["max_damage"]
                for s in stacks
                if item_name(s) == item and s["max_damage"] > 0
            ),
            default=0,
        )
        for item in DURABLE
    ]
    bed = any(s["slot"] == 7 and item_name(s) == "white_bed" for s in stacks)
    slot = [float(player["selected_slot"] == i) for i in range(9)]
    previous = [float(action == i) for i in range(49)]
    return np.clip(
        np.array(
            [
                player["health"] / 20,
                player["food"] / 20,
                player.get("absorption", 0) / 20,
                *counts,
                *durable,
                bed,
                *slot,
                held / 32,
                since_flint / HORIZON,
                1 - ticks / HORIZON,
                *previous,
            ],
            dtype=np.float32,
        ),
        0,
        1,
    )
