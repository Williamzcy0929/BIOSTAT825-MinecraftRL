"""Four vanilla client ticks for each EndFight-v3 discrete action."""

MOVES = ("forward", "back", "left", "right")
KEYS = (
    *MOVES,
    "attack",
    "use",
    "jump",
    "sprint",
    "sneak",
    "drop",
    "inventory",
    *(f"hotbar.{i}" for i in range(1, 10)),
)


def buttons(action, phase):
    if action not in range(49) or phase not in range(4):
        raise ValueError("Expected action 0..48 and phase 0..3")
    keys = dict.fromkeys(KEYS, False)
    keys.update(camera_yaw=0.0, camera_pitch=0.0)
    pressed = ()
    if 1 <= action <= 12:
        pressed = (MOVES[(action - 1) % 4],)
        if action >= 5:
            pressed += ("attack" if action <= 8 else "use",)
    elif 13 <= action <= 18:
        pressed = (
            ("attack",),
            ("use",),
            ("jump",),
            ("forward", "jump"),
            ("forward", "sprint"),
            ("sneak",),
        )[action - 13]
    elif 19 <= action <= 34:
        offset = (action - 19) % 8
        if phase == 0:
            keys["camera_yaw" if offset < 4 else "camera_pitch"] = (-4, -0.5, 0.5, 4)[
                offset % 4
            ]
        keys["use"] = action >= 27
    elif 35 <= action <= 41:
        pressed = (f"hotbar.{action - 34}",)
    elif 42 <= action <= 44:
        pressed = (
            ("forward", "sneak", "use"),
            ("forward", "jump", "use"),
            ("sneak", "use"),
        )[action - 42]
    elif action in (45, 48):
        pressed = ("hotbar.8" if action == 45 else "hotbar.9",)
    elif action in (46, 47) and phase == 0:
        pressed = ("sneak", "use") if action == 47 else ("use",)
    keys.update(dict.fromkeys(pressed, True))
    return keys
