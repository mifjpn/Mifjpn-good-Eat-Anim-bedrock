from pathlib import Path
import numpy as np
from PIL import Image

from eat_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

CONSUMABLES = [
    ("apple",                  "bite_round", (0.82, 0.14, 0.16), (0.96, 0.90, 0.72), (0.36, 0.22, 0.12),   0,   0, 115, False, 101),
    ("golden_apple",           "bite_round", (0.97, 0.78, 0.18), (0.99, 0.88, 0.42), (0.52, 0.36, 0.14), 240,  45,  32, False, 113),
    ("enchanted_golden_apple", "bite_round", (0.98, 0.80, 0.22), (1.00, 0.90, 0.48), (0.64, 0.32, 0.76), 245, 110,  26, True,  127),
    ("baked_potato",           "bite_round", (0.74, 0.52, 0.26), (0.96, 0.88, 0.54), (0.98, 0.92, 0.62),   0,   0, 176, False, 139),
    ("potato",                 "bite_round", (0.80, 0.64, 0.38), (0.94, 0.88, 0.64), (0.62, 0.48, 0.26),   0,   0, 182, False, 149),
    ("poisonous_potato",       "bite_round", (0.68, 0.66, 0.32), (0.58, 0.78, 0.28), (0.36, 0.56, 0.18),   0,  28, 178, False, 157),
    ("beetroot",               "bite_round", (0.56, 0.12, 0.22), (0.72, 0.18, 0.30), (0.28, 0.62, 0.22),   0,   0, 156, False, 167),
    ("chorus_fruit",           "bite_round", (0.54, 0.34, 0.58), (0.84, 0.70, 0.88), (0.34, 0.18, 0.38),   0,  48, 142, False, 179),
    ("spider_eye",             "bite_round", (0.64, 0.10, 0.18), (0.36, 0.06, 0.14), (0.84, 0.78, 0.68),   0,  25,  72, False, 191),
    ("pufferfish",             "bite_round", (0.88, 0.72, 0.26), (0.94, 0.90, 0.78), (0.34, 0.58, 0.68),   0,   0, 148, False, 199),
    ("bread",                  "bite_slab",  (0.76, 0.50, 0.20), (0.93, 0.84, 0.60), (0.58, 0.34, 0.12),   0,   0, 184, False, 211),
    ("cooked_beef",            "bite_slab",  (0.46, 0.22, 0.13), (0.64, 0.34, 0.22), (0.28, 0.13, 0.08),   0,   0, 138, False, 223),
    ("beef",                   "bite_slab",  (0.78, 0.20, 0.20), (0.86, 0.28, 0.26), (0.94, 0.86, 0.78),   0,   0, 118, False, 233),
    ("cooked_porkchop",        "bite_slab",  (0.76, 0.52, 0.32), (0.88, 0.72, 0.54), (0.54, 0.32, 0.16),   0,   0, 136, False, 241),
    ("porkchop",               "bite_slab",  (0.88, 0.46, 0.46), (0.92, 0.58, 0.56), (0.96, 0.90, 0.86),   0,   0, 118, False, 251),
    ("cooked_mutton",          "bite_slab",  (0.54, 0.26, 0.16), (0.72, 0.42, 0.28), (0.88, 0.80, 0.68),   0,   0, 140, False, 263),
    ("mutton",                 "bite_slab",  (0.80, 0.24, 0.24), (0.88, 0.34, 0.32), (0.95, 0.90, 0.84),   0,   0, 120, False, 271),
    ("cooked_chicken",         "bite_slab",  (0.78, 0.48, 0.22), (0.94, 0.86, 0.72), (0.92, 0.88, 0.80),   0,   0, 132, False, 281),
    ("chicken",                "bite_slab",  (0.92, 0.68, 0.62), (0.96, 0.78, 0.72), (0.96, 0.92, 0.88),   0,   0, 116, False, 293),
    ("cooked_rabbit",          "bite_slab",  (0.72, 0.44, 0.22), (0.90, 0.78, 0.62), (0.52, 0.28, 0.14),   0,   0, 138, False, 307),
    ("rabbit",                 "bite_slab",  (0.88, 0.60, 0.54), (0.94, 0.72, 0.66), (0.95, 0.90, 0.84),   0,   0, 120, False, 317),
    ("cooked_cod",             "bite_slab",  (0.76, 0.58, 0.36), (0.94, 0.88, 0.76), (0.52, 0.38, 0.22),   0,   0, 142, False, 331),
    ("cod",                    "bite_slab",  (0.68, 0.58, 0.50), (0.88, 0.78, 0.72), (0.46, 0.38, 0.34),   0,   0, 108, False, 347),
    ("cooked_salmon",          "bite_slab",  (0.76, 0.38, 0.22), (0.90, 0.54, 0.36), (0.44, 0.24, 0.16),   0,   0, 136, False, 359),
    ("salmon",                 "bite_slab",  (0.62, 0.26, 0.24), (0.88, 0.46, 0.36), (0.42, 0.48, 0.46),   0,   0, 106, False, 367),
    ("tropical_fish",          "bite_slab",  (0.94, 0.46, 0.16), (0.96, 0.82, 0.68), (0.96, 0.94, 0.92),   0,   0, 108, False, 379),
    ("cookie",                 "bite_slab",  (0.76, 0.50, 0.24), (0.84, 0.62, 0.34), (0.28, 0.16, 0.10),   0,   0, 188, False, 389),
    ("pumpkin_pie",            "bite_slab",  (0.84, 0.46, 0.16), (0.78, 0.38, 0.12), (0.84, 0.66, 0.38),   0,   0, 176, False, 401),
    ("melon_slice",            "bite_slab",  (0.86, 0.20, 0.22), (0.92, 0.32, 0.30), (0.24, 0.64, 0.22),   0,   0, 112, False, 419),
    ("dried_kelp",             "bite_slab",  (0.20, 0.26, 0.18), (0.28, 0.36, 0.24), (0.14, 0.18, 0.12),   0,   0, 196, False, 431),
    ("rotten_flesh",           "bite_slab",  (0.56, 0.26, 0.18), (0.44, 0.52, 0.22), (0.34, 0.16, 0.12),   0,   0, 168, False, 443),
    ("carrot",                 "bite_taper", (0.94, 0.46, 0.12), (0.98, 0.60, 0.22), (0.24, 0.68, 0.22),   0,   0, 152, False, 457),
    ("golden_carrot",          "bite_taper", (0.97, 0.78, 0.18), (1.00, 0.88, 0.38), (0.36, 0.84, 0.42), 240,  48,  32, False, 467),
    ("sweet_berries",          "bite_taper", (0.78, 0.12, 0.18), (0.90, 0.24, 0.28), (0.20, 0.56, 0.22),   0,   0, 118, False, 479),
    ("glow_berries",           "bite_taper", (0.98, 0.68, 0.18), (1.00, 0.88, 0.42), (0.28, 0.66, 0.26),   0, 225,  96, False, 491),
    ("mushroom_stew",          "sip_bowl",   (0.48, 0.30, 0.16), (0.76, 0.56, 0.42), (0.82, 0.26, 0.22),   0,   0, 164, False, 503),
    ("beetroot_soup",          "sip_bowl",   (0.48, 0.30, 0.16), (0.64, 0.14, 0.22), (0.80, 0.24, 0.32),   0,   0, 164, False, 521),
    ("rabbit_stew",            "sip_bowl",   (0.48, 0.30, 0.16), (0.78, 0.50, 0.26), (0.92, 0.54, 0.16),   0,   0, 164, False, 541),
    ("suspicious_stew",        "sip_bowl",   (0.48, 0.30, 0.16), (0.58, 0.78, 0.32), (0.86, 0.92, 0.42),   0,  36, 164, False, 557),
    ("honey_bottle",           "sip_vessel", (0.78, 0.90, 0.96), (0.96, 0.64, 0.12), (0.56, 0.36, 0.18),  25,  40,  28, False, 571),
    ("ominous_bottle",         "sip_vessel", (0.34, 0.44, 0.52), (0.16, 0.68, 0.72), (0.48, 0.34, 0.22),  45, 165,  32, False, 587),
    ("milk_bucket",            "sip_vessel", (0.74, 0.77, 0.82), (0.97, 0.97, 0.95), (0.48, 0.52, 0.58), 235,   0,  46, False, 601),
]


def synthesize_consumable_atlas(out_dir: Path, stem: str, outer_c, inner_c, accent_c, mv: int, ev: int, rv: int, seed: int):
    s = 32
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    n1 = fbm_2d(xx * 14.0, yy * 14.0, octaves=3, seed=seed)
    n2 = fbm_2d(xx * 24.0 + 2.0, yy * 24.0, octaves=3, seed=seed + 29)

    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    oc = np.array(outer_c, dtype=np.float32) * (0.76 + 0.36 * n1[..., None])
    ic = np.array(inner_c, dtype=np.float32) * (0.80 + 0.30 * n2[..., None])
    ac = np.array(accent_c, dtype=np.float32) * (0.76 + 0.34 * n1[..., None])
    bc = oc * 0.72

    rgb = np.zeros((s, s, 3), dtype=np.float32)
    rgb = np.where(tl[..., None], np.clip(oc, 0.0, 1.0), rgb)
    rgb = np.where(tr[..., None], np.clip(ic, 0.0, 1.0), rgb)
    rgb = np.where(bl[..., None], np.clip(ac, 0.0, 1.0), rgb)
    rgb = np.where(br[..., None], np.clip(bc, 0.0, 1.0), rgb)

    h = np.where(tl, 0.56 + n1 * 0.16, np.where(tr, 0.48 + n2 * 0.14, np.where(bl, 0.66 + n1 * 0.12, 0.42 + n1 * 0.10)))
    m = np.where(tl | br, float(mv), 0.0).astype(np.uint8)
    e = np.where(tr, float(ev), np.where(tl, float(ev // 2), 0.0)).astype(np.uint8)
    r = np.where(tl | br, float(rv), np.where(tr, float(max(20, rv - 25)), 160.0)).astype(np.uint8)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1)
    norm = height_to_normal_dx(h, strength=3.4)
    mer = np.stack([m, e, r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
    save_pbr_triplet(out_dir, stem, rgba, norm, mer)


def build_pocket_eating_geometries_and_animations(pack_root: Path):
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_eat"

    write_json_nobom(anim_dir / "mifjpn_humanoid_eat.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.humanoid.use_item_progress": {
                "loop": True,
                "bones": {
                    "rightarm": {
                        "rotation": [
                            "variable.use_item_startup_progress * -62.0 + variable.use_item_interval_progress * 13.5 * math.sin(q.life_time * 760.0)",
                            "variable.use_item_startup_progress * -24.0 + math.cos(q.life_time * 520.0) * 3.2 * variable.use_item_interval_progress",
                            "variable.use_item_startup_progress * -11.0 + math.sin(q.life_time * 380.0) * 2.5 * variable.use_item_interval_progress"
                        ],
                        "position": [
                            "variable.use_item_startup_progress * -0.65",
                            "variable.use_item_startup_progress * 0.55 + math.abs(math.sin(q.life_time * 760.0)) * 0.35 * variable.use_item_interval_progress",
                            "variable.use_item_startup_progress * -0.85"
                        ]
                    },
                    "head": {
                        "rotation": [
                            "this + variable.use_item_interval_progress * 4.2 * math.sin(q.life_time * 760.0) + variable.use_item_startup_progress * 5.0",
                            "this + variable.use_item_interval_progress * 1.6 * math.cos(q.life_time * 380.0)",
                            "this"
                        ]
                    }
                }
            }
        }
    })

    geos = {
        "bite_round": [
            {"name": "bite_base", "piv": [0.0, 1.2, 0.0], "cubes": [
                {"origin": [-2.2, 0.0, -2.2], "size": [4.4, 2.1, 4.4], "uv": [0, 0]}
            ]},
            {"name": "bite_mid", "piv": [0.0, 3.0, 0.0], "cubes": [
                {"origin": [-2.4, 2.0, -2.4], "size": [4.8, 2.0, 4.8], "uv": [0, 0]},
                {"origin": [-1.8, 2.1, -1.8], "size": [3.6, 1.95, 3.6], "uv": [16, 0]}
            ]},
            {"name": "bite_tip", "piv": [0.0, 4.8, 0.0], "cubes": [
                {"origin": [-2.1, 3.9, -2.1], "size": [4.2, 1.8, 4.2], "uv": [0, 0]},
                {"origin": [-0.4, 5.6, -0.4], "size": [0.8, 1.1, 0.8], "uv": [0, 16]}
            ]}
        ],
        "bite_slab": [
            {"name": "bite_base", "piv": [0.0, 1.2, 0.0], "cubes": [
                {"origin": [-2.6, 0.0, -1.1], "size": [5.2, 2.4, 2.2], "uv": [0, 0]}
            ]},
            {"name": "bite_mid", "piv": [0.0, 3.5, 0.0], "cubes": [
                {"origin": [-2.7, 2.3, -1.15],"size": [5.4, 2.4, 2.3], "uv": [0, 0]},
                {"origin": [-2.1, 2.4, -0.85],"size": [4.2, 2.35, 1.7],"uv": [16, 0]}
            ]},
            {"name": "bite_tip", "piv": [0.0, 5.6, 0.0], "cubes": [
                {"origin": [-2.4, 4.6, -1.05],"size": [4.8, 2.2, 2.1], "uv": [0, 0]}
            ]}
        ],
        "bite_taper": [
            {"name": "bite_base", "piv": [0.0, 1.2, 0.0], "cubes": [
                {"origin": [-1.1, 0.0, -1.1], "size": [2.2, 2.5, 2.2], "uv": [0, 0]}
            ]},
            {"name": "bite_mid", "piv": [0.0, 3.6, 0.0], "cubes": [
                {"origin": [-1.5, 2.4, -1.5], "size": [3.0, 2.5, 3.0], "uv": [0, 0]},
                {"origin": [-1.1, 2.5, -1.1], "size": [2.2, 2.45, 2.2],"uv": [16, 0]}
            ]},
            {"name": "bite_tip", "piv": [0.0, 5.8, 0.0], "cubes": [
                {"origin": [-1.8, 4.8, -1.8], "size": [3.6, 2.0, 3.6], "uv": [0, 0]},
                {"origin": [-1.0, 6.7, -1.0], "size": [2.0, 1.2, 2.0], "uv": [0, 16]}
            ]}
        ],
        "sip_bowl": [
            {"name": "vessel_body", "piv": [0.0, 1.5, 0.0], "cubes": [
                {"origin": [-2.6, 0.0, -2.6], "size": [5.2, 1.0, 5.2], "uv": [16, 16]},
                {"origin": [-3.2, 0.9, -3.2], "size": [6.4, 2.4, 6.4], "uv": [0, 0]}
            ]},
            {"name": "liquid_fill", "piv": [0.0, 2.8, 0.0], "cubes": [
                {"origin": [-2.6, 2.1, -2.6], "size": [5.2, 1.1, 5.2], "uv": [16, 0]},
                {"origin": [-1.1, 3.0, -1.1], "size": [2.2, 0.6, 2.2], "uv": [0, 16]}
            ]}
        ],
        "sip_vessel": [
            {"name": "vessel_body", "piv": [0.0, 2.5, 0.0], "cubes": [
                {"origin": [-2.1, 0.0, -2.1], "size": [4.2, 5.2, 4.2], "uv": [0, 0]},
                {"origin": [-1.3, 5.1, -1.3], "size": [2.6, 1.6, 2.6], "uv": [0, 16]}
            ]},
            {"name": "liquid_fill", "piv": [0.0, 2.4, 0.0], "cubes": [
                {"origin": [-1.75, 0.4, -1.75],"size": [3.5, 4.3, 3.5], "uv": [16, 0]}
            ]}
        ]
    }

    for g_name, parts in geos.items():
        bones = [
            {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
            {"name": "eat_motion", "parent": "root_item", "pivot": [0.0, 3.0, 0.0]}
        ]
        for p in parts:
            bones.append({
                "name": p["name"],
                "parent": "eat_motion",
                "pivot": p["piv"],
                "cubes": p["cubes"]
            })

        write_json_nobom(models_dir / f"mifjpn_eat_{g_name}.geo.json", {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": f"geometry.mifjpn.eat_{g_name}",
                    "texture_width": 32,
                    "texture_height": 32,
                    "visible_bounds_width": 2,
                    "visible_bounds_height": 2,
                    "visible_bounds_offset": [0, 0.25, 0]
                },
                "bones": bones
            }]
        })

    eat_p = "(1.0 - q.main_hand_item_use_duration / math.max(q.main_hand_item_max_duration, 1.0))"
    is_using = "(q.main_hand_item_use_duration > 0.0)"

    write_json_nobom(anim_dir / "mifjpn_eat_stages.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.eat_bite.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.8, -2.5, -1.6],
                        "rotation": [12.0, -24.0, -6.0],
                        "scale": 0.80
                    },
                    "eat_motion": {
                        "position": [
                            f"{is_using} ? (-3.2 + math.sin(q.life_time * 420.0) * 0.22) : 0.0",
                            f"{is_using} ? (1.4 + math.abs(math.sin(q.life_time * 780.0)) * 1.15) : (math.sin(q.life_time * 110.0) * 0.08)",
                            f"{is_using} ? (-1.8 + math.cos(q.life_time * 780.0) * 0.35) : 0.0"
                        ],
                        "rotation": [
                            f"{is_using} ? (18.0 + math.sin(q.life_time * 780.0) * 11.0) : 0.0",
                            f"{is_using} ? (16.0 + math.cos(q.life_time * 390.0) * 4.5) : 0.0",
                            f"{is_using} ? (8.0 + math.sin(q.life_time * 520.0) * 3.5) : 0.0"
                        ]
                    },
                    "bite_tip": {
                        "scale": f"({is_using} && {eat_p} > 0.32) ? 0.0 : 1.0"
                    },
                    "bite_mid": {
                        "scale": f"({is_using} && {eat_p} > 0.66) ? 0.0 : 1.0"
                    }
                }
            },
            "animation.mifjpn.eat_bite.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.2, -1.4],
                        "rotation": [72.0, 4.0, 0.0],
                        "scale": 0.72
                    },
                    "bite_tip": {
                        "scale": f"({is_using} && {eat_p} > 0.32) ? 0.0 : 1.0"
                    },
                    "bite_mid": {
                        "scale": f"({is_using} && {eat_p} > 0.66) ? 0.0 : 1.0"
                    }
                }
            },
            "animation.mifjpn.eat_sip.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.8, -2.6, -1.6],
                        "rotation": [10.0, -22.0, -4.0],
                        "scale": 0.78
                    },
                    "eat_motion": {
                        "position": [
                            f"{is_using} ? -3.4 : 0.0",
                            f"{is_using} ? (1.5 + math.sin(q.life_time * 620.0) * 0.32) : (math.sin(q.life_time * 110.0) * 0.08)",
                            f"{is_using} ? -2.0 : 0.0"
                        ],
                        "rotation": [
                            f"{is_using} ? (46.0 + {eat_p} * 18.0 + math.sin(q.life_time * 620.0) * 4.5) : 0.0",
                            f"{is_using} ? 18.0 : 0.0",
                            "0.0"
                        ]
                    },
                    "liquid_fill": {
                        "scale": [
                            "1.0",
                            f"{is_using} ? math.clamp(1.0 - {eat_p} * 0.82, 0.15, 1.0) : 1.0",
                            "1.0"
                        ]
                    }
                }
            },
            "animation.mifjpn.eat_sip.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.2, -1.5],
                        "rotation": [70.0, 4.0, 0.0],
                        "scale": 0.70
                    },
                    "liquid_fill": {
                        "scale": [
                            "1.0",
                            f"{is_using} ? math.clamp(1.0 - {eat_p} * 0.82, 0.15, 1.0) : 1.0",
                            "1.0"
                        ]
                    }
                }
            }
        }
    })

    for item_id, mode, oc, ic, ac, mv, ev, rv, is_glint, seed in CONSUMABLES:
        atlas_stem = f"eat3d_{item_id}"
        synthesize_consumable_atlas(ent_tex_dir, atlas_stem, oc, ic, ac, mv, ev, rv, seed)

        is_sip = mode.startswith("sip_")
        fp_key = "animation.mifjpn.eat_sip.first_person" if is_sip else "animation.mifjpn.eat_bite.first_person"
        tp_key = "animation.mifjpn.eat_sip.third_person" if is_sip else "animation.mifjpn.eat_bite.third_person"
        mat_def = "entity_alphatest_glint" if is_glint else "entity_alphatest"

        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": mat_def,
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_eat/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": f"geometry.mifjpn.eat_{mode}"
                    },
                    "animations": {
                        "fp_eat": fp_key,
                        "tp_eat": tp_key
                    },
                    "scripts": {
                        "animate": [
                            {"fp_eat": "c.is_first_person"},
                            {"tp_eat": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    n1 = fbm_2d(xx * 10.0 + 3.0, yy * 10.0 + 3.0, octaves=4, seed=211)

    bg = (
        np.array([0.09, 0.06, 0.05], np.float32) * (1.0 - np.clip(r * 0.55, 0.0, 0.72))[..., None]
        + np.array([0.52, 0.24, 0.10], np.float32) * np.exp(-(r ** 2) * 2.1)[..., None] * 0.70
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.96, 0.74, 0.24], np.float32), bg)

    ax, ay = xx + 0.06, yy - 0.06
    apple_r = (ax / 0.46) ** 2 + ((ay - 0.05 * np.abs(ax)) / 0.44) ** 2
    in_apple = apple_r <= 1.0

    b1 = ((ax - 0.34) / 0.18) ** 2 + ((ay + 0.14) / 0.18) ** 2 <= 1.0
    b2 = ((ax - 0.42) / 0.19) ** 2 + ((ay - 0.04) / 0.19) ** 2 <= 1.0
    b3 = ((ax - 0.33) / 0.17) ** 2 + ((ay - 0.20) / 0.17) ** 2 <= 1.0
    bite_cut = b1 | b2 | b3

    b_rim = (
        (((ax - 0.34) / 0.26) ** 2 + ((ay + 0.14) / 0.26) ** 2 <= 1.0)
        | (((ax - 0.42) / 0.27) ** 2 + ((ay - 0.04) / 0.27) ** 2 <= 1.0)
        | (((ax - 0.33) / 0.25) ** 2 + ((ay - 0.20) / 0.25) ** 2 <= 1.0)
    )

    in_skin = in_apple & (~bite_cut)
    in_flesh = in_skin & b_rim

    dome = np.sqrt(np.clip(1.0 - np.minimum(apple_r, 1.0), 0.0, 1.0))
    spec = np.exp(-(((ax + 0.16) / 0.14) ** 2 + ((ay + 0.16) / 0.12) ** 2))
    skin_col = (
        np.array([0.84, 0.14, 0.16], np.float32) * (0.52 + 0.58 * dome[..., None]) * (0.88 + 0.22 * n1[..., None])
        + np.array([1.0, 0.86, 0.72], np.float32) * spec[..., None] * 0.55
    )
    flesh_col = np.array([0.97, 0.91, 0.72], np.float32) * (0.80 + 0.24 * n1[..., None])

    in_stem = (np.abs(ax + 0.02 * (ay + 0.48) * 8.0) <= 0.035) & (ay >= -0.62) & (ay <= -0.36)
    lx = (ax + 0.16) * 0.8 - (ay + 0.50) * 0.6
    ly = (ax + 0.16) * 0.6 + (ay + 0.50) * 0.8
    in_leaf = ((lx / 0.18) ** 2 + (ly / 0.085) ** 2) <= 1.0

    ang = np.arctan2(yy + 0.05, xx - 0.15)
    arc1 = (np.abs(r - 0.68) <= 0.022) & (ang > -0.95) & (ang < 0.55)
    arc2 = (np.abs(r - 0.78) <= 0.016) & (ang > -0.75) & (ang < 0.35)

    crumbs = np.zeros((res, res), dtype=bool)
    for cx, cy, cr in [(0.52, -0.28, 0.042), (0.66, -0.10, 0.035), (0.58, 0.14, 0.046), (0.72, -0.32, 0.028), (0.46, -0.44, 0.030)]:
        crumbs |= (((xx - cx) / cr) ** 2 + ((yy - cy) / cr) ** 2) <= 1.0

    canvas = bg.copy()
    canvas = np.where(in_skin[..., None], np.clip(skin_col, 0.0, 1.0), canvas)
    canvas = np.where(in_flesh[..., None], np.clip(flesh_col, 0.0, 1.0), canvas)
    canvas = np.where(in_stem[..., None], np.array([0.38, 0.22, 0.11], np.float32), canvas)
    canvas = np.where(in_leaf[..., None], np.array([0.26, 0.72, 0.24], np.float32) * (0.8 + 0.3 * n1[..., None]), canvas)
    canvas = np.where((arc1 | arc2)[..., None], np.array([1.00, 0.84, 0.36], np.float32), canvas)
    canvas = np.where(crumbs[..., None], np.array([0.98, 0.88, 0.58], np.float32), canvas)

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)