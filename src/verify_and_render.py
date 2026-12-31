#!/usr/bin/env python3
"""Independent Anvil/NBT integrity verifier + aerial, 3D isometric, and interior cutaway renderer."""

import io
import json
import math
import multiprocessing as mp
import os
import struct
import time
import zipfile
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import nbtlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
WORLD_DIR = os.path.join(BASE_DIR, "Firat_Universitesi")
ZIP_PATH = os.path.join(BASE_DIR, "Firat_Universitesi_MC_1_20_4.zip")
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/3a0199ff-497d-4cae-8b13-68c81c7b6b43"

# Color palette (R, G, B) for realistic rendering directly from .mca blocks
BLOCK_COLORS: Dict[str, Tuple[int, int, int]] = {
    "minecraft:air": (0, 0, 0),
    "minecraft:grass_block": (106, 152, 72),
    "minecraft:short_grass": (102, 148, 68),
    "minecraft:dirt": (134, 96, 67),
    "minecraft:stone": (128, 128, 128),
    "minecraft:deepslate": (78, 78, 84),
    "minecraft:bedrock": (52, 52, 52),
    "minecraft:gravel": (134, 128, 124),
    "minecraft:smooth_stone": (160, 160, 160),
    "minecraft:polished_andesite": (148, 152, 150),
    "minecraft:polished_diorite": (206, 206, 206),
    "minecraft:polished_granite": (156, 108, 92),
    "minecraft:polished_deepslate": (72, 74, 80),
    "minecraft:stone_bricks": (126, 126, 126),
    "minecraft:cobblestone": (118, 118, 118),
    "minecraft:cobblestone_wall": (116, 116, 116),
    "minecraft:smooth_quartz": (236, 232, 224),
    "minecraft:quartz_block": (234, 230, 222),
    "minecraft:quartz_pillar": (228, 224, 214),
    "minecraft:quartz_stairs": (232, 228, 220),
    "minecraft:smooth_quartz_slab": (232, 228, 220),
    "minecraft:quartz_slab": (232, 228, 220),
    "minecraft:smooth_stone_slab": (168, 168, 168),
    "minecraft:white_concrete": (224, 228, 230),
    "minecraft:light_gray_concrete": (142, 146, 150),
    "minecraft:gray_concrete": (64, 68, 74),
    "minecraft:black_concrete": (24, 26, 30),
    "minecraft:black_concrete_powder": (26, 28, 32),
    "minecraft:light_blue_concrete": (58, 164, 206),
    "minecraft:cyan_concrete": (26, 134, 152),
    "minecraft:blue_concrete": (48, 66, 154),
    "minecraft:lime_concrete": (106, 178, 44),
    "minecraft:green_concrete": (76, 132, 36),
    "minecraft:red_concrete": (162, 38, 38),
    "minecraft:yellow_concrete": (234, 192, 40),
    "minecraft:white_terracotta": (212, 184, 168),
    "minecraft:light_gray_terracotta": (138, 108, 98),
    "minecraft:gray_terracotta": (58, 42, 36),
    "minecraft:brown_terracotta": (78, 52, 36),
    "minecraft:yellow_terracotta": (188, 134, 38),
    "minecraft:red_terracotta": (146, 62, 48),
    "minecraft:terracotta": (158, 98, 72),
    "minecraft:orange_terracotta": (168, 86, 46),
    "minecraft:blue_terracotta": (74, 92, 148),
    "minecraft:light_blue_terracotta": (114, 108, 138),
    "minecraft:lime_terracotta": (104, 118, 54),
    "minecraft:green_terracotta": (92, 106, 62),  # Fırat olive/sage green
    "minecraft:cyan_terracotta": (88, 94, 94),
    "minecraft:red_nether_bricks": (112, 26, 34),  # Fırat bordo!
    "minecraft:mud_bricks": (138, 104, 80),
    "minecraft:bricks": (156, 84, 66),
    "minecraft:smooth_sandstone": (218, 202, 158),
    "minecraft:cut_sandstone": (212, 196, 152),
    "minecraft:sandstone_wall": (210, 194, 148),
    "minecraft:calcite": (224, 224, 220),
    "minecraft:bone_block": (224, 220, 198),
    "minecraft:end_stone_bricks": (218, 218, 164),
    "minecraft:deepslate_bricks": (74, 74, 80),
    "minecraft:deepslate_tiles": (60, 62, 68),
    "minecraft:deepslate_tile_slab": (62, 64, 70),
    "minecraft:deepslate_tile_stairs": (58, 60, 66),
    "minecraft:polished_blackstone_stairs": (52, 48, 58),
    "minecraft:smooth_quartz_stairs": (234, 230, 222),
    "minecraft:iron_block": (212, 216, 220),
    "minecraft:iron_bars": (132, 136, 140),
    "minecraft:gold_block": (238, 196, 52),
    "minecraft:cyan_stained_glass": (92, 178, 198),
    "minecraft:light_blue_stained_glass": (130, 188, 226),
    "minecraft:blue_stained_glass": (64, 86, 182),
    "minecraft:gray_stained_glass": (76, 80, 86),
    "minecraft:black_stained_glass": (36, 38, 44),
    "minecraft:glass": (184, 218, 232),
    "minecraft:glass_pane": (180, 212, 226),
    "minecraft:tinted_glass": (96, 84, 108),
    "minecraft:water": (48, 106, 198),
    "minecraft:prismarine_bricks": (96, 166, 154),
    "minecraft:sea_lantern": (200, 236, 232),
    "minecraft:lantern": (244, 194, 96),
    "minecraft:shroomlight": (242, 174, 82),
    "minecraft:end_rod": (238, 234, 228),
    "minecraft:chain": (78, 86, 98),
    "minecraft:daylight_detector": (56, 86, 146),
    "minecraft:oak_planks": (168, 134, 82),
    "minecraft:birch_planks": (198, 182, 128),
    "minecraft:spruce_planks": (118, 88, 54),
    "minecraft:acacia_planks": (168, 92, 52),
    "minecraft:dark_oak_planks": (74, 48, 28),
    "minecraft:oak_slab": (164, 130, 80),
    "minecraft:dark_oak_slab": (72, 46, 26),
    "minecraft:oak_stairs": (166, 132, 82),
    "minecraft:spruce_stairs": (116, 86, 52),
    "minecraft:birch_stairs": (196, 180, 126),
    "minecraft:crimson_stairs": (138, 38, 66),
    "minecraft:oak_log": (106, 84, 52),
    "minecraft:spruce_log": (66, 48, 28),
    "minecraft:birch_log": (212, 210, 204),
    "minecraft:stripped_acacia_log": (174, 92, 58),  # Kütüphane louvers
    "minecraft:stripped_spruce_log": (112, 86, 52),
    "minecraft:oak_leaves": (66, 118, 42),
    "minecraft:spruce_leaves": (42, 82, 52),
    "minecraft:birch_leaves": (92, 138, 60),
    "minecraft:spruce_fence": (110, 82, 48),
    "minecraft:bookshelf": (138, 96, 56),
    "minecraft:chiseled_bookshelf": (148, 106, 66),
    "minecraft:red_wool": (168, 40, 38),
    "minecraft:white_wool": (236, 236, 236),
    "minecraft:blue_wool": (52, 60, 158),
    "minecraft:light_blue_wool": (62, 174, 216),
    "minecraft:red_carpet": (166, 38, 38),
    "minecraft:lime_carpet": (112, 184, 34),
    "minecraft:cyan_carpet": (26, 136, 152),
    "minecraft:light_blue_carpet": (66, 168, 212),
    "minecraft:yellow_carpet": (232, 192, 42),
    "minecraft:poppy": (182, 48, 46),
    "minecraft:dandelion": (222, 204, 48),
    "minecraft:white_tulip": (224, 224, 220),
    "minecraft:oxeye_daisy": (218, 216, 188),
    "minecraft:oak_wall_sign": (160, 126, 76),
    "minecraft:dark_oak_door": (72, 48, 28),
    "minecraft:oak_door": (164, 130, 78),
    "minecraft:stone_button": (140, 140, 140),
    "minecraft:command_block": (186, 126, 92),
}


def unpack_116_indices(raw_longs: np.ndarray, bits: int, count: int) -> np.ndarray:
    per_long = 64 // bits
    mask = np.uint64((1 << bits) - 1)
    u64 = raw_longs.astype(np.int64).view(np.uint64)
    out = np.empty(u64.size * per_long, dtype=np.uint16)
    for j in range(per_long):
        out[j::per_long] = ((u64 >> np.uint64(j * bits)) & mask).astype(np.uint16)
    return out[:count]


def verify_one_region(path: str) -> dict:
    """Validate EVERY chunk in one .mca file using nbtlib."""
    errors: List[str] = []
    legacy_grass = 0
    bad_leaves = 0
    be_signs = 0
    be_cmds = 0
    chunk_count = 0
    fn = os.path.basename(path)
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 8192:
        return {"file": fn, "chunks": 0, "errors": [f"{fn}: too small ({len(data)} bytes)"]}
    locs = struct.unpack(">1024I", data[:4096])
    for idx, loc in enumerate(locs):
        if loc == 0:
            continue
        chunk_count += 1
        off = (loc >> 8) * 4096
        cnt = loc & 0xFF
        if off + 5 > len(data) or cnt == 0:
            errors.append(f"{fn}[{idx}]: bad offset/count")
            continue
        length, ctype = struct.unpack(">IB", data[off : off + 5])
        if ctype != 2 or off + 4 + length > len(data):
            errors.append(f"{fn}[{idx}]: bad compression/length")
            continue
        try:
            raw = zlib.decompress(data[off + 5 : off + 4 + length])
            ch = nbtlib.File.parse(io.BytesIO(raw))
        except Exception as exc:
            errors.append(f"{fn}[{idx}]: parse error {exc}")
            continue
        if int(ch.get("DataVersion", -1)) != 3700:
            errors.append(f"{fn}[{idx}]: DataVersion={ch.get('DataVersion')}")
        if str(ch.get("Status", "")) != "minecraft:full":
            errors.append(f"{fn}[{idx}]: Status={ch.get('Status')}")
        if int(ch.get("isLightOn", -1)) != 0:
            errors.append(f"{fn}[{idx}]: isLightOn={ch.get('isLightOn')}")
        hm = ch.get("Heightmaps", {})
        for hkey in ("WORLD_SURFACE", "OCEAN_FLOOR", "MOTION_BLOCKING", "MOTION_BLOCKING_NO_LEAVES"):
            if hkey not in hm or len(hm[hkey]) != 37:
                errors.append(f"{fn}[{idx}]: bad heightmap {hkey}")
        for sec in ch.get("sections", []):
            bs = sec.get("block_states", {})
            pal = bs.get("palette", [])
            if not pal:
                errors.append(f"{fn}[{idx}]: empty palette in sec {sec.get('Y')}")
                continue
            for p_entry in pal:
                nm = str(p_entry.get("Name", ""))
                if nm == "minecraft:grass":
                    legacy_grass += 1
                if nm.endswith("_leaves"):
                    props = p_entry.get("Properties", {})
                    if str(props.get("persistent", "")) != "true":
                        bad_leaves += 1
            if len(pal) == 1:
                if "data" in bs:
                    errors.append(f"{fn}[{idx}]: single palette should omit data")
            else:
                bits = max(4, (len(pal) - 1).bit_length())
                per_long = 64 // bits
                expected = (4096 + per_long - 1) // per_long
                if "data" not in bs or len(bs["data"]) != expected:
                    errors.append(f"{fn}[{idx}]: bad data len {len(bs.get('data', []))} vs {expected}")
        for be in ch.get("block_entities", []):
            bid = str(be.get("id", ""))
            if bid == "minecraft:sign":
                be_signs += 1
                if "front_text" not in be or "back_text" not in be or int(be.get("is_waxed", 0)) != 1:
                    errors.append(f"{fn}[{idx}]: invalid 1.20 sign BE")
            elif bid == "minecraft:command_block":
                be_cmds += 1
                if not str(be.get("Command", "")):
                    errors.append(f"{fn}[{idx}]: empty command block")
    return {
        "file": fn,
        "chunks": chunk_count,
        "errors": errors[:10],
        "error_count": len(errors),
        "legacy_grass": legacy_grass,
        "bad_leaves": bad_leaves,
        "be_signs": be_signs,
        "be_cmds": be_cmds,
    }


def read_region_box(x0: int, y0: int, z0: int, x1: int, y1: int, z1: int) -> Tuple[np.ndarray, List[str]]:
    """Read exact block names from written .mca files into a [H, D, W] uint16 ID volume."""
    names = ["minecraft:air"]
    name_to_id = {"minecraft:air": 0}
    w, h, d = x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1
    vol = np.zeros((h, d, w), dtype=np.uint16)

    rx0, rx1 = x0 >> 9, x1 >> 9
    rz0, rz1 = z0 >> 9, z1 >> 9
    for rz in range(rz0, rz1 + 1):
        for rx in range(rx0, rx1 + 1):
            path = os.path.join(WORLD_DIR, "region", f"r.{rx}.{rz}.mca")
            if not os.path.exists(path):
                continue
            with open(path, "rb") as f:
                data = f.read()
            locs = struct.unpack(">1024I", data[:4096])
            cx_min = max(rx * 32, x0 >> 4)
            cx_max = min(rx * 32 + 31, x1 >> 4)
            cz_min = max(rz * 32, z0 >> 4)
            cz_max = min(rz * 32 + 31, z1 >> 4)
            for cz in range(cz_min, cz_max + 1):
                for cx in range(cx_min, cx_max + 1):
                    idx = (cx & 31) + (cz & 31) * 32
                    loc = locs[idx]
                    if loc == 0:
                        continue
                    off = (loc >> 8) * 4096
                    length = struct.unpack(">I", data[off : off + 4])[0]
                    raw = zlib.decompress(data[off + 5 : off + 4 + length])
                    ch = nbtlib.File.parse(io.BytesIO(raw))
                    bx0, bx1 = max(x0, cx * 16), min(x1, cx * 16 + 15)
                    bz0, bz1 = max(z0, cz * 16), min(z1, cz * 16 + 15)
                    for sec in ch["sections"]:
                        sy = int(sec["Y"])
                        sy0 = sy * 16
                        sy1 = sy0 + 15
                        if sy1 < y0 or sy0 > y1:
                            continue
                        bs = sec["block_states"]
                        pal = bs["palette"]
                        local_gids = []
                        for pe in pal:
                            nm = str(pe["Name"])
                            gid = name_to_id.get(nm)
                            if gid is None:
                                gid = len(names)
                                name_to_id[nm] = gid
                                names.append(nm)
                            local_gids.append(gid)
                        lut = np.asarray(local_gids, dtype=np.uint16)
                        if len(pal) == 1:
                            if lut[0] == 0:
                                continue
                            arr = np.full((16, 16, 16), lut[0], dtype=np.uint16)
                        else:
                            bits = max(4, (len(pal) - 1).bit_length())
                            raw_l = np.asarray(bs["data"], dtype=np.int64)
                            arr = lut[unpack_116_indices(raw_l, bits, 4096)].reshape(16, 16, 16)
                        oy0, oy1 = max(y0, sy0), min(y1, sy1)
                        vol[
                            oy0 - y0 : oy1 - y0 + 1,
                            bz0 - z0 : bz1 - z0 + 1,
                            bx0 - x0 : bx1 - x0 + 1,
                        ] = arr[
                            oy0 - sy0 : oy1 - sy0 + 1,
                            bz0 - cz * 16 : bz1 - cz * 16 + 1,
                            bx0 - cx * 16 : bx1 - cx * 16 + 1,
                        ]
    return vol, names


def render_aerial_map(scene: dict) -> None:
    """Fast native-resolution (1:1 block=pixel) relief-shaded aerial render directly from every .mca file!"""
    b = scene["bounds"]
    wx0, wx1, wz0, wz1 = b["x_min"], b["x_max"], b["z_min"], b["z_max"]
    W, D = b["w"], b["d"]
    step = 1
    ow, od = W // step, D // step
    rgb = np.zeros((od, ow, 3), dtype=np.float32)
    hmap = np.full((od, ow), 63, dtype=np.int16)

    rx0, rx1 = wx0 >> 9, wx1 >> 9
    rz0, rz1 = wz0 >> 9, wz1 >> 9
    for rz in range(rz0, rz1 + 1):
        for rx in range(rx0, rx1 + 1):
            path = os.path.join(WORLD_DIR, "region", f"r.{rx}.{rz}.mca")
            if not os.path.exists(path):
                continue
            with open(path, "rb") as f:
                data = f.read()
            locs = struct.unpack(">1024I", data[:4096])
            for cz_l in range(32):
                cz = rz * 32 + cz_l
                cz0 = cz * 16
                if cz0 + 15 < wz0 or cz0 > wz1:
                    continue
                for cx_l in range(32):
                    cx = rx * 32 + cx_l
                    cx0 = cx * 16
                    if cx0 + 15 < wx0 or cx0 > wx1:
                        continue
                    loc = locs[cx_l + cz_l * 32]
                    if loc == 0:
                        continue
                    off = (loc >> 8) * 4096
                    length = struct.unpack(">I", data[off : off + 4])[0]
                    raw = zlib.decompress(data[off + 5 : off + 4 + length])
                    ch = nbtlib.File.parse(io.BytesIO(raw))

                    top_y = np.full((16, 16), -64, dtype=np.int16)
                    top_col = np.zeros((16, 16, 3), dtype=np.float32)
                    for sec in reversed(ch["sections"]):
                        sy = int(sec["Y"])
                        if sy < 3 or sy > 13:
                            continue
                        bs = sec["block_states"]
                        pal = bs["palette"]
                        if len(pal) == 1 and str(pal[0]["Name"]) == "minecraft:air":
                            continue
                        if len(pal) == 1:
                            arr = np.zeros((16, 16, 16), dtype=np.uint16)
                        else:
                            bits = max(4, (len(pal) - 1).bit_length())
                            arr = unpack_116_indices(np.asarray(bs["data"], dtype=np.int64), bits, 4096).reshape(16, 16, 16)
                        is_solid = np.array([str(p["Name"]) != "minecraft:air" for p in pal], dtype=bool)
                        cols = np.array([BLOCK_COLORS.get(str(p["Name"]), (180, 120, 180)) for p in pal], dtype=np.float32)
                        need = top_y == -64
                        if not need.any():
                            break
                        occ = is_solid[arr]  # [16, 16, 16] (y, z, x)
                        has_any = occ.any(axis=0) & need
                        if not has_any.any():
                            continue
                        yl = 15 - np.argmax(occ[::-1, :, :], axis=0)
                        top_y[has_any] = sy * 16 + yl[has_any]
                        zz_h, xx_h = np.nonzero(has_any)
                        top_col[zz_h, xx_h] = cols[arr[yl[zz_h, xx_h], zz_h, xx_h]]
                        if (top_y > -64).all():
                            break

                    ox0, ox1 = max(0, wx0 - cx0), min(16, wx1 - cx0 + 1)
                    oz0, oz1 = max(0, wz0 - cz0), min(16, wz1 - cz0 + 1)
                    dx0, dz0 = cx0 + ox0 - wx0, cz0 + oz0 - wz0
                    rgb[dz0 : dz0 + (oz1 - oz0), dx0 : dx0 + (ox1 - ox0)] = top_col[oz0:oz1, ox0:ox1]
                    hmap[dz0 : dz0 + (oz1 - oz0), dx0 : dx0 + (ox1 - ox0)] = top_y[oz0:oz1, ox0:ox1]

    # Relief shading (sun from NW)
    gy = np.zeros_like(hmap, dtype=np.float32)
    gx = np.zeros_like(hmap, dtype=np.float32)
    gy[1:-1, :] = (hmap[2:, :] - hmap[:-2, :]) * 0.5
    gx[:, 1:-1] = (hmap[:, 2:] - hmap[:, :-2]) * 0.5
    shade = np.clip(1.0 - (gx * 0.09 + gy * 0.09), 0.62, 1.24)
    shaded = np.clip(rgb * shade[:, :, None], 0, 255).astype(np.uint8)
    im = Image.fromarray(shaded, "RGB")
    im.save(os.path.join(ART_DIR, "campus_overview_map.png"))

    # Labeled overview map
    im_lbl = im.copy()
    dr = ImageDraw.Draw(im_lbl)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    seen_labels = set()
    for bldg in scene["buildings"]:
        lbl = bldg.get("hero_label")
        if not lbl or lbl in seen_labels:
            continue
        seen_labels.add(lbl)
        px = (bldg["obb"]["cx"] - wx0) / step
        pz = (bldg["obb"]["cz"] - wz0) / step
        dx_lbl, dy_lbl = 10, -10
        if lbl == "Rektorluk":
            dx_lbl, dy_lbl = -96, 12
        elif lbl == "Bilgi Islem / Daire Bsk.":
            dx_lbl, dy_lbl = 10, 14
        dr.ellipse([px - 6, pz - 6, px + 6, pz + 6], fill=(220, 40, 50), outline=(255, 255, 255), width=2)
        dr.text((px + dx_lbl, pz + dy_lbl), lbl, fill=(255, 255, 255), stroke_width=3, stroke_fill=(20, 20, 25), font=font_sm)

    sp = scene["spawn"]
    spx, spz = (sp["x"] - wx0) / step, (sp["z"] - wz0) / step
    dr.ellipse([spx - 10, spz - 10, spx + 10, spz + 10], fill=(40, 220, 90), outline=(255, 255, 255), width=3)
    dr.text((spx + 14, spz - 12), "SPAWN + TP HUB + 50.YIL", fill=(120, 255, 140), stroke_width=3, stroke_fill=(15, 20, 15), font=font_sm)

    dr.rectangle([18, 18, 1240, 78], fill=(118, 22, 42))
    dr.text((34, 32), "FIRAT UNIVERSITESI - Minecraft 1.20.4 (1:1 Gercek Olcek - Dogrulanmis Renkler)", fill=(255, 255, 255), font=font)
    im_lbl.save(os.path.join(ART_DIR, "campus_overview_labeled.png"))
    print(f"Saved campus_overview_map.png & campus_overview_labeled.png ({ow}x{od})")


def render_isometric_box(x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, title: str, scale: int = 3) -> Image.Image:
    """True painter-algorithm 3D isometric renderer reading directly from .mca blocks."""
    vol, names = read_region_box(x0, y0, z0, x1, y1, z1)
    h, d, w = vol.shape
    colors = np.array([BLOCK_COLORS.get(nm, (190, 140, 190)) for nm in names], dtype=np.float32)
    is_air = np.array([nm == "minecraft:air" for nm in names], dtype=bool)
    is_glass = np.array(["glass" in nm for nm in names], dtype=bool)

    # Project (dx, dy, dz) from SE camera (+X right-down, +Z left-down, +Y up)
    pad = 24
    img_w = (w + d) * scale + pad * 2
    img_h = (w + d) * (scale // 2 + 1) + h * scale + pad * 2 + 40
    # Use crisp pixel buffer
    cx_img = d * scale + pad
    cy_img = h * scale + pad + 26
    sy_iso = max(1, scale // 2) if scale >= 2 else 1

    # Painter's order: draw back-to-front (x ascending, z ascending, y ascending)
    canvas = Image.new("RGB", (img_w, img_h), (176, 212, 240))  # bright sky blue
    dr = ImageDraw.Draw(canvas)

    arr_np = np.array(canvas, dtype=np.uint8, copy=True)
    # Build visible mask: skip buried interior solid blocks
    solid = (~is_air[vol]) & (~is_glass[vol])
    vis = ~is_air[vol]
    if h > 2 and d > 2 and w > 2:
        # Visible if any of the 3 camera-facing neighbors (+x, +z, +y) is not solid
        inner_vis = np.zeros_like(vis)
        inner_vis[:-1, :, :] |= ~solid[1:, :, :]
        inner_vis[-1, :, :] = True
        inner_vis[:, :-1, :] |= ~solid[:, 1:, :]
        inner_vis[:, -1, :] = True
        inner_vis[:, :, :-1] |= ~solid[:, :, 1:]
        inner_vis[:, :, -1] = True
        vis &= inner_vis

    # Draw back-to-front using numpy indexed stamps (super fast!)
    ys, zs, xs = np.nonzero(vis)
    if ys.size:
        order = np.argsort(xs + zs * 1.0001 + ys * 0.00001)
        # Actually exact back-to-front depth for (+X,+Z) view is key = (x + z)*1000 + y
        key = (xs.astype(np.int64) + zs.astype(np.int64)) * 1024 + ys.astype(np.int64)
        order = np.argsort(key)
        ys, zs, xs = ys[order], zs[order], xs[order]
        gids = vol[ys, zs, xs]
        c_top = np.clip(colors[gids] * 1.08, 0, 255).astype(np.uint8)
        c_side_x = np.clip(colors[gids] * 0.80, 0, 255).astype(np.uint8)
        c_side_z = np.clip(colors[gids] * 0.68, 0, 255).astype(np.uint8)

        sx = cx_img + (xs - zs) * scale
        sy = cy_img + (xs + zs) * sy_iso - ys * scale

        for i in range(xs.size):
            px, py = int(sx[i]), int(sy[i])
            if px < 0 or py < 0 or px + scale >= img_w or py + scale + sy_iso >= img_h:
                continue
            # Top face
            arr_np[py : py + max(1, sy_iso), px : px + scale] = c_top[i]
            # Right face (+X)
            arr_np[py + max(1, sy_iso) : py + scale + max(1, sy_iso), px + scale // 2 : px + scale] = c_side_x[i]
            # Left face (+Z)
            arr_np[py + max(1, sy_iso) : py + scale + max(1, sy_iso), px : px + max(1, scale // 2)] = c_side_z[i]

    im = Image.fromarray(arr_np, "RGB")
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    dr.rectangle([10, 10, min(img_w - 10, 10 + len(title) * 14 + 32), 46], fill=(118, 22, 42))
    dr.text((22, 16), title, fill=(255, 255, 255), font=font)
    return im


def render_interior_cutaways(scene: dict) -> None:
    """Render horizontal interior floorplan cutaways at eye height (y_base + dy) for hero buildings."""
    targets = [
        ("ms_494", "Rektorluk Binasi", 2),
        ("osm_1353144286", "Merkez Kutuphane", 2),
        ("osm_397467731", "Murad Camii", 2),
        ("ms_1261", "Ataturk Kultur Merkezi", 3),
        ("osm_627563231", "Cok Amacli Spor Salonu", 3),
        ("ms_1508", "F.U. Hastanesi (Ana Blok)", 2),
    ]
    by_id = {x["id"]: x for x in scene["buildings"]}
    panels = []
    for bid, label, dy in targets:
        b = by_id.get(bid)
        if not b:
            continue
        pts = b["poly"]
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        x0, x1 = int(min(xs)) - 6, int(max(xs)) + 6
        z0, z1 = int(min(zs)) - 6, int(max(zs)) + 6
        yb = int(b["y_base"])
        vol, names = read_region_box(x0, yb, z0, x1, yb + dy + 1, z1)
        colors = np.array([BLOCK_COLORS.get(nm, (190, 140, 190)) for nm in names], dtype=np.uint8)
        is_air = np.array([nm == "minecraft:air" for nm in names], dtype=bool)
        img_arr = colors[vol[0]].copy()
        for layer in (1, dy):
            if layer < vol.shape[0]:
                m = ~is_air[vol[layer]]
                img_arr[m] = colors[vol[layer][m]]
        im = Image.fromarray(img_arr, "RGB")
        sc = max(2, min(8, 460 // max(im.width, im.height)))
        im = im.resize((im.width * sc, im.height * sc), Image.NEAREST)
        panel = Image.new("RGB", (500, 480), (242, 240, 236))
        panel.paste(im, ((500 - im.width) // 2, (430 - im.height) // 2 + 40))
        dr = ImageDraw.Draw(panel)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except Exception:
            font = ImageFont.load_default()
        dr.rectangle([0, 0, 500, 38], fill=(118, 22, 42))
        dr.text((14, 9), f"{label[:30]} (Y={yb + dy})", fill=(255, 255, 255), font=font)
        panels.append(panel)

    cols, rows = 3, 2
    grid = Image.new("RGB", (cols * 500 + 20, rows * 480 + 20), (30, 32, 36))
    for i, p in enumerate(panels[:6]):
        r, c = divmod(i, cols)
        grid.paste(p, (10 + c * 500, 10 + r * 480))
    grid.save(os.path.join(ART_DIR, "interior_cutaways.png"))
    print("Saved interior_cutaways.png")


def verify_spawn_and_teleports(scene: dict) -> List[str]:
    issues = []
    pts = [("SPAWN", scene["spawn"]["x"], scene["spawn"]["y"], scene["spawn"]["z"])]
    for tp in scene["teleports"]:
        pts.append((tp["label"], tp["x"], tp["y"], tp["z"]))
    for label, x, y, z in pts:
        vol, names = read_region_box(x, y - 1, z, x, y + 2, z)
        floor_b = names[vol[0, 0, 0]]
        head_bs = [names[vol[k, 0, 0]] for k in (1, 2, 3)]
        ok_floor = floor_b not in ("minecraft:air", "minecraft:water", "minecraft:lava")
        ok_head = all(b in ("minecraft:air", "minecraft:short_grass", "minecraft:poppy", "minecraft:dandelion") for b in head_bs)
        status = "OK" if (ok_floor and ok_head) else "FAIL"
        print(f"  TP [{status}] {label:14s} ({x:5d},{y:3d},{z:5d}) floor={floor_b} head={head_bs}")
        if not (ok_floor and ok_head):
            issues.append(f"{label} invalid standing pos: floor={floor_b}, head={head_bs}")
    return issues


def main() -> None:
    t0 = time.time()
    os.makedirs(ART_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "scene.json"), "r", encoding="utf-8") as f:
        scene = json.load(f)

    # 1. Verify level.dat
    print("=== 1. VERIFYING level.dat ===")
    lvl = nbtlib.load(os.path.join(WORLD_DIR, "level.dat"))
    assert int(lvl["Data"]["DataVersion"]) == 3700
    assert str(lvl["Data"]["Version"]["Name"]) == "1.20.4"
    print(f"  OK: LevelName='{lvl['Data']['LevelName']}', Version=1.20.4 (3700), "
          f"Spawn=({lvl['Data']['SpawnX']},{lvl['Data']['SpawnY']},{lvl['Data']['SpawnZ']})")

    # 2. Verify ALL .mca region files with nbtlib
    print("\n=== 2. VERIFYING ALL .mca REGION FILES ===")
    reg_dir = os.path.join(WORLD_DIR, "region")
    mcas = sorted(os.path.join(reg_dir, fn) for fn in os.listdir(reg_dir) if fn.endswith(".mca"))
    tot_chunks = tot_err = tot_lg = tot_bl = tot_s = tot_c = 0
    all_errs = []
    with mp.Pool(processes=4) as pool:
        for res in pool.imap_unordered(verify_one_region, mcas):
            tot_chunks += res["chunks"]
            tot_err += res.get("error_count", len(res["errors"]))
            tot_lg += res.get("legacy_grass", 0)
            tot_bl += res.get("bad_leaves", 0)
            tot_s += res.get("be_signs", 0)
            tot_c += res.get("be_cmds", 0)
            if res["errors"]:
                all_errs.extend(res["errors"])
    print(f"  Regions: {len(mcas)}, Chunks checked: {tot_chunks:,}")
    print(f"  Errors: {tot_err}, Legacy 'minecraft:grass': {tot_lg}, Non-persistent leaves: {tot_bl}")
    print(f"  Block entities: {tot_s} signs, {tot_c} command blocks")
    if all_errs:
        print("  SAMPLE ERRORS:", all_errs[:5])

    # 3. Verify spawn & all 9 teleports directly from .mca blocks
    print("\n=== 3. VERIFYING SPAWN & TELEPORT LANDING SPOTS ===")
    tp_issues = verify_spawn_and_teleports(scene)

    # 4. Verify zip archive integrity
    print("\n=== 4. VERIFYING ZIP ARCHIVE ===")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        names = zf.namelist()
    print(f"  Zip OK={bad is None}, entries={len(names)}, size={os.path.getsize(ZIP_PATH)/1048576:.1f} MB")

    # 5. Render verification images directly from .mca files!
    print("\n=== 5. RENDERING VERIFICATION IMAGES FROM .mca ===")
    render_aerial_map(scene)

    by_id = {x["id"]: x for x in scene["buildings"]}

    def b_box_id(bid: str, pad: int = 20, h_above: int = 36):
        b = by_id[bid]
        xs = [p[0] for p in b["poly"]]; zs = [p[1] for p in b["poly"]]
        yb = int(b["y_base"])
        return (int(min(xs)) - pad, yb - 2, int(min(zs)) - pad, int(max(xs)) + pad, yb + h_above, int(max(zs)) + pad)

    # Isometric 1: Rektörlük + Tören Meydanı + 50. Yıl + Teleport Hub + Daire Bşk
    r_b = by_id["ms_494"]
    d_b = by_id["ms_1437"]
    im_rek = render_isometric_box(
        int(min(p[0] for p in r_b["poly"])) - 18,
        r_b["y_base"] - 4,
        int(min(p[1] for p in r_b["poly"])) - 48,
        int(max(p[0] for p in d_b["poly"])) + 16,
        r_b["y_base"] + 30,
        int(max(p[1] for p in r_b["poly"])) + 18,
        "Rektorluk, 50. Yil Aniti & Teleport Hub (1:1)",
        scale=3,
    )
    im_rek.save(os.path.join(ART_DIR, "isometric_rektorluk.png"))

    # Isometric 2: Murad Camii + Merkez Kütüphane
    m_b = by_id["osm_397467731"]
    l_b = by_id["osm_1353144286"]
    im_kc = render_isometric_box(
        int(min(p[0] for p in l_b["poly"])) - 14,
        min(m_b["y_base"], l_b["y_base"]) - 4,
        int(min(p[1] for p in l_b["poly"])) - 18,
        int(max(p[0] for p in m_b["poly"])) + 20,
        m_b["y_base"] + 48,
        int(max(p[1] for p in m_b["poly"])) + 20,
        "Merkez Kutuphane & Murad Camii (1:1)",
        scale=3,
    )
    im_kc.save(os.path.join(ART_DIR, "isometric_kutuphane_cami.png"))

    # Isometric 3: Atatürk Kültür Merkezi
    im_akm = render_isometric_box(*b_box_id("ms_1261", pad=24, h_above=24), "Ataturk Kultur Merkezi (1:1)", scale=4)
    im_akm.save(os.path.join(ART_DIR, "isometric_muhendislik_akm.png"))

    # Isometric 4: Combined Hospital + Teknokent + Spor Salonu showcase
    im_h = render_isometric_box(*b_box_id("ms_1508", pad=18, h_above=40), "F.U. Hastanesi & Helipad (1:1)", scale=2)
    im_t = render_isometric_box(*b_box_id("ms_297", pad=18, h_above=24), "Firat Teknokent (1:1)", scale=3)
    im_s = render_isometric_box(*b_box_id("osm_627563231", pad=18, h_above=28), "Cok Amacli Spor Salonu (1:1)", scale=2)
    tw = max(im_h.width, im_t.width, im_s.width)
    th = im_h.height + im_t.height + im_s.height + 40
    combo = Image.new("RGB", (tw + 20, th), (24, 28, 34))
    y_cur = 10
    for panel in (im_h, im_t, im_s):
        combo.paste(panel, ((tw + 20 - panel.width) // 2, y_cur))
        y_cur += panel.height + 10
    combo.save(os.path.join(ART_DIR, "isometric_hastane_teknokent.png"))

    render_interior_cutaways(scene)
    print(f"\nALL VERIFICATION & RENDERS COMPLETE in {time.time() - t0:.1f}s!")
    if tot_err or tot_lg or tot_bl or tp_issues or bad is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
