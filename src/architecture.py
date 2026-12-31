#!/usr/bin/env python3
"""Procedural 1:1 real-scale, photo- and satellite-color-matched architectural generator for Fırat Üniversitesi."""

import json
import math
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

from nbt_anvil import BlockPalette, make_command_block_entity, make_sign_block_entity

Y_MIN_BUF = 48
Y_MAX_BUF = 223  # 176 blocks = 11 sections (sy = 3..13)
H_BUF = Y_MAX_BUF - Y_MIN_BUF + 1

# Surface mask IDs (must match prepare_scene.py)
SURF_NATURAL = 0
SURF_LAWN = 1
SURF_ROAD_PRIMARY = 2
SURF_ROAD_INTERNAL = 3
SURF_SIDEWALK = 4
SURF_FOOTPATH = 5
SURF_PLAZA = 6
SURF_PARKING = 7
SURF_TRACK = 8
SURF_SOCCER = 9
SURF_BASKETBALL = 10
SURF_TENNIS = 11
SURF_SOLAR = 12
SURF_BUILDING_PAD = 13
SURF_WATER = 14
SURF_LANE_MARK = 15
SURF_CURB = 16
SURF_PARK_PATH = 17
SURF_FLOWERBED = 18


class RegionCanvas:
    """Clipped (Y, Z, X) voxel buffer for a single 512x512 region + block entities."""

    def __init__(self, rx: int, rz: int, palette: BlockPalette) -> None:
        self.rx = rx
        self.rz = rz
        self.x0 = rx * 512
        self.x1 = self.x0 + 511
        self.z0 = rz * 512
        self.z1 = self.z0 + 511
        self.pal = palette
        self.blocks = np.zeros((H_BUF, 512, 512), dtype=np.uint16)
        self.block_entities: Dict[Tuple[int, int], List[dict]] = {}
        self.be_coords: Dict[Tuple[int, int, int], int] = {}

    def gid(self, spec: str) -> int:
        return self.pal.get(spec)

    def in_bounds(self, x: int, y: int, z: int) -> bool:
        return (self.x0 <= x <= self.x1) and (self.z0 <= z <= self.z1) and (Y_MIN_BUF <= y <= Y_MAX_BUF)

    def set(self, x: int, y: int, z: int, spec_or_id) -> None:
        if (self.x0 <= x <= self.x1) and (self.z0 <= z <= self.z1) and (Y_MIN_BUF <= y <= Y_MAX_BUF):
            val = spec_or_id if isinstance(spec_or_id, int) else self.pal.get(spec_or_id)
            self.blocks[y - Y_MIN_BUF, z - self.z0, x - self.x0] = val

    def set_if_air(self, x: int, y: int, z: int, spec_or_id) -> None:
        if (self.x0 <= x <= self.x1) and (self.z0 <= z <= self.z1) and (Y_MIN_BUF <= y <= Y_MAX_BUF):
            if self.blocks[y - Y_MIN_BUF, z - self.z0, x - self.x0] == 0:
                val = spec_or_id if isinstance(spec_or_id, int) else self.pal.get(spec_or_id)
                self.blocks[y - Y_MIN_BUF, z - self.z0, x - self.x0] = val

    def get(self, x: int, y: int, z: int) -> int:
        if (self.x0 <= x <= self.x1) and (self.z0 <= z <= self.z1) and (Y_MIN_BUF <= y <= Y_MAX_BUF):
            return int(self.blocks[y - Y_MIN_BUF, z - self.z0, x - self.x0])
        return 0

    def fill(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, spec_or_id) -> None:
        ax0, ax1 = max(self.x0, min(x1, x2)), min(self.x1, max(x1, x2))
        az0, az1 = max(self.z0, min(z1, z2)), min(self.z1, max(z1, z2))
        ay0, ay1 = max(Y_MIN_BUF, min(y1, y2)), min(Y_MAX_BUF, max(y1, y2))
        if ax0 > ax1 or az0 > az1 or ay0 > ay1:
            return
        val = spec_or_id if isinstance(spec_or_id, int) else self.pal.get(spec_or_id)
        self.blocks[
            ay0 - Y_MIN_BUF : ay1 - Y_MIN_BUF + 1,
            az0 - self.z0 : az1 - self.z0 + 1,
            ax0 - self.x0 : ax1 - self.x0 + 1,
        ] = val

    def _put_be(self, x: int, y: int, z: int, be: dict) -> None:
        ck = (x >> 4, z >> 4)
        lst = self.block_entities.setdefault(ck, [])
        key = (x, y, z)
        if key in self.be_coords:
            lst[self.be_coords[key]] = be
        else:
            self.be_coords[key] = len(lst)
            lst.append(be)

    def add_sign(self, x: int, y: int, z: int, spec: str, lines: Sequence[str], color: str = "white", glowing: bool = True) -> None:
        if not self.in_bounds(x, y, z):
            return
        self.set(x, y, z, spec)
        self._put_be(x, y, z, make_sign_block_entity(x, y, z, lines, color=color, glowing=glowing))

    def add_command_block(self, x: int, y: int, z: int, command: str, facing: str = "up") -> None:
        if not self.in_bounds(x, y, z):
            return
        self.set(x, y, z, f"minecraft:command_block[conditional=false,facing={facing}]")
        self._put_be(x, y, z, make_command_block_entity(x, y, z, command))

    def add_door(self, x: int, y: int, z: int, kind: str, facing: str, hinge: str = "left") -> None:
        self.set(x, y, z, f"minecraft:{kind}[facing={facing},half=lower,hinge={hinge},open=false,powered=false]")
        self.set(x, y + 1, z, f"minecraft:{kind}[facing={facing},half=upper,hinge={hinge},open=false,powered=false]")

    def set_mask_slice(self, bx0: int, bz0: int, mask: np.ndarray, y: int, spec_or_id) -> None:
        """Assign block where 2D boolean mask (shape [h_z, w_x]) anchored at (bx0, bz0) is True."""
        if not (Y_MIN_BUF <= y <= Y_MAX_BUF):
            return
        mh, mw = mask.shape
        sx0 = max(self.x0, bx0)
        sx1 = min(self.x1, bx0 + mw - 1)
        sz0 = max(self.z0, bz0)
        sz1 = min(self.z1, bz0 + mh - 1)
        if sx0 > sx1 or sz0 > sz1:
            return
        sub_m = mask[sz0 - bz0 : sz1 - bz0 + 1, sx0 - bx0 : sx1 - bx0 + 1]
        if not sub_m.any():
            return
        val = spec_or_id if isinstance(spec_or_id, int) else self.pal.get(spec_or_id)
        dst = self.blocks[y - Y_MIN_BUF, sz0 - self.z0 : sz1 - self.z0 + 1, sx0 - self.x0 : sx1 - self.x0 + 1]
        dst[sub_m] = val


def rasterize_polygon_mask(poly_pts: Sequence[Sequence[float]], pad: int = 2) -> Tuple[int, int, np.ndarray]:
    """Rasterize polygon into a tight boolean array [dz, dx] anchored at (bx0, bz0)."""
    xs = [p[0] for p in poly_pts]
    zs = [p[1] for p in poly_pts]
    bx0 = int(math.floor(min(xs))) - pad
    bx1 = int(math.ceil(max(xs))) + pad
    bz0 = int(math.floor(min(zs))) - pad
    bz1 = int(math.ceil(max(zs))) + pad
    w, h = bx1 - bx0 + 1, bz1 - bz0 + 1
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    pts = [(p[0] - bx0, p[1] - bz0) for p in poly_pts]
    if len(pts) >= 3:
        dr.polygon(pts, fill=255)
    return bx0, bz0, np.asarray(im, dtype=np.uint8) > 0


def local_uv_grid(bx0: int, bz0: int, h: int, w: int, obb: dict, front_dir: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Return (u, v, cos_a, sin_a, lu, wv) where +v points loosely toward front_dir."""
    ang = obb["angle"]
    ca, sa = math.cos(ang), math.sin(ang)
    # Perpendicular vector to U is (-sa, ca)
    fx, fz = front_dir[0], front_dir[1]
    if (-sa * fx + ca * fz) < 0:
        # Flip both axes 180 deg so +v faces roughly toward front_dir
        ca, sa = -ca, -sa
    xs = np.arange(bx0, bx0 + w, dtype=np.float32)[None, :]
    zs = np.arange(bz0, bz0 + h, dtype=np.float32)[:, None]
    dx = xs - float(obb["cx"])
    dz = zs - float(obb["cz"])
    u = dx * ca + dz * sa
    v = -dx * sa + dz * ca
    return u, v, ca, sa, float(obb["lu"]), float(obb["wv"])


def uv_to_xz(u: float, v: float, cx: float, cz: float, ca: float, sa: float) -> Tuple[int, int]:
    x = cx + u * ca - v * sa
    z = cz + u * sa + v * ca
    return int(round(x)), int(round(z))


def facing_from_vec(dx: float, dz: float) -> str:
    if abs(dx) >= abs(dz):
        return "east" if dx >= 0 else "west"
    return "south" if dz >= 0 else "north"


def opposite_facing(f: str) -> str:
    return {"north": "south", "south": "north", "east": "west", "west": "east"}[f]


def paint_terrain_and_surfaces(
    cv: RegionCanvas,
    heightmap: np.ndarray,
    surface_mask: np.ndarray,
    bounds: dict,
) -> None:
    """Fill bedrock/deepslate/stone/dirt/top surface blocks for every column inside the region."""
    wx_min = bounds["x_min"]
    wz_min = bounds["z_min"]
    w_tot = bounds["w"]
    d_tot = bounds["d"]

    id_bedrock = cv.gid("minecraft:bedrock")
    id_deepslate = cv.gid("minecraft:deepslate")
    id_stone = cv.gid("minecraft:stone")
    id_dirt = cv.gid("minecraft:dirt")
    id_grass = cv.gid("minecraft:grass_block")
    id_asphalt = cv.gid("minecraft:gray_concrete")
    id_asphalt_alt = cv.gid("minecraft:black_concrete_powder")
    id_road_int = cv.gid("minecraft:cyan_terracotta")
    id_road_dark = cv.gid("minecraft:gray_concrete")
    id_sidewalk = cv.gid("minecraft:polished_andesite")
    id_footpath = cv.gid("minecraft:stone_bricks")
    id_plaza = cv.gid("minecraft:smooth_quartz")
    id_plaza_alt = cv.gid("minecraft:polished_diorite")
    id_parking = cv.gid("minecraft:gray_concrete")
    id_track = cv.gid("minecraft:terracotta")
    id_soccer = cv.gid("minecraft:lime_concrete")
    id_soccer_alt = cv.gid("minecraft:green_concrete")
    id_bball = cv.gid("minecraft:red_terracotta")
    id_tennis = cv.gid("minecraft:green_terracotta")
    id_solar_pad = cv.gid("minecraft:gravel")
    id_water = cv.gid("minecraft:water")
    id_lane = cv.gid("minecraft:white_concrete")
    id_curb = cv.gid("minecraft:smooth_stone")
    id_park_path = cv.gid("minecraft:polished_granite")
    id_bpad = cv.gid("minecraft:stone")

    # Start with flat baseline (Y=63 grass) outside world bounds so edges blend seamlessly
    hm = np.full((512, 512), 63, dtype=np.int16)
    sm = np.zeros((512, 512), dtype=np.uint8)

    gx0 = max(cv.x0, wx_min)
    gx1 = min(cv.x1, wx_min + w_tot - 1)
    gz0 = max(cv.z0, wz_min)
    gz1 = min(cv.z1, wz_min + d_tot - 1)
    if gx0 <= gx1 and gz0 <= gz1:
        hm[gz0 - cv.z0 : gz1 - cv.z0 + 1, gx0 - cv.x0 : gx1 - cv.x0 + 1] = heightmap[
            gz0 - wz_min : gz1 - wz_min + 1, gx0 - wx_min : gx1 - wx_min + 1
        ]
        sm[gz0 - cv.z0 : gz1 - cv.z0 + 1, gx0 - cv.x0 : gx1 - cv.x0 + 1] = surface_mask[
            gz0 - wz_min : gz1 - wz_min + 1, gx0 - wx_min : gx1 - wx_min + 1
        ]

    # Vectorized vertical column fill for y = 48..223
    ys = np.arange(Y_MIN_BUF, Y_MAX_BUF + 1, dtype=np.int16)[:, None, None]
    hm3 = hm[None, :, :]
    cv.blocks[ys <= (hm3 - 4)] = id_stone
    cv.blocks[(ys > (hm3 - 4)) & (ys < hm3)] = id_dirt

    # Top surface lookup using checkerboard accents on plazas & lawns
    zz, xx = np.indices((512, 512))
    checker_plaza = (((xx + cv.x0) // 3) + ((zz + cv.z0) // 3)) % 2 == 0
    checker_lawn = (((xx + cv.x0) + (zz + cv.z0)) % 17 == 0)

    top_ids = np.full((512, 512), id_grass, dtype=np.uint16)
    top_ids[sm == SURF_LAWN] = id_grass
    top_ids[sm == SURF_ROAD_PRIMARY] = id_asphalt
    top_ids[sm == SURF_ROAD_INTERNAL] = id_road_dark
    top_ids[sm == SURF_SIDEWALK] = id_sidewalk
    top_ids[sm == SURF_FOOTPATH] = id_footpath
    top_ids[sm == SURF_PLAZA] = np.where(checker_plaza[sm == SURF_PLAZA], id_plaza, id_plaza_alt)
    top_ids[sm == SURF_PARKING] = id_parking
    # Parking stall markings every 5 blocks (1:1 scale)
    park_lines = (sm == SURF_PARKING) & (((xx + cv.x0) % 5 == 0) & (((zz + cv.z0) % 9) < 7))
    top_ids[park_lines] = id_lane
    top_ids[sm == SURF_TRACK] = id_track
    # Soccer grass stripes (1:1 scale)
    soccer_mask = sm == SURF_SOCCER
    top_ids[soccer_mask] = np.where((((xx + cv.x0) // 4) % 2 == 0)[soccer_mask], id_soccer, id_soccer_alt)
    top_ids[sm == SURF_BASKETBALL] = id_bball
    top_ids[sm == SURF_TENNIS] = id_tennis
    top_ids[sm == SURF_SOLAR] = id_solar_pad
    top_ids[sm == SURF_BUILDING_PAD] = id_bpad
    top_ids[sm == SURF_LANE_MARK] = id_lane
    top_ids[sm == SURF_CURB] = id_curb
    top_ids[sm == SURF_PARK_PATH] = id_park_path
    # Water pond: carve 2-block basin with sea_lantern dots on floor
    water_mask = sm == SURF_WATER
    top_ids[water_mask] = id_water

    # Write top surface layer vectorized
    y_idx = np.clip(hm - Y_MIN_BUF, 0, H_BUF - 1)
    cv.blocks[y_idx, zz, xx] = top_ids

    # Carve water basin floor
    if water_mask.any():
        id_sea = cv.gid("minecraft:sea_lantern")
        id_sand = cv.gid("minecraft:prismarine_bricks")
        wz_i, wx_i = np.where(water_mask)
        wy_i = np.clip(hm[wz_i, wx_i] - Y_MIN_BUF, 2, H_BUF - 1)
        cv.blocks[wy_i - 1, wz_i, wx_i] = id_water
        cv.blocks[wy_i - 2, wz_i, wx_i] = id_sand
        glow = ((wx_i + cv.x0) % 5 == 0) & ((wz_i + cv.z0) % 5 == 0)
        cv.blocks[wy_i[glow] - 2, wz_i[glow], wx_i[glow]] = id_sea

    # Scatter subtle Elazığ flowers/short_grass tufts on natural & lawn grass
    id_sgrass = cv.gid("minecraft:short_grass")
    id_poppy = cv.gid("minecraft:poppy")
    id_dand = cv.gid("minecraft:dandelion")
    id_tulip = cv.gid("minecraft:white_tulip")
    id_daisy = cv.gid("minecraft:oxeye_daisy")
    hval = ((xx + cv.x0) * 374761393 + (zz + cv.z0) * 668265263) & 0xFFFFFFFF
    hval = ((hval ^ (hval >> 13)) * 1274126177) & 0xFFFFFFFF
    grass_tuft = ((sm == SURF_NATURAL) | (sm == SURF_LAWN)) & ((hval & 63) == 1) & (y_idx + 1 < H_BUF)
    if grass_tuft.any():
        gz_i, gx_i = np.where(grass_tuft)
        gy_i = y_idx[gz_i, gx_i] + 1
        pick = (hval[gz_i, gx_i] >> 6) & 31
        cv.blocks[gy_i, gz_i, gx_i] = id_sgrass
        cv.blocks[gy_i[pick == 0], gz_i[pick == 0], gx_i[pick == 0]] = id_poppy
        cv.blocks[gy_i[pick == 1], gz_i[pick == 1], gx_i[pick == 1]] = id_dand
        cv.blocks[gy_i[pick == 2], gz_i[pick == 2], gx_i[pick == 2]] = id_tulip
        cv.blocks[gy_i[pick == 3], gz_i[pick == 3], gx_i[pick == 3]] = id_daisy


def build_foundation(cv: RegionCanvas, bx0: int, bz0: int, inside: np.ndarray, y_base: int, foundation_spec: str) -> None:
    """Fill solid foundation downward from y_base to Y=58 so ZERO buildings float on slopes."""
    id_f = cv.gid(foundation_spec)
    for y in range(max(Y_MIN_BUF, y_base - 14), y_base + 1):
        cv.set_mask_slice(bx0, bz0, inside, y, id_f)


def clear_interior_air(cv: RegionCanvas, bx0: int, bz0: int, interior: np.ndarray, y1: int, y2: int) -> None:
    for y in range(y1, y2 + 1):
        cv.set_mask_slice(bx0, bz0, interior, y, 0)


def carve_entrance_opening(cv: RegionCanvas, b: dict, y_base: int, width: int = 3, height: int = 3, door_kind: str = "oak_door") -> Tuple[int, int, str]:
    """Carve a clean entrance doorway along front_dir edge + place exterior approach steps."""
    obb = b["obb"]
    fx, fz = b["front_dir"]
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    cx, cz = obb["cx"], obb["cz"]
    face = facing_from_vec(fx, fz)

    # Raymarch outward from centroid along front_dir to find outer wall block
    wall_dist = 3.0
    for d in np.linspace(1.5, max(obb["lu"], obb["wv"]) * 0.75 + 5.0, 200):
        tx = int(round(cx + fx * d))
        tz = int(round(cz + fz * d))
        ix, iz = tx - bx0, tz - bz0
        if 0 <= ix < w and 0 <= iz < h and inside[iz, ix]:
            wall_dist = d
    ex = int(round(cx + fx * wall_dist))
    ez = int(round(cz + fz * wall_dist))
    px, pz = -fz, fx

    # Carve through wall thickness + 3 blocks inward + 2 blocks outward
    id_floor = cv.gid("minecraft:polished_diorite")
    id_step = cv.gid("minecraft:smooth_stone_slab[type=bottom]")
    for t in range(-3, 3):
        for lat in range(-(width // 2), width // 2 + 1):
            qx = int(round(ex + fx * t + px * lat))
            qz = int(round(ez + fz * t + pz * lat))
            for yy in range(y_base + 1, y_base + 1 + height):
                cv.set(qx, yy, qz, 0)
            cv.set(qx, y_base, qz, id_floor if t <= 1 else id_step)
            if t == 1:
                cv.set(qx, y_base, qz, "minecraft:smooth_stone")
    # Decorative double doors in center of threshold
    for lat in (-1, 0):
        dx = int(round(ex + px * lat))
        dz = int(round(ez + pz * lat))
        cv.add_door(dx, y_base + 1, dz, door_kind, opposite_facing(face), hinge="left" if lat == -1 else "right")
    return ex, ez, face


def build_standard_building(cv: RegionCanvas, b: dict) -> None:
    """Data-driven 1:1 polygon-exact building builder using photo/profile & satellite color palettes."""
    arch = b["archetype"]
    bid = b.get("id", "")
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    if bx0 + w + 12 < cv.x0 or bx0 - 12 > cv.x1 or bz0 + h + 12 < cv.z0 or bz0 - 12 > cv.z1:
        return

    y_base = int(b["y_base"])
    floors = int(b["floors"])
    fh = int(b["floor_h"])
    total_h = floors * fh
    eroded1 = binary_erosion(inside, iterations=1, border_value=0)
    eroded2 = binary_erosion(inside, iterations=2, border_value=0)
    wall = inside & (~eroded1)
    u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, b["obb"], b["front_dir"])

    # Fallback palettes if materials dict absent
    palettes = {
        "hero_rektorluk": (
            "minecraft:stone_bricks", "minecraft:smooth_sandstone", "minecraft:smooth_quartz",
            "minecraft:quartz_pillar", "minecraft:cyan_stained_glass", "minecraft:red_terracotta",
            "minecraft:bricks", "minecraft:polished_diorite", "minecraft:red_nether_bricks", "hipped",
        ),
        "hero_daire": (
            "minecraft:stone_bricks", "minecraft:white_concrete", "minecraft:light_gray_concrete",
            "minecraft:smooth_quartz", "minecraft:gray_stained_glass", "minecraft:light_gray_concrete",
            "minecraft:smooth_stone", "minecraft:polished_diorite", "minecraft:light_gray_concrete", "flat",
        ),
        "hero_faculty": (
            "minecraft:stone_bricks", "minecraft:smooth_sandstone", "minecraft:white_terracotta",
            "minecraft:light_gray_concrete", "minecraft:light_blue_stained_glass", "minecraft:bricks",
            "minecraft:red_terracotta", "minecraft:polished_andesite", "minecraft:red_nether_bricks", "hipped",
        ),
        "hero_teknokent": (
            "minecraft:deepslate_bricks", "minecraft:white_concrete", "minecraft:cyan_concrete",
            "minecraft:gray_concrete", "minecraft:cyan_stained_glass", "minecraft:gray_concrete",
            "minecraft:deepslate_tiles", "minecraft:polished_deepslate", "minecraft:cyan_concrete", "flat",
        ),
        "academic_muhendislik": (
            "minecraft:stone_bricks", "minecraft:smooth_sandstone", "minecraft:white_terracotta",
            "minecraft:white_concrete", "minecraft:light_blue_stained_glass", "minecraft:bricks",
            "minecraft:red_terracotta", "minecraft:oak_planks", "minecraft:red_nether_bricks", "hipped",
        ),
        "academic_rektorluk": (
            "minecraft:stone_bricks", "minecraft:white_terracotta", "minecraft:light_gray_concrete",
            "minecraft:white_concrete", "minecraft:light_blue_stained_glass", "minecraft:bricks",
            "minecraft:red_terracotta", "minecraft:polished_andesite", "minecraft:red_terracotta", "hipped",
        ),
        "workshop_lab": (
            "minecraft:stone_bricks", "minecraft:light_gray_concrete", "minecraft:gray_concrete",
            "minecraft:gray_concrete", "minecraft:glass", "minecraft:light_gray_concrete",
            "minecraft:deepslate_tiles", "minecraft:polished_andesite", "minecraft:gray_concrete", "flat",
        ),
        "residential_lojman": (
            "minecraft:stone_bricks", "minecraft:white_terracotta", "minecraft:smooth_sandstone",
            "minecraft:white_concrete", "minecraft:glass_pane", "minecraft:bricks",
            "minecraft:red_terracotta", "minecraft:birch_planks", "minecraft:smooth_sandstone", "hipped",
        ),
        "utility_small": (
            "minecraft:cobblestone", "minecraft:light_gray_concrete", "minecraft:gray_concrete",
            "minecraft:stone_bricks", "minecraft:glass", "minecraft:smooth_stone",
            "minecraft:stone_bricks", "minecraft:polished_andesite", "minecraft:gray_concrete", "flat",
        ),
    }
    fb = palettes.get(arch, palettes["academic_rektorluk"])
    m = b.get("materials") or {}
    p_found = m.get("foundation", fb[0])
    p_wall = m.get("wall", fb[1])
    p_trim = m.get("trim", fb[2])
    p_pilaster = m.get("pilaster", fb[3])
    p_glass = m.get("glass", fb[4])
    p_roof = m.get("roof", fb[5])
    p_roof_edge = m.get("roof_edge", fb[6])
    p_floor = m.get("floor", fb[7])
    p_accent = m.get("accent", fb[8])
    roof_style = m.get("roof_style", fb[9])

    # Foundation plinth down into slope
    build_foundation(cv, bx0, bz0, inside, y_base, p_found)

    # 1:1 structural perimeter rhythm (pilasters every 4 blocks, 2-block window bays)
    pilaster_mask = wall & ((np.floor(u / 4.0) != np.floor((u + 1.0) / 4.0)) | (np.floor(v / 4.0) != np.floor((v + 1.0) / 4.0)))
    bay_u = np.mod(np.round(u).astype(np.int32), 4)
    bay_v = np.mod(np.round(v).astype(np.int32), 4)
    window_bay = wall & (~pilaster_mask) & (((bay_u >= 1) & (bay_u <= 2)) | ((bay_v >= 1) & (bay_v <= 2)))
    if arch == "hero_teknokent":
        window_bay = wall & ((bay_u % 2 == 1) | (bay_v % 2 == 1))

    id_wall = cv.gid(p_wall)
    id_trim = cv.gid(p_trim)
    id_pil = cv.gid(p_pilaster)
    id_glass = cv.gid(p_glass)
    id_floor = cv.gid(p_floor)
    id_glow = cv.gid("minecraft:sea_lantern")
    id_roof = cv.gid(p_roof)
    id_roof_edge = cv.gid(p_roof_edge)
    id_accent = cv.gid(p_accent)
    id_louver = cv.gid("minecraft:smooth_quartz_slab[type=top]")

    # Clear interior volume for hero buildings + faculty
    is_walkable = arch in ("hero_rektorluk", "hero_daire", "hero_teknokent", "hero_faculty")
    if is_walkable:
        clear_interior_air(cv, bx0, bz0, eroded1, y_base + 1, y_base + total_h)

    # Floors and perimeter walls (tuned for 1:1 fh=4 or fh=5)
    for fl in range(floors):
        yf = y_base + fl * fh
        if is_walkable or fl == 0:
            cv.set_mask_slice(bx0, bz0, eroded1 if fl > 0 else inside, yf, id_floor)
        # Spandrel / horizontal rib band on facade
        if bid == "osm_1133586389":
            # Mimarlık Fakültesi: crisp white horizontal precast ribs on every floor
            cv.set_mask_slice(bx0, bz0, wall, yf, cv.gid("minecraft:smooth_quartz"))
        else:
            cv.set_mask_slice(bx0, bz0, wall, yf, id_trim if (fl > 0 or arch.startswith("hero_")) else id_pil)
        for dy in range(1, fh):
            yy = yf + dy
            if dy == 1:
                cv.set_mask_slice(bx0, bz0, wall, yy, id_wall)
                if arch == "hero_teknokent" and fl > 0:
                    cv.set_mask_slice(bx0, bz0, pilaster_mask, yy, id_glow)
            elif (fh == 4 and dy in (2, 3)) or (fh >= 5 and 2 <= dy <= fh - 2):
                cv.set_mask_slice(bx0, bz0, wall, yy, id_wall)
                cv.set_mask_slice(bx0, bz0, window_bay, yy, id_glass)
                cv.set_mask_slice(bx0, bz0, pilaster_mask, yy, id_pil)
            else:
                cv.set_mask_slice(bx0, bz0, wall, yy, id_wall)
                cv.set_mask_slice(bx0, bz0, pilaster_mask, yy, id_pil)
                if arch == "hero_teknokent" and dy == fh - 1:
                    cv.set_mask_slice(bx0, bz0, wall, yy, id_louver)

        # Interior ceiling lighting on walkable ground floor
        if is_walkable and fl == 0:
            zz_i, xx_i = np.indices((h, w))
            light_pts = eroded2 & (((xx_i + bx0) % 6 == 0) & ((zz_i + bz0) % 6 == 0))
            cv.set_mask_slice(bx0, bz0, light_pts, yf + fh - 1, id_glow)

    # Top cornice / parapet + roof
    y_top = y_base + total_h
    cv.set_mask_slice(bx0, bz0, inside, y_top, id_roof)
    cv.set_mask_slice(bx0, bz0, wall, y_top, id_trim)
    cv.set_mask_slice(bx0, bz0, wall, y_top + 1, id_accent if bid == "ms_954" else id_roof_edge)

    # Stepped hipped roofs for ALL hipped buildings (including Rektörlük, Eğitim, Veteriner, Fen/İnsani, İlahiyat, Lojmanlar, red/brown sat roofs)
    if roof_style == "hipped" and min(lu, wv) < 46:
        cur_m = eroded1
        step_er = 1 if min(lu, wv) < 18 else 2
        for ry in range(1, 5):
            if not cur_m.any():
                break
            cv.set_mask_slice(bx0, bz0, cur_m, y_top + ry, id_roof_edge if ry == 1 else id_roof)
            cur_m = binary_erosion(cur_m, iterations=step_er, border_value=0)
    elif arch == "workshop_lab":
        saw_mask = eroded2 & (np.mod(np.round(u).astype(np.int32), 7) < 3)
        cv.set_mask_slice(bx0, bz0, saw_mask, y_top + 1, id_glass)
        cv.set_mask_slice(bx0, bz0, saw_mask, y_top + 2, id_roof_edge)
    elif arch == "hero_teknokent":
        solar_m = eroded2 & (np.mod(np.round(v).astype(np.int32), 4) < 2)
        cv.set_mask_slice(bx0, bz0, solar_m, y_top + 1, cv.gid("minecraft:daylight_detector[inverted=false,power=0]"))
        cv.set_mask_slice(bx0, bz0, wall & (np.mod(np.round(u).astype(np.int32), 12) == 0), y_top + 2, id_glow)
    elif bid == "osm_1133586389":
        # Mimarlık Fakültesi sunlit glass roof monitor
        m_pent = binary_erosion(inside, iterations=4, border_value=0)
        if m_pent.any():
            m_pent_wall = m_pent & (~binary_erosion(m_pent, iterations=1, border_value=0))
            for dy in range(1, 3):
                cv.set_mask_slice(bx0, bz0, m_pent_wall, y_top + dy, id_glass)
            cv.set_mask_slice(bx0, bz0, m_pent, y_top + 3, cv.gid("minecraft:light_blue_stained_glass"))
    elif arch in ("hero_faculty", "hero_daire") and roof_style == "flat":
        m_pent = binary_erosion(inside, iterations=4, border_value=0)
        if m_pent.any():
            m_pent_wall = m_pent & (~binary_erosion(m_pent, iterations=1, border_value=0))
            for dy in range(1, 3):
                cv.set_mask_slice(bx0, bz0, m_pent_wall, y_top + dy, id_pil)
            cv.set_mask_slice(bx0, bz0, m_pent, y_top + 3, id_trim)

    # Entrance & bespoke interior/exterior details for verified landmark buildings
    if arch == "hero_rektorluk":
        _decorate_rektorluk(cv, b, bx0, bz0, inside, eroded2, y_base, fh)
    elif arch == "hero_daire":
        ex, ez, face = carve_entrance_opening(cv, b, y_base, width=5, height=3, door_kind="dark_oak_door")
        cv.add_sign(ex, y_base + 4, ez, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "Daire Baskan.", "Bilgi Islem", ""])
    elif arch == "hero_teknokent":
        ex, ez, face = carve_entrance_opening(cv, b, y_base, width=3, height=3, door_kind="dark_oak_door")
        if bid == "ms_297":
            _furnish_teknokent_lobby(cv, b, eroded2, y_base, fh)
            cv.add_sign(ex, y_base + 4, ez, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT", "TEKNOKENT", "Ar-Ge Merkezi", ""])
    elif arch == "hero_faculty":
        ex, ez, face = carve_entrance_opening(cv, b, y_base, width=3, height=3, door_kind="dark_oak_door")
        fx, fz = b["front_dir"]
        px, pz = -fz, fx
        if bid == "osm_1133586389":
            # Mimarlık Fakültesi iconic red-terracotta + blue-glass entrance tower
            tw_h = total_h + 3
            for dep in range(-3, 5):
                for lat in range(-4, 5):
                    qx = int(round(ex + fx * dep + px * lat))
                    qz = int(round(ez + fz * dep + pz * lat))
                    is_edge = abs(lat) == 4 or dep in (-3, 4)
                    if is_edge:
                        for yy in range(y_base + 1, y_base + tw_h + 1):
                            is_gl = (abs(lat) <= 2 and dep == 4 and (yy - y_base) >= 5 and (yy - y_base) <= tw_h - 2)
                            cv.set(qx, yy, qz, id_glass if is_gl else cv.gid("minecraft:red_terracotta"))
                    cv.set(qx, y_base + tw_h + 1, qz, cv.gid("minecraft:smooth_quartz"))
            # Re-carve entrance opening through tower base
            for dep in range(-2, 6):
                for lat in (-1, 0, 1):
                    qx = int(round(ex + fx * dep + px * lat))
                    qz = int(round(ez + fz * dep + pz * lat))
                    for yy in range(y_base + 1, y_base + 4):
                        cv.set(qx, yy, qz, 0)
            cv.add_sign(int(round(ex + fx * 5)), y_base + 4, int(round(ez + fz * 5)), f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "MIMARLIK", "FAKULTESI", ""])
            _furnish_faculty_lobby(cv, b, eroded2, y_base, fh)
        elif bid == "ms_537":
            # Veteriner Fakültesi: ground-floor Hayvan Anatomi Müzesi (FU_VID_33)
            _furnish_anatomy_museum(cv, b, bx0, bz0, eroded2, y_base, fh)
            cv.add_sign(ex, y_base + 4, ez, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "VETERINER FAK.", "Anatomi Muzesi", ""])
        elif bid == "osm_574818160":
            # Eğitim Fakültesi A Blok: burgundy/red entrance portal frame '1998' (FU_VID_25)
            for dep in (0, 1, 2):
                for lat in (-3, -2, 2, 3):
                    qx = int(round(ex + fx * dep + px * lat))
                    qz = int(round(ez + fz * dep + pz * lat))
                    cv.fill(qx, y_base + 1, qz, qx, y_base + 5, qz, "minecraft:red_nether_bricks")
                for lat in range(-3, 4):
                    qx = int(round(ex + fx * dep + px * lat))
                    qz = int(round(ez + fz * dep + pz * lat))
                    cv.set(qx, y_base + 5, qz, "minecraft:red_nether_bricks")
                    cv.set(qx, y_base + 6, qz, "minecraft:smooth_quartz")
            cv.add_sign(int(round(ex + fx * 2)), y_base + 5, int(round(ez + fz * 2)), f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "EGITIM FAK.", "A BLOK 1998", ""])
            _furnish_faculty_lobby(cv, b, eroded2, y_base, fh)
        elif bid == "ms_954":
            # Eczacılık Fakültesi: red fascia sign (FU_VID_24)
            cv.add_sign(ex, y_base + 4, ez, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "ECZACILIK", "FAKULTESI", ""])
            _furnish_faculty_lobby(cv, b, eroded2, y_base, fh)
        else:
            _furnish_faculty_lobby(cv, b, eroded2, y_base, fh)
            short = b["name"][:14]
            cv.add_sign(ex, y_base + 4, ez, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", short, "", ""])


def _furnish_anatomy_museum(cv: RegionCanvas, b: dict, bx0: int, bz0: int, eroded2: np.ndarray, y_base: int, fh: int) -> None:
    """Hayvan Anatomi Müzesi inside Veteriner Fak. (FU_VID_33): green pedestals + bone skeleton mounts."""
    h, w = eroded2.shape
    edt = distance_transform_edt(eroded2)
    iz_m, ix_m = np.unravel_index(np.argmax(edt), edt.shape)
    mcx, mcz = bx0 + int(ix_m), bz0 + int(iz_m)
    for row_z in (-4, 0, 4):
        for off_x in (-6, -2, 2, 6):
            tx, tz = mcx + off_x, mcz + row_z
            if 0 <= (tz - bz0) < h and 0 <= (tx - bx0) < w and eroded2[tz - bz0, tx - bx0]:
                cv.set(tx, y_base + 1, tz, "minecraft:green_concrete")
                cv.set(tx, y_base + 1, tz + 1 if (tz + 1 - bz0) < h and eroded2[tz + 1 - bz0, tx - bx0] else tz, "minecraft:lime_carpet")
                cv.set(tx, y_base + 2, tz, "minecraft:bone_block[axis=y]")
                if fh >= 4:
                    cv.set(tx, y_base + 3, tz, "minecraft:quartz_slab[type=bottom]")


def _decorate_rektorluk(cv: RegionCanvas, b: dict, bx0: int, bz0: int, inside: np.ndarray, eroded2: np.ndarray, y_base: int, fh: int) -> None:
    """1:1 Rektörlük: 6-column quartz portico, bordo frieze, Turkish & Fırat flags, chandelier & Senate Hall."""
    ex, ez, face = carve_entrance_opening(cv, b, y_base, width=5, height=4, door_kind="dark_oak_door")
    fx, fz = b["front_dir"]
    px, pz = -fz, fx
    # Projecting 6-column neoclassical portico (1:1 scale)
    for col in (-8, -5, -2, 2, 5, 8):
        for depth in (2, 5):
            qx = int(round(ex + fx * depth + px * col))
            qz = int(round(ez + fz * depth + pz * col))
            cv.fill(qx, y_base, qz, qx, y_base + 10, qz, "minecraft:quartz_pillar")
            cv.set(qx, y_base + 11, qz, "minecraft:smooth_quartz")
    # Portico roof & red bordo pediment frieze
    for depth in range(0, 7):
        for col in range(-9, 10):
            qx = int(round(ex + fx * depth + px * col))
            qz = int(round(ez + fz * depth + pz * col))
            cv.set(qx, y_base + 11, qz, "minecraft:smooth_quartz")
            cv.set(qx, y_base + 12, qz, "minecraft:red_nether_bricks")
            cv.set(qx, y_base + 13, qz, "minecraft:smooth_quartz")
            if depth <= 5 and abs(col) <= 8:
                cv.set(qx, y_base, qz, "minecraft:smooth_quartz")
    # Front stair apron down to plaza
    for step_i, depth in enumerate((6, 7, 8)):
        for col in range(-7, 8):
            qx = int(round(ex + fx * depth + px * col))
            qz = int(round(ez + fz * depth + pz * col))
            cv.set(qx, y_base - step_i, qz, "minecraft:smooth_quartz_slab[type=bottom]" if step_i == 0 else "minecraft:smooth_quartz")
    # Sign above entrance
    sx = int(round(ex + fx * 6))
    sz = int(round(ez + fz * 6))
    cv.add_sign(sx, y_base + 12, sz, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT", "UNIVERSITESI", "REKTORLUK", "1975"], color="white", glowing=True)

    # Twin flagpoles (Turkish Flag + Fırat Bordo-White) on plaza flanks
    for side, col_main in ((-1, "minecraft:red_wool"), (1, "minecraft:red_nether_bricks")):
        fp_x = int(round(ex + fx * 11 + px * (side * 11)))
        fp_z = int(round(ez + fz * 11 + pz * (side * 11)))
        cv.fill(fp_x, y_base, fp_z, fp_x, y_base + 12, fp_z, "minecraft:iron_bars")
        cv.set(fp_x, y_base + 13, fp_z, "minecraft:gold_block")
        for fl_i in range(1, 5):
            for fl_y in range(9, 12):
                fx_b = int(round(fp_x + px * fl_i * side))
                fz_b = int(round(fp_z + pz * fl_i * side))
                blk = col_main
                if side == -1 and fl_i == 2 and fl_y == 10:
                    blk = "minecraft:white_wool"
                elif side == 1 and fl_y == 10:
                    blk = "minecraft:white_wool"
                cv.set(fx_b, y_base + fl_y, fz_b, blk)

    # Ground floor interior: Marble lobby, red carpet runner, chandelier, reception desk, staircase to Senate Hall
    cx, cz = b["obb"]["cx"], b["obb"]["cz"]
    for d in range(-4, 8):
        for lat in (-1, 0, 1):
            rx = int(round(cx + fx * d + px * lat))
            rz = int(round(cz + fz * d + pz * lat))
            cv.set(rx, y_base + 1, rz, "minecraft:red_carpet")
    icx, icz = int(round(cx)), int(round(cz))
    for y in range(y_base + fh + 2, y_base + fh + 5):
        cv.set(icx, y, icz, "minecraft:chain")
    cv.fill(icx - 1, y_base + fh + 1, icz - 1, icx + 1, y_base + fh + 1, icz + 1, "minecraft:gold_block")
    cv.set(icx, y_base + fh, icz, "minecraft:sea_lantern")
    for ox, oz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv.set(icx + ox, y_base + fh, icz + oz, "minecraft:end_rod[facing=down]")
    # Open double-height atrium hole above lobby (±3)
    cv.fill(icx - 3, y_base + fh, icz - 3, icx + 3, y_base + fh, icz + 3, 0)
    # Reception desk
    rx = int(round(cx - fx * 3))
    rz = int(round(cz - fz * 3))
    for lat in range(-3, 4):
        cv.set(int(round(rx + px * lat)), y_base + 1, int(round(rz + pz * lat)), "minecraft:dark_oak_planks")
    # Staircase up to floor 2
    for st in range(fh):
        sx_s = int(round(cx + px * 5 - fx * (st - 1)))
        sz_s = int(round(cz + pz * 5 - fz * (st - 1)))
        cv.set(sx_s, y_base + 1 + st, sz_s, "minecraft:quartz_stairs[facing=north,half=bottom]")
        cv.set(sx_s + 1, y_base + 1 + st, sz_s, "minecraft:quartz_stairs[facing=north,half=bottom]")
        for cy_clear in range(y_base + 2 + st, y_base + 4 + st):
            cv.set(sx_s, cy_clear, sz_s, 0)
            cv.set(sx_s + 1, cy_clear, sz_s, 0)
    # Upper floor Senate Hall U-shaped conference table (±5)
    y2 = y_base + fh + 1
    for t_i in range(-5, 6):
        cv.set(int(round(cx + px * t_i - fx * 3)), y2, int(round(cz + pz * t_i - fz * 3)), "minecraft:dark_oak_slab[type=top]")
        if abs(t_i) == 5:
            for d_i in range(-3, 4):
                cv.set(int(round(cx + px * t_i + fx * d_i)), y2, int(round(cz + pz * t_i + fz * d_i)), "minecraft:dark_oak_slab[type=top]")


def _furnish_teknokent_lobby(cv: RegionCanvas, b: dict, eroded2: np.ndarray, y_base: int, fh: int) -> None:
    cx, cz = int(round(b["obb"]["cx"])), int(round(b["obb"]["cz"]))
    fx, fz = b["front_dir"]
    px, pz = -fz, fx
    for off in range(-6, 7, 3):
        tx = int(round(cx + px * off))
        tz = int(round(cz + pz * off))
        if cv.get(tx, y_base + 1, tz) == 0:
            cv.set(tx, y_base + 1, tz, "minecraft:quartz_slab[type=top]")
            cv.set(tx, y_base + 2, tz, "minecraft:end_rod[facing=up]")
    # Cyan holographic reception counter
    for lat in range(-3, 4):
        cv.set(int(round(cx + px * lat - fx * 2)), y_base + 1, int(round(cz + pz * lat - fz * 2)), "minecraft:cyan_concrete")


def _furnish_faculty_lobby(cv: RegionCanvas, b: dict, eroded2: np.ndarray, y_base: int, fh: int) -> None:
    cx, cz = int(round(b["obb"]["cx"])), int(round(b["obb"]["cz"]))
    fx, fz = b["front_dir"]
    px, pz = -fz, fx
    # Info desk + sample lecture hall rows
    for lat in range(-3, 4):
        tx = int(round(cx + px * lat))
        tz = int(round(cz + pz * lat))
        cv.set(tx, y_base + 1, tz, "minecraft:oak_planks")
    # Tiered lecture rows behind desk
    for row in range(3):
        for lat in range(-6, 7):
            tx = int(round(cx - fx * (4 + row * 2) + px * lat))
            tz = int(round(cz - fz * (4 + row * 2) + pz * lat))
            cv.set(tx, y_base + 1 + row, tz, "minecraft:oak_stairs[facing=north,half=bottom]")
    # Ceiling lanterns
    for lat in (-5, 0, 5):
        cv.set(int(round(cx + px * lat)), y_base + fh - 1, int(round(cz + pz * lat)), "minecraft:sea_lantern")


def build_hero_library(cv: RegionCanvas, b: dict) -> None:
    """1:1 Merkez Kütüphane: white frames, warm vertical acacia wood louvers, red parapet & reception desk, book-return kiosk."""
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    if bx0 + w + 6 < cv.x0 or bx0 - 6 > cv.x1 or bz0 + h + 6 < cv.z0 or bz0 - 6 > cv.z1:
        return
    y_base = int(b["y_base"])
    floors = int(b.get("floors", 4))
    fh = int(b.get("floor_h", 5))
    total_h = floors * fh
    eroded1 = binary_erosion(inside, iterations=1, border_value=0)
    eroded2 = binary_erosion(inside, iterations=2, border_value=0)
    wall = inside & (~eroded1)
    u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, b["obb"], b["front_dir"])

    build_foundation(cv, bx0, bz0, inside, y_base, "minecraft:stone_bricks")
    clear_interior_air(cv, bx0, bz0, eroded1, y_base + 1, y_base + total_h)

    id_white = cv.gid("minecraft:white_concrete")
    id_quartz = cv.gid("minecraft:smooth_quartz")
    id_red = cv.gid("minecraft:red_concrete")
    id_wood = cv.gid("minecraft:stripped_acacia_log[axis=y]")
    id_glass = cv.gid("minecraft:gray_stained_glass")
    id_skylight = cv.gid("minecraft:light_blue_stained_glass")
    id_oak = cv.gid("minecraft:oak_planks")
    id_book = cv.gid("minecraft:bookshelf")
    id_cbook = cv.gid("minecraft:chiseled_bookshelf")
    id_sea = cv.gid("minecraft:sea_lantern")

    # Anchor sunlit atrium at deepest interior point inside L/V-shaped library footprint
    edt = distance_transform_edt(eroded2)
    max_iz, max_ix = np.unravel_index(np.argmax(edt), edt.shape)
    icx, icz = bx0 + int(max_ix), bz0 + int(max_iz)
    zz_l, xx_l = np.indices((h, w))
    atrium = (np.abs((bx0 + xx_l) - icx) < 6) & (np.abs((bz0 + zz_l) - icz) < 6) & eroded2
    # Vertical timber louvers every 2 blocks on exterior facade (real photo match!)
    louver = wall & ((np.mod(np.round(u).astype(np.int32), 2) == 0) | (np.mod(np.round(v).astype(np.int32), 2) == 0))

    for fl in range(floors):
        yf = y_base + fl * fh
        fl_mask = eroded1 & (~atrium) if fl > 0 else inside
        cv.set_mask_slice(bx0, bz0, fl_mask, yf, id_quartz if fl == 0 else id_oak)
        if fl > 0:
            bal = atrium & (~binary_erosion(atrium, iterations=1, border_value=0))
            cv.set_mask_slice(bx0, bz0, bal, yf + 1, id_glass)
        # Crisp white horizontal wrapping frames
        cv.set_mask_slice(bx0, bz0, wall, yf, id_white)
        for dy in range(1, fh):
            yy = yf + dy
            cv.set_mask_slice(bx0, bz0, wall, yy, id_glass)
            if fl > 0:
                cv.set_mask_slice(bx0, bz0, louver, yy, id_wood)
            elif dy == 1:
                cv.set_mask_slice(bx0, bz0, wall, yy, id_white)
            if dy == fh - 1:
                cv.set_mask_slice(bx0, bz0, wall, yy, id_white)

        # Bookshelf stacks & reading tables inside wings
        dist_from_atrium = np.hypot((bx0 + xx_l) - icx, (bz0 + zz_l) - icz)
        shelf_area = eroded2 & (~atrium) & (dist_from_atrium > 8.0)
        shelves = shelf_area & (np.mod(np.round(u).astype(np.int32), 5) == 0) & (np.mod(np.round(v).astype(np.int32), 6) < 4)
        cv.set_mask_slice(bx0, bz0, shelves, yf + 1, id_book)
        cv.set_mask_slice(bx0, bz0, shelves, yf + 2, id_cbook)
        cv.set_mask_slice(bx0, bz0, shelves, yf + 3, id_book)
        lights = fl_mask & ((xx_l + bx0) % 6 == 0) & ((zz_l + bz0) % 6 == 0)
        cv.set_mask_slice(bx0, bz0, lights, yf + fh - 1, id_sea)

    # White flat roof, central skylight & bright red 'KÜTÜPHANE' parapet fascia (FU_VID_13)
    y_top = y_base + total_h
    cv.set_mask_slice(bx0, bz0, inside, y_top, id_white)
    cv.set_mask_slice(bx0, bz0, atrium, y_top, id_skylight)
    cv.set_mask_slice(bx0, bz0, wall, y_top + 1, id_red)
    cv.set_mask_slice(bx0, bz0, wall, y_top + 2, id_quartz)

    # Ground lobby: curved red reception desk (FU_VID_15), wooden book-return kiosk (FU_VID_14), study desks
    for d_ang in range(-45, 46, 15):
        ar = math.radians(d_ang)
        rx = icx + int(round(math.sin(ar) * 4))
        rz = icz + int(round(math.cos(ar) * 3))
        if 0 <= (rz - bz0) < h and 0 <= (rx - bx0) < w and eroded2[rz - bz0, rx - bx0]:
            cv.set(rx, y_base + 1, rz, id_red)
    # Book-return kiosk on west flank of atrium
    kx, kz = icx - 4, icz - 2
    if 0 <= (kz - bz0) < h and 0 <= (kx - bx0) < w and eroded2[kz - bz0, kx - bx0]:
        cv.fill(kx, y_base + 1, kz, kx, y_base + 2, kz + 2, id_oak)
        cv.set(kx, y_base + 2, kz + 1, id_cbook)
        cv.set(kx, y_base + 3, kz + 1, id_red)
    for ox in (-3, 2):
        for oz in (-3,):
            if 0 <= (icz + oz - bz0) < h and 0 <= (icx + ox - bx0) < w and eroded2[icz + oz - bz0, icx + ox - bx0]:
                cv.fill(icx + ox - 1, y_base + 1, icz + oz, icx + ox + 1, y_base + 1, icz + oz, "minecraft:oak_slab[type=top]")
                cv.set(icx + ox, y_base + 2, icz + oz, "minecraft:lantern[hanging=false]")
                cv.set(icx + ox, y_base + 1, icz + oz + 1, "minecraft:oak_stairs[facing=north,half=bottom]")
    for y in range(y_base + 10, y_top):
        cv.set(icx, y, icz, "minecraft:chain")
    cv.fill(icx - 1, y_base + 9, icz - 1, icx + 1, y_base + 9, icz + 1, id_sea)

    # Staircase linking all 4 floors beside atrium (kept inside eroded2)
    for fl in range(floors - 1):
        yf = y_base + fl * fh
        for st in range(fh):
            sx, sz = icx + 6, icz - 2 + st
            if 0 <= (sz - bz0) < h and 0 <= (sx - bx0) < w and eroded2[sz - bz0, sx - bx0]:
                cv.set(sx, yf + 1 + st, sz, "minecraft:quartz_stairs[facing=south,half=bottom]")
                cv.set(sx + 1, yf + 1 + st, sz, "minecraft:quartz_stairs[facing=south,half=bottom]")
                cv.fill(sx, yf + 2 + st, sz, sx + 1, yf + 4 + st, sz, 0)

    ex, ez, face = carve_entrance_opening(cv, b, y_base, width=5, height=4, door_kind="dark_oak_door")
    fx, fz = b["front_dir"]
    px, pz = -fz, fx
    for dep in range(0, 5):
        for lat in range(-6, 7):
            cv.set(int(round(ex + fx * dep + px * lat)), y_base + 5, int(round(ez + fz * dep + pz * lat)), id_red)
    cv.add_sign(int(round(ex + fx * 4)), y_base + 5, int(round(ez + fz * 4)), f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "MERKEZ", "KUTUPHANE", ""], color="white", glowing=True)
    # Rooftop red sign banner above entrance side
    cv.add_sign(int(round(ex + fx * 1)), y_top + 1, int(round(ez + fz * 1)), f"minecraft:oak_wall_sign[facing={face}]", ["KUTUPHANE", "MERKEZ", "", ""], color="white", glowing=True)


def build_hero_mosque(cv: RegionCanvas, b: dict) -> None:
    """1:1 Murad Camii: pure white concrete walls, sky-blue dome with radial white ribs, twin slender white minarets."""
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    if bx0 + w + 22 < cv.x0 or bx0 - 22 > cv.x1 or bz0 + h + 22 < cv.z0 or bz0 - 22 > cv.z1:
        return

    y_base = int(b["y_base"])
    eroded1 = binary_erosion(inside, iterations=1, border_value=0)
    wall = inside & (~eroded1)
    cx, cz = int(round(b["obb"]["cx"])), int(round(b["obb"]["cz"]))
    wall_h = 12

    id_white = cv.gid("minecraft:white_concrete")
    id_calcite = cv.gid("minecraft:calcite")
    id_quartz = cv.gid("minecraft:smooth_quartz")
    id_dome = cv.gid("minecraft:light_blue_concrete")
    id_dome_rib = cv.gid("minecraft:white_concrete")
    id_spire = cv.gid("minecraft:light_gray_concrete")
    id_gold = cv.gid("minecraft:gold_block")
    id_glass = cv.gid("minecraft:light_blue_stained_glass")
    id_glass2 = cv.gid("minecraft:cyan_stained_glass")
    id_carpet = cv.gid("minecraft:cyan_carpet")
    id_carpet2 = cv.gid("minecraft:light_blue_carpet")
    id_gold_c = cv.gid("minecraft:yellow_carpet")
    id_sea = cv.gid("minecraft:sea_lantern")

    build_foundation(cv, bx0, bz0, inside, y_base, "minecraft:stone_bricks")
    clear_interior_air(cv, bx0, bz0, eroded1, y_base + 1, y_base + wall_h + 16)

    # Floor & prayer carpet rows
    cv.set_mask_slice(bx0, bz0, inside, y_base, id_quartz)
    zz_i, xx_i = np.indices((h, w))
    c_row = np.mod((xx_i + bx0) + (zz_i + bz0), 4)
    cv.set_mask_slice(bx0, bz0, eroded1, y_base + 1, id_carpet)
    cv.set_mask_slice(bx0, bz0, eroded1 & (c_row == 0), y_base + 1, id_carpet2)
    cv.set_mask_slice(bx0, bz0, eroded1 & (c_row == 2), y_base + 1, id_gold_c)

    # Pure white walls with arched stained-glass windows
    u, v, _, _, _, _ = local_uv_grid(bx0, bz0, h, w, b["obb"], b["front_dir"])
    win_band = wall & (((np.mod(np.round(u).astype(np.int32), 5) >= 1) & (np.mod(np.round(u).astype(np.int32), 5) <= 3)) |
                       ((np.mod(np.round(v).astype(np.int32), 5) >= 1) & (np.mod(np.round(v).astype(np.int32), 5) <= 3)))
    for dy in range(1, wall_h + 1):
        yy = y_base + dy
        cv.set_mask_slice(bx0, bz0, wall, yy, id_quartz if dy in (1, 6, wall_h) else (id_calcite if dy % 2 == 0 else id_white))
        if dy in (3, 4, 5) or dy in (8, 9, 10):
            cv.set_mask_slice(bx0, bz0, win_band, yy, id_glass if dy % 2 == 0 else id_glass2)
    cv.set_mask_slice(bx0, bz0, inside, y_base + wall_h, id_white)
    cv.set_mask_slice(bx0, bz0, wall, y_base + wall_h + 1, id_quartz)

    # Grand sky-blue central dome (r=10) with drum (h=3) & radial white ribs every 30 deg (FU_VID_06,12)
    dome_y0 = y_base + wall_h + 1
    dome_r = 10
    for dy in range(0, 3):
        for dz in range(-dome_r - 1, dome_r + 2):
            for dx in range(-dome_r - 1, dome_r + 2):
                d = math.hypot(dx, dz)
                if dome_r - 0.5 <= d <= dome_r + 0.8:
                    ang_d = int(round(math.degrees(math.atan2(dz, dx)))) % 30
                    if dy == 1 and (-4 <= ang_d <= 4 or ang_d >= 26):
                        cv.set(cx + dx, dome_y0 + dy, cz + dz, id_glass)
                    else:
                        cv.set(cx + dx, dome_y0 + dy, cz + dz, id_quartz if dy == 2 else id_white)
    dome_base = dome_y0 + 3
    for dy in range(0, dome_r + 1):
        r_ring = math.sqrt(max(0.0, dome_r * dome_r - dy * dy * 1.15))
        for dz in range(-dome_r - 1, dome_r + 2):
            for dx in range(-dome_r - 1, dome_r + 2):
                d = math.hypot(dx, dz)
                if r_ring - 1.5 <= d <= r_ring + 0.8:
                    ang_m = abs((math.degrees(math.atan2(dz, dx)) + 360.0) % 30.0)
                    is_rib = (ang_m < 4.5 or ang_m > 25.5) or dy == 0
                    cv.set(cx + dx, dome_base + dy, cz + dz, id_dome_rib if is_rib else id_dome)
    # Gold alem spire atop main dome
    top_dome_y = dome_base + int(dome_r * 0.93)
    cv.fill(cx, top_dome_y, cz, cx, top_dome_y + 4, cz, id_gold)

    # 4 half-domes in sky blue + white rim
    for ox, oz in ((-7, 0), (7, 0), (0, -7), (0, 7)):
        hr = 5
        for dy in range(0, hr + 1):
            r_ring = math.sqrt(max(0.0, hr * hr - dy * dy * 1.2))
            for dz in range(-hr, hr + 1):
                for dx in range(-hr, hr + 1):
                    d = math.hypot(dx, dz)
                    if r_ring - 1.4 <= d <= r_ring + 0.7:
                        cv.set(cx + ox + dx, dome_y0 + dy, cz + oz + dz, id_dome_rib if dy == 0 else id_dome)

    # Twin slender white minarets at cx ± 14, cz - 10 (total ~44 blocks tall)
    for side in (-1, 1):
        mx = cx + side * 14
        mz = cz - 10
        cv.fill(mx - 1, y_base - 4, mz - 1, mx + 1, y_base + 8, mz + 1, id_white)
        cv.fill(mx - 1, y_base + 8, mz - 1, mx + 1, y_base + 8, mz + 1, id_quartz)
        for my in range(y_base + 9, y_base + 33):
            for oz in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    if abs(ox) + abs(oz) <= 1:
                        cv.set(mx + ox, my, mz + oz, id_quartz if my in (y_base + 19, y_base + 27) else id_white)
        # Double white şerefe balcony rings
        for by in (y_base + 19, y_base + 27):
            for oz in range(-3, 4):
                for ox in range(-3, 4):
                    d_s = math.hypot(ox, oz)
                    if d_s <= 2.3:
                        cv.set(mx + ox, by, mz + oz, id_quartz)
                        if d_s >= 1.5:
                            cv.set(mx + ox, by + 1, mz + oz, "minecraft:quartz_block")
            cv.set(mx + 2, by + 2, mz, "minecraft:lantern[hanging=false]")
            cv.set(mx - 2, by + 2, mz, "minecraft:lantern[hanging=false]")
        # Light-blue / silver conical spire (+8) + gold alem (+4)
        for dy in range(8):
            r_s = 1 if dy < 5 else 0
            for oz in range(-r_s, r_s + 1):
                for ox in range(-r_s, r_s + 1):
                    if abs(ox) + abs(oz) <= r_s:
                        cv.set(mx + ox, y_base + 33 + dy, mz + oz, id_dome if dy % 2 == 0 else id_spire)
        cv.fill(mx, y_base + 41, mz, mx, y_base + 44, mz, id_gold)

    # Interior: ring chandelier (r=5), gold mihrab (cz+9), carved minber (cx-3, cz+4..9)
    cv.fill(cx, dome_base - 1, cz, cx, dome_base + 8, cz, "minecraft:chain")
    for ang_deg in range(0, 360, 20):
        ar = math.radians(ang_deg)
        lx, lz = int(round(cx + math.cos(ar) * 5)), int(round(cz + math.sin(ar) * 5))
        cv.set(lx, y_base + 5, lz, id_gold)
        cv.set(lx, y_base + 4, lz, "minecraft:lantern[hanging=true]")
        if ang_deg % 60 == 0:
            for cy_ch in range(y_base + 6, dome_base):
                cv.set(lx, cy_ch, lz, "minecraft:chain")
    cv.fill(cx - 1, y_base + 1, cz + 9, cx + 1, y_base + 6, cz + 10, id_gold)
    cv.set(cx, y_base + 1, cz + 9, 0)
    cv.set(cx, y_base + 2, cz + 9, 0)
    cv.set(cx, y_base + 3, cz + 9, id_sea)
    for st in range(6):
        cv.set(cx - 3, y_base + 1 + st, cz + 4 + st, "minecraft:spruce_stairs[facing=south,half=bottom]")
        if st > 0:
            cv.fill(cx - 3, y_base + 1, cz + 4 + st, cx - 3, y_base + st, cz + 4 + st, "minecraft:dark_oak_planks")
    # Entrance opening on north courtyard side
    for lat in range(-2, 3):
        for dy in range(1, 5):
            for dep in range(-15, -7):
                cv.set(cx + lat, y_base + dy, cz + dep, 0)
    cv.add_sign(cx, y_base + 5, cz - 12, "minecraft:oak_wall_sign[facing=north]", ["FIRAT UNIV.", "MURAD CAMII", "2019", ""])


def build_hero_mosque_courtyard(cv: RegionCanvas, b: dict) -> None:
    """1:1 White concrete circular courtyard colonnade + octagonal şadırvan fountain outside Murad Camii."""
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=1)
    h, w = inside.shape
    if bx0 + w + 4 < cv.x0 or bx0 - 4 > cv.x1 or bz0 + h + 4 < cv.z0 or bz0 - 4 > cv.z1:
        return
    inner_pts = b.get("inner_cutout")
    if inner_pts:
        ix0, iz0, imask = rasterize_polygon_mask(inner_pts, pad=0)
        oy0, ox0 = max(bz0, iz0), max(bx0, ix0)
        oy1, ox1 = min(bz0 + h, iz0 + imask.shape[0]), min(bx0 + w, ix0 + imask.shape[1])
        if oy1 > oy0 and ox1 > ox0:
            inside[oy0 - bz0 : oy1 - bz0, ox0 - bx0 : ox1 - bx0] &= (~imask[oy0 - iz0 : oy1 - iz0, ox0 - ix0 : ox1 - ix0])
    y_base = int(b["y_base"])
    edge = inside & (~binary_erosion(inside, iterations=1, border_value=0))
    id_white = cv.gid("minecraft:white_concrete")
    id_col = cv.gid("minecraft:quartz_pillar")
    id_pave = cv.gid("minecraft:polished_diorite")
    cv.set_mask_slice(bx0, bz0, inside, y_base, id_pave)
    cv.set_mask_slice(bx0, bz0, edge, y_base + 1, id_white)
    cv.set_mask_slice(bx0, bz0, edge, y_base + 2, id_white)
    # Periodic colonnade canopy
    zz_i, xx_i = np.indices((h, w))
    col_pts = edge & (((xx_i + bx0) + (zz_i + bz0)) % 5 == 0)
    cv.set_mask_slice(bx0, bz0, col_pts, y_base + 3, id_col)
    cv.set_mask_slice(bx0, bz0, col_pts, y_base + 4, id_white)

    # Octagonal şadırvan at cz - 12, r = 3.5
    cx, cz = int(round(b["obb"]["cx"])), int(round(b["obb"]["cz"] - 12))
    for oz in range(-4, 5):
        for ox in range(-4, 5):
            d = math.hypot(ox, oz)
            if d <= 3.5:
                cv.set(cx + ox, y_base, cz + oz, "minecraft:prismarine_bricks")
                if d <= 2.3:
                    cv.set(cx + ox, y_base + 1, cz + oz, "minecraft:water")
                else:
                    cv.set(cx + ox, y_base + 1, cz + oz, "minecraft:white_concrete")
            if 2.7 <= d <= 3.4 and (abs(ox) in (0, 2) or abs(oz) in (0, 2)):
                cv.fill(cx + ox, y_base + 1, cz + oz, cx + ox, y_base + 4, cz + oz, "minecraft:quartz_pillar")
            if d <= 3.8:
                cv.set(cx + ox, y_base + 5, cz + oz, "minecraft:smooth_quartz_slab[type=bottom]")
    cv.fill(cx, y_base + 1, cz, cx, y_base + 2, cz, "minecraft:white_concrete")
    cv.set(cx, y_base + 3, cz, "minecraft:water")
    cv.set(cx, y_base + 6, cz, "minecraft:gold_block")


def build_hero_akm(cv: RegionCanvas, b: dict) -> None:
    """1:1 Atatürk Kültür Merkezi: sandstone/quartz fins, glass foyer, renovated dark seats & royal-blue stage curtain (FU_VID_16,17)."""
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    if bx0 + w + 6 < cv.x0 or bx0 - 6 > cv.x1 or bz0 + h + 6 < cv.z0 or bz0 - 6 > cv.z1:
        return
    y_base = int(b["y_base"])
    total_h = 14
    eroded1 = binary_erosion(inside, iterations=1, border_value=0)
    eroded2 = binary_erosion(inside, iterations=2, border_value=0)
    wall = inside & (~eroded1)
    u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, b["obb"], b["front_dir"])

    build_foundation(cv, bx0, bz0, inside, y_base, "minecraft:stone_bricks")
    clear_interior_air(cv, bx0, bz0, eroded1, y_base + 1, y_base + total_h)

    id_wall = cv.gid("minecraft:smooth_sandstone")
    id_quartz = cv.gid("minecraft:smooth_quartz")
    id_bordo = cv.gid("minecraft:red_nether_bricks")
    id_glass = cv.gid("minecraft:cyan_stained_glass")
    id_wood = cv.gid("minecraft:dark_oak_planks")
    id_seat = cv.gid("minecraft:deepslate_tile_stairs[facing=south,half=bottom]")
    id_carpet = cv.gid("minecraft:gray_concrete")
    id_sea = cv.gid("minecraft:sea_lantern")

    cv.set_mask_slice(bx0, bz0, inside, y_base, cv.gid("minecraft:polished_diorite"))
    fins = wall & ((np.mod(np.round(u).astype(np.int32), 3) == 0) | (np.mod(np.round(v).astype(np.int32), 3) == 0))
    for dy in range(1, total_h):
        yy = y_base + dy
        cv.set_mask_slice(bx0, bz0, wall, yy, id_wall)
        if dy in range(2, 10):
            cv.set_mask_slice(bx0, bz0, wall & (v > 0), yy, id_glass)
            cv.set_mask_slice(bx0, bz0, fins & (v > 0), yy, id_quartz)
        if dy in (11, 12):
            cv.set_mask_slice(bx0, bz0, wall, yy, id_bordo)
    cv.set_mask_slice(bx0, bz0, inside, y_base + total_h, cv.gid("minecraft:light_gray_concrete"))
    cv.set_mask_slice(bx0, bz0, wall, y_base + total_h + 1, id_quartz)

    # Interior auditorium: Stage at -v, royal-blue curtain, Turkish flag backdrop, 7 dark anthracite seating rows
    stage = eroded2 & (v < -8.0) & (np.abs(u) < 11.0)
    cv.set_mask_slice(bx0, bz0, stage, y_base + 1, id_wood)
    cv.set_mask_slice(bx0, bz0, stage, y_base + 2, id_wood)
    curtain = eroded2 & (v >= -9.0) & (v <= -7.5) & (np.abs(u) >= 8.0) & (np.abs(u) <= 11.5)
    for dy in range(3, 10):
        cv.set_mask_slice(bx0, bz0, curtain, y_base + dy, cv.gid("minecraft:blue_wool"))
    # Turkish flag backdrop centered at back wall of stage
    flag_bg = eroded2 & (v >= -11.5) & (v <= -9.8) & (np.abs(u) <= 3.5)
    for dy in range(4, 9):
        cv.set_mask_slice(bx0, bz0, flag_bg, y_base + dy, cv.gid("minecraft:red_wool"))
    flag_cres = eroded2 & (v >= -11.5) & (v <= -9.8) & (np.abs(u) <= 1.0)
    for dy in (5, 6, 7):
        cv.set_mask_slice(bx0, bz0, flag_cres, y_base + dy, cv.gid("minecraft:white_wool"))

    # 7 raked dark anthracite seating rows
    for row in range(7):
        rv_min = -5.5 + row * 2.0
        rv_max = rv_min + 1.2
        rm = eroded2 & (v >= rv_min) & (v < rv_max) & (np.abs(u) < 10.0) & (np.abs(u) > 1.5)
        for ry in range(1, row + 1):
            cv.set_mask_slice(bx0, bz0, rm, y_base + ry, cv.gid("minecraft:spruce_planks"))
        cv.set_mask_slice(bx0, bz0, rm, y_base + row + 1, id_seat)
    aisle = eroded2 & (v >= -7.0) & (v <= 10.0) & (np.abs(u) <= 1.5)
    cv.set_mask_slice(bx0, bz0, aisle, y_base + 1, id_carpet)
    # White acoustic wall columns
    acou = eroded1 & (~eroded2) & (np.mod(np.round(v).astype(np.int32), 4) == 0)
    for dy in range(2, total_h - 1):
        cv.set_mask_slice(bx0, bz0, acou, y_base + dy, id_quartz)
    lights = eroded2 & (np.mod(np.round(u).astype(np.int32), 6) == 0) & (np.mod(np.round(v).astype(np.int32), 6) == 0)
    cv.set_mask_slice(bx0, bz0, lights, y_base + total_h - 1, id_sea)

    ex, ez, face = carve_entrance_opening(cv, b, y_base, width=5, height=4, door_kind="dark_oak_door")
    fx, fz = b["front_dir"]
    px, pz = -fz, fx
    for dep in range(0, 5):
        for lat in range(-7, 8):
            cv.set(int(round(ex + fx * dep + px * lat)), y_base + 5, int(round(ez + fz * dep + pz * lat)), id_bordo)
    cv.add_sign(int(round(ex + fx * 4)), y_base + 5, int(round(ez + fz * 4)), f"minecraft:oak_wall_sign[facing={face}]", ["ATATURK", "KULTUR MERKEZI", "Konferans", "Salonu"])


def build_hero_hospital(cv: RegionCanvas, b: dict) -> None:
    """1:1 F.Ü. Hastanesi: cream/sage-green grid facade, terracotta vertical accents, Acil Servis canopy, Helipad (FU_VID_30..32)."""
    is_main = b["archetype"] == "hero_hospital_main"
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    if bx0 + w + 8 < cv.x0 or bx0 - 8 > cv.x1 or bz0 + h + 8 < cv.z0 or bz0 - 8 > cv.z1:
        return
    y_base = int(b["y_base"])
    floors = int(b["floors"])
    fh = int(b["floor_h"])
    total_h = floors * fh
    eroded1 = binary_erosion(inside, iterations=1, border_value=0)
    eroded2 = binary_erosion(inside, iterations=2, border_value=0)
    wall = inside & (~eroded1)
    u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, b["obb"], b["front_dir"])

    build_foundation(cv, bx0, bz0, inside, y_base, "minecraft:stone_bricks")
    if is_main:
        clear_interior_air(cv, bx0, bz0, eroded1, y_base + 1, y_base + fh + 2)

    id_wall = cv.gid("minecraft:white_terracotta")
    id_sage = cv.gid("minecraft:green_terracotta")
    id_terra = cv.gid("minecraft:terracotta")
    id_glass = cv.gid("minecraft:gray_stained_glass")
    id_white = cv.gid("minecraft:white_concrete")
    id_lgray = cv.gid("minecraft:light_gray_concrete")
    id_red = cv.gid("minecraft:red_concrete")
    id_sea = cv.gid("minecraft:sea_lantern")
    id_floor = cv.gid("minecraft:smooth_quartz")

    grid_band = wall & ((np.mod(np.round(u).astype(np.int32), 5) == 0) | (np.mod(np.round(v).astype(np.int32), 5) == 0))
    corner_accent = wall & ((np.abs(u) > lu * 0.42) | (np.abs(v) > wv * 0.42))
    for fl in range(floors):
        yf = y_base + fl * fh
        if is_main and fl <= 1:
            cv.set_mask_slice(bx0, bz0, eroded1 if fl > 0 else inside, yf, id_floor)
        # Cream & sage-green horizontal spandrel bands
        cv.set_mask_slice(bx0, bz0, wall, yf, id_sage if fl % 2 == 0 else id_wall)
        for dy in range(1, fh):
            yy = yf + dy
            if dy in (2, 3) and fh >= 4:
                cv.set_mask_slice(bx0, bz0, wall, yy, id_glass)
                cv.set_mask_slice(bx0, bz0, grid_band, yy, id_sage)
                cv.set_mask_slice(bx0, bz0, corner_accent & grid_band, yy, id_terra)
            else:
                cv.set_mask_slice(bx0, bz0, wall, yy, id_wall)
                cv.set_mask_slice(bx0, bz0, corner_accent & grid_band, yy, id_terra)
    y_top = y_base + total_h
    cv.set_mask_slice(bx0, bz0, inside, y_top, id_white)
    cv.set_mask_slice(bx0, bz0, wall, y_top + 1, id_lgray)
    cv.set_mask_slice(bx0, bz0, wall, y_top + 2, id_sage)

    if is_main:
        # Rooftop Helipad (r=8, yellow ring 6.5..7.8, white 'H')
        cx, cz = int(round(b["obb"]["cx"])), int(round(b["obb"]["cz"]))
        for oz in range(-8, 9):
            for ox in range(-8, 9):
                d = math.hypot(ox, oz)
                if d <= 8.0:
                    blk = "minecraft:gray_concrete"
                    if 6.5 <= d <= 7.8:
                        blk = "minecraft:yellow_concrete"
                    cv.set(cx + ox, y_top + 1, cz + oz, blk)
                    if 7.6 <= d <= 8.2 and (ox + oz) % 3 == 0:
                        cv.set(cx + ox, y_top + 2, cz + oz, "minecraft:shroomlight")
        cv.fill(cx - 3, y_top + 1, cz - 4, cx - 2, y_top + 1, cz + 4, id_white)
        cv.fill(cx + 2, y_top + 1, cz - 4, cx + 3, y_top + 1, cz + 4, id_white)
        cv.fill(cx - 2, y_top + 1, cz - 1, cx + 2, y_top + 1, cz + 1, id_white)

        # ACİL SERVİS red-and-white canopy (1:1 scale)
        ex, ez, face = carve_entrance_opening(cv, b, y_base, width=5, height=4, door_kind="dark_oak_door")
        fx, fz = b["front_dir"]
        px, pz = -fz, fx
        for dep in range(0, 9):
            for lat in range(-6, 7):
                blk = id_red if (abs(lat) == 6 or dep == 8) else id_white
                cv.set(int(round(ex + fx * dep + px * lat)), y_base + 5, int(round(ez + fz * dep + pz * lat)), blk)
        for col in (-6, 6):
            cv.fill(int(round(ex + fx * 8 + px * col)), y_base, int(round(ez + fz * 8 + pz * col)),
                    int(round(ex + fx * 8 + px * col)), y_base + 4, int(round(ez + fz * 8 + pz * col)), id_white)
        cv.add_sign(int(round(ex + fx * 8)), y_base + 5, int(round(ez + fz * 8)), f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "HASTANESI", "ACIL SERVIS", ""], color="white", glowing=True)

        # Ground floor waiting lobby
        edt_h = distance_transform_edt(eroded2)
        hiz, hix = np.unravel_index(np.argmax(edt_h), edt_h.shape)
        hcx, hcz = bx0 + int(hix), bz0 + int(hiz)
        for lat in range(-6, 7):
            tx, tz = int(round(hcx + px * lat)), int(round(hcz + pz * lat))
            if 0 <= (tz - bz0) < h and 0 <= (tx - bx0) < w and eroded2[tz - bz0, tx - bx0]:
                cv.set(tx, y_base + 1, tz, id_sage)
        for row in (4, 7, 10):
            for lat in range(-7, 8, 2):
                tx, tz = int(round(hcx + fx * row + px * lat)), int(round(hcz + fz * row + pz * lat))
                if 0 <= (tz - bz0) < h and 0 <= (tx - bx0) < w and eroded2[tz - bz0, tx - bx0]:
                    cv.set(tx, y_base + 1, tz, "minecraft:birch_stairs[facing=north,half=bottom]")
        lights = eroded2 & ((np.mod(np.round(u).astype(np.int32), 6) == 0) & (np.mod(np.round(v).astype(np.int32), 6) == 0))
        cv.set_mask_slice(bx0, bz0, lights, y_base + fh - 1, id_sea)


def build_hero_sports_hall(cv: RegionCanvas, b: dict) -> None:
    """1:1 Çok Amaçlı Spor Salonu: metallic silver vaulted roof, blue glazed fascia (FU_VID_19), hardwood court & bleachers."""
    bx0, bz0, inside = rasterize_polygon_mask(b["poly"], pad=2)
    h, w = inside.shape
    if bx0 + w + 4 < cv.x0 or bx0 - 4 > cv.x1 or bz0 + h + 4 < cv.z0 or bz0 - 4 > cv.z1:
        return
    y_base = int(b["y_base"])
    eroded1 = binary_erosion(inside, iterations=1, border_value=0)
    eroded2 = binary_erosion(inside, iterations=2, border_value=0)
    wall = inside & (~eroded1)
    u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, b["obb"], b["front_dir"])

    build_foundation(cv, bx0, bz0, inside, y_base, "minecraft:stone_bricks")
    clear_interior_air(cv, bx0, bz0, eroded1, y_base + 1, y_base + 22)

    id_cream = cv.gid("minecraft:white_terracotta")
    id_lgray = cv.gid("minecraft:light_gray_concrete")
    id_gray = cv.gid("minecraft:gray_concrete")
    id_iron = cv.gid("minecraft:iron_block")
    id_blue = cv.gid("minecraft:blue_concrete")
    id_glass = cv.gid("minecraft:light_blue_stained_glass")
    id_oak = cv.gid("minecraft:oak_planks")
    id_birch = cv.gid("minecraft:birch_planks")
    id_white = cv.gid("minecraft:white_concrete")
    id_sea = cv.gid("minecraft:sea_lantern")

    # Arena floor hardwood court scaled dynamically
    cu = min(20.0, lu * 0.34)
    cv_h = min(11.0, wv * 0.24)
    cv.set_mask_slice(bx0, bz0, inside, y_base, id_lgray)
    court = (np.abs(u) <= cu) & (np.abs(v) <= cv_h) & eroded2
    court_line = court & ((np.abs(np.abs(u) - cu) < 1.1) | (np.abs(np.abs(v) - cv_h) < 1.1) | (np.abs(u) < 0.8))
    cv.set_mask_slice(bx0, bz0, court, y_base, id_oak)
    cv.set_mask_slice(bx0, bz0, court & (np.abs(u) < cu * 0.45), y_base, id_birch)
    cv.set_mask_slice(bx0, bz0, court_line, y_base, id_white)

    # Perimeter walls (height 11) with blue glazed front band & gray metal frames
    for dy in range(1, 12):
        yy = y_base + dy
        if dy in (5, 6, 7, 8):
            cv.set_mask_slice(bx0, bz0, wall, yy, id_glass)
            cv.set_mask_slice(bx0, bz0, wall & (np.mod(np.round(u).astype(np.int32), 6) == 0), yy, id_gray)
        elif dy == 10:
            cv.set_mask_slice(bx0, bz0, wall, yy, id_blue)
        elif dy == 11:
            cv.set_mask_slice(bx0, bz0, wall, yy, id_gray)
        else:
            cv.set_mask_slice(bx0, bz0, wall, yy, id_cream if dy <= 3 else id_lgray)

    # Metallic silver vaulted roof (arch_h = 7.0) with gray ribs every 7 blocks
    half_v = max(8.0, wv / 2.0)
    arch_h = 7.0
    rib_mask = np.mod(np.round(u).astype(np.int32), 7) == 0
    for iz_l in range(h):
        for ix_l in range(w):
            if not inside[iz_l, ix_l]:
                continue
            vn = min(1.0, abs(float(v[iz_l, ix_l])) / half_v)
            ry = y_base + 11 + int(round(arch_h * (1.0 - vn * vn)))
            wx, wz = bx0 + ix_l, bz0 + iz_l
            roof_b = id_gray if rib_mask[iz_l, ix_l] else (id_iron if (ix_l + iz_l) % 2 == 0 else id_lgray)
            cv.set(wx, ry, wz, roof_b)

    # 6-tier concrete & blue bleachers safely inside eroded2
    b_start = cv_h + 2.5
    for tier in range(6):
        vm = eroded2 & (np.abs(v) >= b_start + tier * 1.8) & (np.abs(v) < b_start + (tier + 1) * 1.8) & (np.abs(u) <= cu + 1.0)
        if vm.any():
            for dy in range(1, tier + 2):
                cv.set_mask_slice(bx0, bz0, vm, y_base + dy, id_gray if tier % 2 == 0 else id_blue)

    # Hanging scoreboard (±3x±3 at y_base+11..13)
    cx, cz = int(round(b["obb"]["cx"])), int(round(b["obb"]["cz"]))
    cv.fill(cx, y_base + 14, cz, cx, y_base + 17, cz, "minecraft:iron_bars")
    cv.fill(cx - 3, y_base + 11, cz - 3, cx + 3, y_base + 13, cz + 3, "minecraft:black_concrete")
    cv.fill(cx - 2, y_base + 12, cz - 2, cx + 2, y_base + 12, cz + 2, id_sea)
    for ox in (-10, 0, 10):
        for oz in (-5, 5):
            cv.set(cx + ox, y_base + 13, cz + oz, id_sea)

    ex, ez, face = carve_entrance_opening(cv, b, y_base, width=5, height=4, door_kind="dark_oak_door")
    cv.add_sign(ex, y_base + 5, ez, f"minecraft:oak_wall_sign[facing={face}]", ["FIRAT UNIV.", "COK AMACLI", "SPOR SALONU", ""], color="white", glowing=True)


def build_skybridge(cv: RegionCanvas, sb: dict) -> None:
    """Elevated 1:1 glass corridor connecting main Hospital wings."""
    x1, z1, x2, z2, yf = sb["x1"], sb["z1"], sb["x2"], sb["z2"], sb["y_floor"]
    dist = math.hypot(x2 - x1, z2 - z1)
    steps = int(dist) + 1
    if steps < 2:
        return
    ux, uz = (x2 - x1) / dist, (z2 - z1) / dist
    px, pz = -uz, ux
    for i in range(steps):
        mx = x1 + ux * i
        mz = z1 + uz * i
        if not (cv.x0 - 6 <= mx <= cv.x1 + 6 and cv.z0 - 6 <= mz <= cv.z1 + 6):
            continue
        for lat in range(-2, 3):
            qx, qz = int(round(mx + px * lat)), int(round(mz + pz * lat))
            cv.set(qx, yf, qz, "minecraft:white_concrete")
            cv.set(qx, yf + 4, qz, "minecraft:white_concrete")
            if abs(lat) == 2:
                for dy in range(1, 4):
                    cv.set(qx, yf + dy, qz, "minecraft:cyan_stained_glass")
            else:
                for dy in range(1, 4):
                    cv.set(qx, yf + dy, qz, 0)
        if i % 6 == 0:
            cv.set(int(round(mx)), yf + 3, int(round(mz)), "minecraft:sea_lantern")


def build_entrance_arch(cv: RegionCanvas, arch: dict) -> None:
    """1:1 parabolic white concrete & red/bordo campus entrance arch with compact security booth."""
    ax, ay, az = arch["x"], arch["y"], arch["z"]
    hs = arch["half_span"]
    if not (cv.x0 - hs - 10 <= ax <= cv.x1 + hs + 10 and cv.z0 - hs - 10 <= az <= cv.z1 + hs + 10):
        return
    dx, dz = arch["dir_x"], arch["dir_z"]
    px, pz = -dz, dx
    face = facing_from_vec(dx, dz)

    # Twin tapered white concrete piers
    for side in (-1, 1):
        cx = int(round(ax + px * side * (hs + 2)))
        cz = int(round(az + pz * side * (hs + 2)))
        cv.fill(cx - 1, ay - 2, cz - 1, cx + 1, ay + 6, cz + 1, "minecraft:white_concrete")
        cv.fill(cx - 1, ay + 5, cz - 1, cx + 1, ay + 6, cz + 1, "minecraft:red_nether_bricks")
        # Compact white security booth on one side
        if side == 1:
            bx = int(round(ax + px * side * (hs + 5)))
            bz = int(round(az + pz * side * (hs + 5)))
            cv.fill(bx - 1, ay - 1, bz - 1, bx + 1, ay + 3, bz + 1, "minecraft:white_concrete")
            cv.set(bx, ay + 2, bz, "minecraft:light_blue_stained_glass")
            for fdx, fdz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv.set(bx + fdx, ay + 2, bz + fdz, "minecraft:light_blue_stained_glass")
            cv.fill(bx - 2, ay + 4, bz - 2, bx + 2, ay + 4, bz + 2, "minecraft:white_concrete")
            cv.set(bx, ay + 4, bz, "minecraft:red_concrete")

    # Sweeping parabolic white concrete arch + central red/bordo Fırat sign fascia
    span_lim = hs + 2
    denom = float(hs + 2.5)
    for lat in range(-span_lim, span_lim + 1):
        arch_y = ay + 6 + int(round(4.0 * (1.0 - (lat / denom) ** 2)))
        for dep in (-1, 0, 1):
            bx = int(round(ax + px * lat + dx * dep))
            bz = int(round(az + pz * lat + dz * dep))
            cv.set(bx, arch_y, bz, "minecraft:white_concrete")
            cv.set(bx, arch_y + 1, bz, "minecraft:white_concrete")
            if abs(lat) <= max(3, hs // 2):
                # Central signboard fascia
                cv.set(bx, arch_y - 1, bz, "minecraft:red_nether_bricks")
                if dep != 0:
                    cv.set(bx, arch_y, bz, "minecraft:red_concrete")
            if dep == 0 and abs(lat) % 4 == 0:
                cv.set(bx, arch_y - 1, bz, "minecraft:sea_lantern")

    # Glowing signs on both faces of the parabolic apex
    apex_y = ay + 9
    for s_dir, s_face in ((2, face), (-2, opposite_facing(face))):
        sx = int(round(ax + dx * s_dir))
        sz = int(round(az + dz * s_dir))
        cv.add_sign(
            sx, apex_y, sz,
            f"minecraft:oak_wall_sign[facing={s_face}]",
            ["FIRAT", "UNIVERSITESI", arch["name"][:14], "Hosgeldiniz"],
            color="white", glowing=True,
        )


def build_50th_anniversary_monument(cv: RegionCanvas, scene: dict) -> None:
    """50. Yıl Anıtı (FU_PHOTO_20): tiered white quartz plinth + black pedestal + vertical red crescent & star."""
    mon = scene.get("monument_50")
    if not mon:
        return
    mx, my, mz = int(mon["x"]), int(mon["y"]), int(mon["z"])
    if not (cv.x0 - 8 <= mx <= cv.x1 + 8 and cv.z0 - 8 <= mz <= cv.z1 + 8):
        return
    # Tiered circular smooth_quartz plinth (r=4, then r=3)
    for oz in range(-4, 5):
        for ox in range(-4, 5):
            r2 = ox * ox + oz * oz
            if r2 <= 16:
                cv.set(mx + ox, my, mz + oz, "minecraft:smooth_quartz")
            if r2 <= 9:
                cv.set(mx + ox, my + 1, mz + oz, "minecraft:smooth_quartz")
            if r2 <= 2:
                cv.set(mx + ox, my + 2, mz + oz, "minecraft:black_concrete")
    # Black concrete monument pedestal facing north (-Z) toward Spawn/Meydan
    cv.fill(mx - 1, my + 2, mz - 1, mx + 1, my + 3, mz + 1, "minecraft:black_concrete")
    # Vertical bright red crescent & star sculpture rising along X-axis facing north/south
    crescent = [
        (-2, 4), (-1, 4), (0, 4), (1, 4),
        (-3, 5), (-2, 5),
        (-3, 6),
        (-3, 7),
        (-3, 8), (-2, 8),
        (-2, 9), (-1, 9), (0, 9), (1, 9),
    ]
    for ox, oy in crescent:
        cv.set(mx + ox, my + oy, mz, "minecraft:red_concrete")
    # Star inside crescent mouth
    cv.set(mx + 1, my + 6, mz, "minecraft:red_concrete")
    cv.set(mx + 1, my + 7, mz, "minecraft:red_concrete")
    cv.set(mx + 2, my + 6, mz, "minecraft:gold_block")
    # Subtle ground accent lamps at plinth edges
    for ox, oz in ((-3, -3), (3, -3), (-3, 3), (3, 3)):
        cv.set(mx + ox, my + 1, mz + oz, "minecraft:sea_lantern")
    # Glowing monument plaque facing north (towardSpawn/arrival) and south (toward Rektörlük)
    cv.add_sign(
        mx, my + 2, mz - 2,
        "minecraft:oak_wall_sign[facing=north]",
        ["FIRAT UNIV.", "50. YIL ANITI", "1975 - 2025", ""],
        color="white", glowing=True,
    )
    cv.add_sign(
        mx, my + 2, mz + 2,
        "minecraft:oak_wall_sign[facing=south]",
        ["FIRAT UNIV.", "50. YIL ANITI", "1975 - 2025", ""],
        color="white", glowing=True,
    )


def build_stadium_and_pitches(cv: RegionCanvas, scene: dict) -> None:
    """1:1 stadium grandstand, track/field, floodlights, and real red-and-green basketball/soccer/tennis courts."""
    st = scene.get("stadium")
    if st:
        bx0, bz0, inside = rasterize_polygon_mask(st["poly"], pad=3)
        h, w = inside.shape
        if not (bx0 + w < cv.x0 or bx0 > cv.x1 or bz0 + h < cv.z0 or bz0 > cv.z1):
            y_base = int(st["y_base"])
            u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, st["obb"], [0.0, 1.0])
            field = (np.abs(u) <= lu * 0.34) & (np.abs(v) <= wv * 0.30) & inside
            field_line = field & ((np.abs(np.abs(u) - lu * 0.34) < 1.0) | (np.abs(np.abs(v) - wv * 0.30) < 1.0) | (np.abs(u) < 0.7))
            cv.set_mask_slice(bx0, bz0, inside, y_base, cv.gid("minecraft:terracotta"))
            cv.set_mask_slice(bx0, bz0, field, y_base, cv.gid("minecraft:lime_concrete"))
            cv.set_mask_slice(bx0, bz0, field & (np.mod(np.floor(u / 4.0).astype(np.int32), 2) == 0), y_base, cv.gid("minecraft:green_concrete"))
            cv.set_mask_slice(bx0, bz0, field_line, y_base, cv.gid("minecraft:white_concrete"))
            # Covered 6-tier concrete grandstand along +v side
            for tier in range(6):
                gm = (v >= wv * 0.36 + tier * 1.2) & (v < wv * 0.36 + (tier + 1) * 1.2) & (np.abs(u) <= lu * 0.36)
                for dy in range(1, tier + 2):
                    cv.set_mask_slice(bx0, bz0, gm, y_base + dy, cv.gid("minecraft:light_gray_concrete" if tier % 2 else "minecraft:red_terracotta"))
            roof_m = (v >= wv * 0.35) & (v <= wv * 0.36 + 8.5) & (np.abs(u) <= lu * 0.37)
            cv.set_mask_slice(bx0, bz0, roof_m, y_base + 10, cv.gid("minecraft:white_concrete"))
            # 4 Corner floodlight towers (1:1 h=16)
            for su in (-1, 1):
                for sv in (-1, 1):
                    tx, tz = uv_to_xz(su * lu * 0.42, sv * wv * 0.42, st["obb"]["cx"], st["obb"]["cz"], ca, sa)
                    cv.fill(tx, y_base, tz, tx, y_base + 15, tz, "minecraft:iron_bars")
                    cv.fill(tx - 1, y_base + 15, tz - 1, tx + 1, y_base + 16, tz + 1, "minecraft:sea_lantern")

    for pt in scene.get("pitches", []):
        bx0, bz0, inside = rasterize_polygon_mask(pt["poly"], pad=1)
        h, w = inside.shape
        if bx0 + w < cv.x0 or bx0 > cv.x1 or bz0 + h < cv.z0 or bz0 > cv.z1:
            continue
        y_base = int(pt["y_base"])
        u, v, ca, sa, lu, wv = local_uv_grid(bx0, bz0, h, w, pt["obb"], [0.0, 1.0])
        edge = inside & (~binary_erosion(inside, iterations=1, border_value=0))
        if pt["sport"] == "tennis":
            cv.set_mask_slice(bx0, bz0, edge, y_base, cv.gid("minecraft:white_concrete"))
            cv.set_mask_slice(bx0, bz0, inside & (np.abs(u) < 0.6), y_base + 1, cv.gid("minecraft:iron_bars"))
        elif pt["sport"] == "basketball":
            # Real Fırat red-and-green outdoor courts!
            inner_key = inside & (np.abs(u) <= lu * 0.30) & (np.abs(v) <= wv * 0.32)
            cv.set_mask_slice(bx0, bz0, inside, y_base, cv.gid("minecraft:red_terracotta"))
            cv.set_mask_slice(bx0, bz0, inner_key, y_base, cv.gid("minecraft:green_concrete"))
            cv.set_mask_slice(bx0, bz0, edge, y_base, cv.gid("minecraft:white_concrete"))
            cv.set_mask_slice(bx0, bz0, inside & (np.abs(u) < 0.6), y_base, cv.gid("minecraft:white_concrete"))
            for su in (-1, 1):
                hx, hz = uv_to_xz(su * (lu * 0.44), 0, pt["obb"]["cx"], pt["obb"]["cz"], ca, sa)
                cv.fill(hx, y_base + 1, hz, hx, y_base + 4, hz, "minecraft:iron_bars")
                cv.set(hx, y_base + 4, hz, "minecraft:quartz_block")
        else:
            cv.set_mask_slice(bx0, bz0, edge, y_base + 1, cv.gid("minecraft:iron_bars"))
            cv.set_mask_slice(bx0, bz0, edge, y_base + 2, cv.gid("minecraft:iron_bars"))
            cv.set_mask_slice(bx0, bz0, inside & (np.abs(u) < 0.6), y_base, cv.gid("minecraft:white_concrete"))


def build_solar_farm(cv: RegionCanvas, scene: dict) -> None:
    """1:1 Güneş Enerji Santrali: tilted photovoltaic panel rows on iron struts + perimeter fence."""
    for sf in scene.get("solar_farms", []):
        bx0, bz0, inside = rasterize_polygon_mask(sf["poly"], pad=1)
        h, w = inside.shape
        if bx0 + w < cv.x0 or bx0 > cv.x1 or bz0 + h < cv.z0 or bz0 > cv.z1:
            continue
        y_base = int(sf["y_base"])
        eroded2 = binary_erosion(inside, iterations=2, border_value=0)
        edge = inside & (~binary_erosion(inside, iterations=1, border_value=0))
        cv.set_mask_slice(bx0, bz0, edge, y_base + 1, cv.gid("minecraft:iron_bars"))
        cv.set_mask_slice(bx0, bz0, edge, y_base + 2, cv.gid("minecraft:iron_bars"))
        zz_i, xx_i = np.indices((h, w))
        front_row = eroded2 & (np.mod(zz_i + bz0, 4) == 1) & (np.mod(xx_i + bx0, 8) < 6)
        back_row = eroded2 & (np.mod(zz_i + bz0, 4) == 0) & (np.mod(xx_i + bx0, 8) < 6)
        cv.set_mask_slice(bx0, bz0, front_row, y_base + 1, cv.gid("minecraft:iron_bars"))
        cv.set_mask_slice(bx0, bz0, back_row, y_base + 1, cv.gid("minecraft:iron_bars"))
        cv.set_mask_slice(bx0, bz0, front_row, y_base + 2, cv.gid("minecraft:daylight_detector[inverted=false,power=0]"))
        cv.set_mask_slice(bx0, bz0, back_row, y_base + 2, cv.gid("minecraft:blue_concrete"))
        cv.set_mask_slice(bx0, bz0, back_row, y_base + 3, cv.gid("minecraft:daylight_detector[inverted=false,power=0]"))


def build_kultur_park_decor(cv: RegionCanvas, scene: dict) -> None:
    """1:1 Kültür Park fountain, 4 pergolas (±16, ±15), and timber entrance arch."""
    kp = scene.get("kultur_park_fountain")
    if not kp:
        return
    cx, cy, cz = kp["cx"], kp["y"], kp["cz"]
    if not (cv.x0 - 34 <= cx <= cv.x1 + 34 and cv.z0 - 34 <= cz <= cv.z1 + 34):
        return
    # Ornamental center fountain spire inside the pond
    cv.fill(cx - 2, cy - 1, cz - 2, cx + 2, cy + 1, cz + 2, "minecraft:smooth_quartz")
    cv.fill(cx - 1, cy + 2, cz - 1, cx + 1, cy + 2, cz + 1, "minecraft:quartz_pillar")
    cv.set(cx, cy + 3, cz, "minecraft:sea_lantern")
    cv.set(cx, cy + 4, cz, "minecraft:water")
    # 4 corner wooden pergola gazebos (±16, ±15, size ±2, h=4)
    for ox, oz in ((-16, -15), (16, -15), (-16, 15), (16, 15)):
        gx, gz = cx + ox, cz + oz
        cv.fill(gx - 2, cy, gz - 2, gx + 2, cy, gz + 2, "minecraft:oak_planks")
        for dx, dz in ((-2, -2), (2, -2), (-2, 2), (2, 2)):
            cv.fill(gx + dx, cy + 1, gz + dz, gx + dx, cy + 3, gz + dz, "minecraft:spruce_fence")
        cv.fill(gx - 2, cy + 4, gz - 2, gx + 2, cy + 4, gz + 2, "minecraft:oak_slab[type=bottom]")
        cv.set(gx, cy + 3, gz, "minecraft:lantern[hanging=true]")
    # Timber entrance arch on south side of Kültür Park (toward Rektörlük)
    ax, az = cx, cz + 24
    for ox in (-3, 3):
        cv.fill(ax + ox, cy + 1, az, ax + ox, cy + 4, az, "minecraft:spruce_log")
    cv.fill(ax - 3, cy + 5, az, ax + 3, cy + 5, az, "minecraft:spruce_planks")
    cv.set(ax, cy + 4, az, "minecraft:lantern[hanging=true]")
    cv.add_sign(
        ax, cy + 5, az + 1,
        "minecraft:oak_wall_sign[facing=south]",
        ["FIRAT", "KULTUR PARK", "", ""],
        color="white", glowing=True,
    )


def build_bus_stops_and_lamps(cv: RegionCanvas, scene: dict) -> None:
    for bs in scene.get("bus_stops", []):
        bx, by, bz = bs["x"], bs["y"], bs["z"]
        if not (cv.x0 - 6 <= bx <= cv.x1 + 6 and cv.z0 - 6 <= bz <= cv.z1 + 6):
            continue
        dx, dz = bs["dir_x"], bs["dir_z"]
        px, pz = -dz, dx
        face = facing_from_vec(-px, -pz)
        cv.fill(bx - 1, by, bz - 1, bx + 1, by, bz + 1, "minecraft:polished_andesite")
        for s in (-1, 1):
            sx = int(round(bx + dx * s))
            sz = int(round(bz + dz * s))
            cv.fill(sx, by + 1, sz, sx, by + 3, sz, "minecraft:iron_bars")
            cv.set(sx, by + 1, sz, "minecraft:oak_planks")
        for s in range(-2, 3):
            for dep in (0, 1):
                rx = int(round(bx + dx * s + px * dep))
                rz = int(round(bz + dz * s + pz * dep))
                cv.set(rx, by + 4, rz, "minecraft:smooth_stone_slab[type=bottom]")
        cv.set(bx, by + 3, bz, "minecraft:lantern[hanging=true]")
        nm = bs["name"]
        cv.add_sign(bx, by + 2, bz, f"minecraft:oak_wall_sign[facing={face}]", ["DURAK", nm[:14], nm[14:28], "EBUAS"], color="white", glowing=True)

    for lx, ly, lz in scene.get("lamps", []):
        if not (cv.x0 <= lx <= cv.x1 and cv.z0 <= lz <= cv.z1):
            continue
        cv.fill(lx, ly + 1, lz, lx, ly + 4, lz, "minecraft:cobblestone_wall")
        cv.set(lx, ly + 5, lz, "minecraft:lantern[hanging=false]")


def build_trees(cv: RegionCanvas, scene: dict) -> None:
    """1:1 procedural Elazığ trees (pine/spruce 6..8, cypress 7..10, oak/birch 4..6) with persistent=true leaves!"""
    id_oak_log = cv.gid("minecraft:oak_log")
    id_spruce_log = cv.gid("minecraft:spruce_log")
    id_birch_log = cv.gid("minecraft:birch_log")
    id_oak_leaf = cv.gid("minecraft:oak_leaves[persistent=true]")
    id_spruce_leaf = cv.gid("minecraft:spruce_leaves[persistent=true]")
    id_birch_leaf = cv.gid("minecraft:birch_leaves[persistent=true]")

    for tx, ty, tz, kind, seed in scene.get("trees", []):
        if not (cv.x0 - 4 <= tx <= cv.x1 + 4 and cv.z0 - 4 <= tz <= cv.z1 + 4):
            continue
        if kind == "pine":
            th = 6 + (seed % 3)
            for dy in range(1, th):
                cv.set(tx, ty + dy, tz, id_spruce_log)
            for dy in range(2, th + 2):
                r = 2 if dy < th - 1 else (1 if dy < th + 1 else 0)
                for oz in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        if abs(ox) + abs(oz) <= r + (1 if r == 2 and dy % 2 == 0 else 0):
                            cv.set_if_air(tx + ox, ty + dy, tz + oz, id_spruce_leaf)
        elif kind == "cypress":
            th = 7 + (seed % 4)
            for dy in range(1, th - 1):
                cv.set(tx, ty + dy, tz, id_spruce_log)
            for dy in range(2, th + 1):
                r = 1 if dy < th - 1 else 0
                for oz in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        if abs(ox) + abs(oz) <= 1:
                            cv.set_if_air(tx + ox, ty + dy, tz + oz, id_spruce_leaf)
        else:
            log = id_birch_log if kind == "birch" else id_oak_log
            leaf = id_birch_leaf if kind == "birch" else id_oak_leaf
            th = 4 + (seed % 3)
            for dy in range(1, th):
                cv.set(tx, ty + dy, tz, log)
            for dy in range(th - 1, th + 2):
                r = 2 if dy <= th else 1
                for oz in range(-r, r + 1):
                    for ox in range(-r, r + 1):
                        if abs(ox) * abs(ox) + abs(oz) * abs(oz) <= r * r + 1:
                            cv.set_if_air(tx + ox, ty + dy, tz + oz, leaf)


def build_teleport_hub_and_pedestals(cv: RegionCanvas, scene: dict) -> None:
    """Compact 1:1 quartz & bordo Teleport Pavilion at Spawn + return pedestals at every landmark."""
    hub = scene["teleport_hub"]
    hx, hy, hz = hub["x"], hub["y"], hub["z"]
    teleports = scene["teleports"]

    if cv.x0 - 10 <= hx <= cv.x1 + 10 and cv.z0 - 10 <= hz <= cv.z1 + 10:
        # Compact 11x5 pavilion (hx-5..hx+5, hz-2..hz+2)
        cv.fill(hx - 5, hy - 2, hz - 2, hx + 5, hy, hz + 2, "minecraft:smooth_quartz")
        for cx_p in (hx - 5, hx + 5):
            for cz_p in (hz - 2, hz + 2):
                cv.fill(cx_p, hy + 1, cz_p, cx_p, hy + 4, cz_p, "minecraft:quartz_pillar")
        cv.fill(hx - 5, hy + 5, hz - 2, hx + 5, hy + 5, hz + 2, "minecraft:red_nether_bricks")
        cv.fill(hx - 4, hy + 5, hz - 1, hx + 4, hy + 5, hz + 1, "minecraft:smooth_quartz")
        cv.set(hx, hy + 4, hz, "minecraft:sea_lantern")
        # Clear interior air
        cv.fill(hx - 4, hy + 1, hz - 1, hx + 4, hy + 4, hz + 1, 0)
        # Main header sign facing south (+Z)
        cv.fill(hx - 5, hy + 1, hz - 1, hx + 5, hy + 4, hz - 1, "minecraft:smooth_quartz")
        cv.add_sign(hx, hy + 4, hz, "minecraft:oak_wall_sign[facing=south]", ["FIRAT UNIV.", "HIZLI ISINLANMA", "Dugmeye basin!", ""], color="white", glowing=True)
        # Place 9 destination buttons hx-4..hx+4 + glowing wall signs + command blocks directly behind at hz-2
        for idx, tp in enumerate(teleports):
            bx = hx - 4 + idx
            cv.set(bx, hy + 2, hz, "minecraft:stone_button[face=wall,facing=south,powered=false]")
            cmd = f"/tp @p {tp['x']} {tp['y']} {tp['z']}"
            cv.add_command_block(bx, hy + 2, hz - 2, cmd, facing="north")
            cv.add_sign(bx, hy + 3, hz, "minecraft:oak_wall_sign[facing=south]", [tp["label"][:14], tp["sub"][:14], "", ""], color="white", glowing=True)

    # Return-to-Rektörlük pedestals next to every non-spawn landmark teleport point
    sp = scene["spawn"]
    for tp in teleports[1:]:
        px, py, pz = tp["x"] + 3, tp["y"] - 1, tp["z"]
        if not (cv.x0 - 3 <= px <= cv.x1 + 3 and cv.z0 - 3 <= pz <= cv.z1 + 3):
            continue
        cv.fill(px, py - 2, pz, px, py, pz, "minecraft:smooth_quartz")
        cv.set(px, py + 1, pz, "minecraft:smooth_quartz")
        cv.set(px, py + 2, pz, "minecraft:red_nether_bricks")
        cv.add_command_block(px, py + 1, pz - 1, f"/tp @p {sp['x']} {sp['y']} {sp['z']}", facing="north")
        cv.set(px, py + 1, pz + 1, "minecraft:stone_button[face=wall,facing=south,powered=false]")
        cv.add_sign(px, py + 2, pz + 1, "minecraft:oak_wall_sign[facing=south]", ["MERKEZE DON", "Rektorluk", "Meydani", ""], color="white", glowing=True)


def populate_region(
    cv: RegionCanvas,
    scene: dict,
    heightmap: np.ndarray,
    surface_mask: np.ndarray,
) -> None:
    """Populate one 512x512 region deterministically from global coordinates."""
    paint_terrain_and_surfaces(cv, heightmap, surface_mask, scene["bounds"])

    # Order: courtyard first, then buildings, then skybridges, arches, 50th monument, stadium/pitches, solar, park decor, bus stops/lamps, trees, hub
    buildings = scene["buildings"]
    reg_margin = 30
    for pass_idx in (0, 1):
        for b in buildings:
            is_ct = b["archetype"] == "hero_mosque_courtyard"
            if (pass_idx == 0 and not is_ct) or (pass_idx == 1 and is_ct):
                continue
            pts = b["poly"]
            xs = [p[0] for p in pts]
            zs = [p[1] for p in pts]
            if max(xs) + reg_margin < cv.x0 or min(xs) - reg_margin > cv.x1:
                continue
            if max(zs) + reg_margin < cv.z0 or min(zs) - reg_margin > cv.z1:
                continue
            arch = b["archetype"]
            if arch == "hero_mosque_courtyard":
                build_hero_mosque_courtyard(cv, b)
            elif arch == "hero_mosque":
                build_hero_mosque(cv, b)
            elif arch == "hero_library":
                build_hero_library(cv, b)
            elif arch == "hero_akm":
                build_hero_akm(cv, b)
            elif arch in ("hero_hospital_main", "hero_hospital_wing"):
                build_hero_hospital(cv, b)
            elif arch == "hero_sports_hall":
                build_hero_sports_hall(cv, b)
            else:
                build_standard_building(cv, b)

    for sb in scene.get("skybridges", []):
        build_skybridge(cv, sb)
    for arch in scene.get("arches", []):
        build_entrance_arch(cv, arch)
    build_50th_anniversary_monument(cv, scene)
    build_stadium_and_pitches(cv, scene)
    build_solar_farm(cv, scene)
    build_kultur_park_decor(cv, scene)
    build_bus_stops_and_lamps(cv, scene)
    build_trees(cv, scene)
    build_teleport_hub_and_pedestals(cv, scene)
