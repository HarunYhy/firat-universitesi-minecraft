#!/usr/bin/env python3
"""Build unified scene graph, leveled topography heightmap, surface masks, and landmark registry."""

import json
import math
import os
import random
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, MultiPoint, Point, Polygon, shape
from shapely.ops import nearest_points, unary_union

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Projection constants (1 real meter = 1 Minecraft block, 1:1 real scale)
LAT0 = 38.6785
LON0 = 39.1906
SCALE = 1.0
METERS_PER_DEG_LAT = 111320.0
METERS_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))

# Chunk-aligned world bounds (3200 x 1696 blocks = 200 x 106 chunks, regions rx=-4..3, rz=-2..1)
X_MIN, X_MAX = -1600, 1599
Z_MIN, Z_MAX = -848, 847
W = X_MAX - X_MIN + 1  # 3200
D = Z_MAX - Z_MIN + 1  # 1696

# Surface mask IDs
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


def ll_to_xz(lat: float, lon: float) -> Tuple[float, float]:
    x = (lon - LON0) * METERS_PER_DEG_LON * SCALE
    z = -(lat - LAT0) * METERS_PER_DEG_LAT * SCALE
    return (x, z)


def xz_to_ll(x: float, z: float) -> Tuple[float, float]:
    lon = LON0 + x / (METERS_PER_DEG_LON * SCALE)
    lat = LAT0 - z / (METERS_PER_DEG_LAT * SCALE)
    return (lat, lon)


def xz_to_px(x: float, z: float) -> Tuple[float, float]:
    return (x - X_MIN, z - Z_MIN)


def poly_from_coords_ll(coords_ll: List[Tuple[float, float]]) -> Optional[Polygon]:
    if len(coords_ll) < 3:
        return None
    pts = [ll_to_xz(lat, lon) for lat, lon in coords_ll]
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    if isinstance(p, Polygon) and p.area > 1.0:
        return p
    if hasattr(p, "geoms"):
        polys = [g for g in p.geoms if isinstance(g, Polygon)]
        if polys:
            return max(polys, key=lambda g: g.area)
    return None


def compute_obb(poly: Polygon) -> dict:
    """Compute oriented bounding box (center, length along u, width along v, unit angle)."""
    mrr = poly.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    if len(coords) < 4:
        cx, cz = poly.centroid.x, poly.centroid.y
        return {"cx": cx, "cz": cz, "lu": 10.0, "wv": 10.0, "angle": 0.0}
    edges = []
    for i in range(4):
        x1, z1 = coords[i]
        x2, z2 = coords[i + 1]
        dx, dz = x2 - x1, z2 - z1
        L = math.hypot(dx, dz)
        edges.append((L, dx, dz))
    # Pick longest edge as U axis
    longest = max(edges, key=lambda e: e[0])
    shortest = min(edges, key=lambda e: e[0])
    lu = max(4.0, longest[0])
    wv = max(4.0, shortest[0])
    angle = math.atan2(longest[2], longest[1])
    # Normalize angle to [-pi/2, pi/2)
    if angle >= math.pi / 2:
        angle -= math.pi
    elif angle < -math.pi / 2:
        angle += math.pi
    c = mrr.centroid
    return {
        "cx": round(float(c.x), 2),
        "cz": round(float(c.y), 2),
        "lu": round(float(lu), 2),
        "wv": round(float(wv), 2),
        "angle": round(float(angle), 5),
    }


def poly_to_json(poly: Polygon) -> List[List[float]]:
    pts = list(poly.exterior.coords)[:-1]
    return [[round(float(x), 2), round(float(z), 2)] for x, z in pts]


def raster_poly(draw: ImageDraw.ImageDraw, poly: Polygon, val: int) -> None:
    if poly.is_empty:
        return
    if hasattr(poly, "geoms"):
        for g in poly.geoms:
            if isinstance(g, Polygon):
                raster_poly(draw, g, val)
        return
    pts = [xz_to_px(x, z) for x, z in poly.exterior.coords]
    if len(pts) >= 3:
        draw.polygon(pts, fill=int(val))


def raster_line(draw: ImageDraw.ImageDraw, coords_xz: List[Tuple[float, float]], width: int, val: int) -> None:
    pts = [xz_to_px(x, z) for x, z in coords_xz]
    if len(pts) >= 2:
        draw.line(pts, fill=int(val), width=max(1, int(width)), joint="curve")


def draw_dashed_line(draw: ImageDraw.ImageDraw, ls: LineString, val: int, dash: float = 5.0, gap: float = 5.0) -> None:
    total = ls.length
    pos = 4.0
    while pos + dash < total - 2.0:
        p1 = ls.interpolate(pos)
        p2 = ls.interpolate(pos + dash)
        draw.line([xz_to_px(p1.x, p1.y), xz_to_px(p2.x, p2.y)], fill=int(val), width=1)
        pos += dash + gap


def draw_crosswalk(draw: ImageDraw.ImageDraw, cx: float, cz: float, dx: float, dz: float, half_w: int, val: int) -> None:
    L = math.hypot(dx, dz)
    if L < 1e-6:
        return
    ux, uz = dx / L, dz / L
    px, pz = -uz, ux
    for offset in range(-half_w + 1, half_w, 2):
        sx = cx + px * offset - ux * 2.0
        sz = cz + pz * offset - uz * 2.0
        ex = cx + px * offset + ux * 2.0
        ez = cz + pz * offset + uz * 2.0
        draw.line([xz_to_px(sx, sz), xz_to_px(ex, ez)], fill=int(val), width=1)


def find_nearest_road_pt(pt: Tuple[float, float], road_lines: List[LineString]) -> Tuple[float, float, float, float, float]:
    """Return (dist, rx, rz, dir_x, dir_z) for nearest point on any road."""
    p = Point(pt)
    best = (1e9, pt[0], pt[1], 1.0, 0.0)
    for ls in road_lines:
        d = ls.distance(p)
        if d < best[0]:
            proj_d = ls.project(p)
            np_pt = ls.interpolate(proj_d)
            p_a = ls.interpolate(max(0.0, proj_d - 3.0))
            p_b = ls.interpolate(min(ls.length, proj_d + 3.0))
            dx, dz = p_b.x - p_a.x, p_b.y - p_a.y
            norm = math.hypot(dx, dz) or 1.0
            best = (d, np_pt.x, np_pt.y, dx / norm, dz / norm)
    return best


def _ll_to_wm_px(lat: float, lon: float, z: int, x0_tile: int, y0_tile: int) -> Tuple[float, float]:
    n = 2 ** z
    gx = (lon + 180.0) / 360.0 * n * 256.0
    lr = math.radians(lat)
    gy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n * 256.0
    return (gx - x0_tile * 256.0, gy - y0_tile * 256.0)


def _sample_roof_rgb(poly: Polygon, sat_arr: np.ndarray, sat_meta: dict) -> List[int]:
    """Sample median roof RGB from ESRI z=16 excluding shadow & green foliage pixels."""
    sh, sw, _ = sat_arr.shape
    z = int(sat_meta["z"])
    x0_t = int(sat_meta["x0"])
    y0_t = int(sat_meta["y0"])
    pts_px = [_ll_to_wm_px(*xz_to_ll(x, z_mc), z, x0_t, y0_t) for x, z_mc in poly.exterior.coords]
    xs = [p[0] for p in pts_px]
    ys = [p[1] for p in pts_px]
    bx0 = max(0, int(math.floor(min(xs))))
    bx1 = min(sw - 1, int(math.ceil(max(xs))))
    by0 = max(0, int(math.floor(min(ys))))
    by1 = min(sh - 1, int(math.ceil(max(ys))))
    pixels = None
    if bx1 > bx0 and by1 > by0:
        im_m = Image.new("L", (bx1 - bx0 + 1, by1 - by0 + 1), 0)
        ImageDraw.Draw(im_m).polygon([(p[0] - bx0, p[1] - by0) for p in pts_px], fill=255)
        mask = np.asarray(im_m, dtype=np.uint8) > 0
        if mask.any():
            pixels = sat_arr[by0 : by1 + 1, bx0 : bx1 + 1][mask]
    if pixels is None or pixels.shape[0] < 4:
        cx_ll, cz_ll = xz_to_ll(poly.centroid.x, poly.centroid.y)
        px, py = _ll_to_wm_px(cx_ll, cz_ll, z, x0_t, y0_t)
        px_i = max(0, min(sw - 1, int(round(px))))
        py_i = max(0, min(sh - 1, int(round(py))))
        pixels = sat_arr[max(0, py_i - 2) : min(sh, py_i + 3), max(0, px_i - 2) : min(sw, px_i + 3)].reshape(-1, 3)
    if pixels.size == 0:
        return [168, 160, 152]
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    mean_br = (r + g + b) / 3.0
    valid = (g <= r + 8.0) & (mean_br >= 62.0)
    use = pixels[valid] if int(valid.sum()) >= 3 else pixels
    med = np.median(use, axis=0)
    return [int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2])))]


def _classify_satellite_roof(rgb: List[int], arch: str) -> Tuple[str, str, str, str]:
    """Return (roof, roof_edge, wall_hint, roof_style) from median satellite RGB."""
    r, g, b = rgb
    mean_v = (r + g + b) / 3.0
    candidates = [
        ("minecraft:bricks", "minecraft:red_terracotta", "minecraft:smooth_sandstone", "hipped", (156, 84, 66)),
        ("minecraft:red_terracotta", "minecraft:bricks", "minecraft:smooth_sandstone", "hipped", (142, 62, 48)),
        ("minecraft:terracotta", "minecraft:red_terracotta", "minecraft:white_terracotta", "hipped", (158, 98, 72)),
        ("minecraft:brown_terracotta", "minecraft:mud_bricks", "minecraft:white_terracotta", "hipped", (110, 82, 66)),
        ("minecraft:mud_bricks", "minecraft:brown_terracotta", "minecraft:white_terracotta", "hipped", (134, 102, 78)),
        ("minecraft:white_concrete", "minecraft:light_gray_concrete", "minecraft:white_concrete", "flat", (222, 224, 226)),
        ("minecraft:light_gray_concrete", "minecraft:smooth_stone", "minecraft:white_terracotta", "hipped" if arch in ("residential_lojman", "academic_muhendislik", "academic_rektorluk") else "flat", (168, 170, 172)),
        ("minecraft:gray_concrete", "minecraft:deepslate_tiles", "minecraft:light_gray_concrete", "flat", (96, 100, 104)),
        ("minecraft:deepslate_tiles", "minecraft:gray_concrete", "minecraft:light_gray_concrete", "flat", (64, 66, 72)),
        ("minecraft:light_blue_terracotta", "minecraft:cyan_terracotta", "minecraft:white_concrete", "hipped", (112, 128, 152)),
        ("minecraft:cyan_terracotta", "minecraft:gray_concrete", "minecraft:light_gray_concrete", "hipped", (88, 98, 104)),
    ]
    # Explicit perceptual overrides for unmistakable color families
    if (r - g) > 16 and (r - b) > 20:
        pool = candidates[:3]
    elif r > g > b and r < 165 and (r - b) > 12:
        pool = candidates[3:5]
    elif min(r, g, b) > 192:
        pool = [candidates[5]]
    elif (b - r) > 10:
        pool = candidates[9:11]
    elif mean_v < 145:
        pool = candidates[7:9]
    else:
        pool = candidates[6:7]
    best = min(pool, key=lambda c: 2 * (r - c[4][0]) ** 2 + 4 * (g - c[4][1]) ** 2 + 3 * (b - c[4][2]) ** 2)
    return best[0], best[1], best[2], best[3]


def assign_building_materials(accepted: List[dict]) -> dict:
    """Assign color-accurate Minecraft 1.20.4 block palettes using v3 profiles + ESRI z=16 satellite RGB."""
    sat_path = os.path.join(BASE_DIR, "reference_data", "satellite", "firat_campus_esri_z16.png")
    sat_meta_path = os.path.join(BASE_DIR, "reference_data", "satellite", "firat_campus_esri_z16.json")
    sat_arr = None
    sat_meta = None
    if os.path.exists(sat_path) and os.path.exists(sat_meta_path):
        sat_arr = np.asarray(Image.open(sat_path).convert("RGB"), dtype=np.float32)
        with open(sat_meta_path, "r", encoding="utf-8") as sf:
            sat_meta = json.load(sf)

    def mk(wall, trim, pilaster, glass, roof, roof_edge, floor, roof_style, accent=None, found="minecraft:stone_bricks"):
        return {
            "foundation": found,
            "wall": wall,
            "trim": trim,
            "pilaster": pilaster,
            "glass": glass,
            "roof": roof,
            "roof_edge": roof_edge,
            "floor": floor,
            "accent": accent or trim,
            "roof_style": roof_style,
            "color_source": "verified_profile",
        }

    # Priority 1: Full verified photo/video/profile palettes (keyed by stable building ID)
    exact_mats: Dict[str, dict] = {
        "ms_494": mk("minecraft:smooth_sandstone", "minecraft:smooth_quartz", "minecraft:quartz_pillar",
                     "minecraft:cyan_stained_glass", "minecraft:red_terracotta", "minecraft:bricks",
                     "minecraft:polished_diorite", "hipped", accent="minecraft:red_nether_bricks"),
        "ms_1437": mk("minecraft:white_concrete", "minecraft:light_gray_concrete", "minecraft:smooth_quartz",
                      "minecraft:gray_stained_glass", "minecraft:light_gray_concrete", "minecraft:smooth_stone",
                      "minecraft:polished_diorite", "flat"),
        "osm_1353144286": mk("minecraft:white_concrete", "minecraft:red_concrete", "minecraft:stripped_acacia_log[axis=y]",
                             "minecraft:gray_stained_glass", "minecraft:white_concrete", "minecraft:smooth_quartz",
                             "minecraft:smooth_quartz", "flat", accent="minecraft:red_concrete"),
        "osm_397467731": mk("minecraft:white_concrete", "minecraft:calcite", "minecraft:quartz_pillar",
                            "minecraft:light_blue_stained_glass", "minecraft:light_blue_concrete", "minecraft:white_concrete",
                            "minecraft:polished_diorite", "dome", accent="minecraft:light_blue_concrete"),
        "osm_1353144274": mk("minecraft:white_concrete", "minecraft:calcite", "minecraft:quartz_pillar",
                             "minecraft:light_blue_stained_glass", "minecraft:light_blue_concrete", "minecraft:white_concrete",
                             "minecraft:polished_diorite", "dome", accent="minecraft:light_blue_concrete"),
        "osm_1133586389": mk("minecraft:white_concrete", "minecraft:smooth_quartz", "minecraft:light_gray_concrete",
                             "minecraft:blue_stained_glass", "minecraft:white_concrete", "minecraft:light_gray_concrete",
                             "minecraft:polished_diorite", "flat", accent="minecraft:red_terracotta"),
        "ms_954": mk("minecraft:green_terracotta", "minecraft:red_concrete", "minecraft:smooth_sandstone",
                     "minecraft:gray_stained_glass", "minecraft:light_gray_concrete", "minecraft:white_concrete",
                     "minecraft:polished_diorite", "flat", accent="minecraft:red_concrete"),
        "osm_1396716478": mk("minecraft:white_concrete", "minecraft:smooth_quartz", "minecraft:light_gray_concrete",
                             "minecraft:light_blue_stained_glass", "minecraft:red_terracotta", "minecraft:bricks",
                             "minecraft:polished_diorite", "hipped"),
        "ms_537": mk("minecraft:smooth_sandstone", "minecraft:red_nether_bricks", "minecraft:cut_sandstone",
                     "minecraft:gray_stained_glass", "minecraft:red_terracotta", "minecraft:bricks",
                     "minecraft:polished_diorite", "hipped"),
        "osm_627563231": mk("minecraft:light_gray_concrete", "minecraft:gray_concrete", "minecraft:white_terracotta",
                            "minecraft:light_blue_stained_glass", "minecraft:light_gray_concrete", "minecraft:gray_concrete",
                            "minecraft:oak_planks", "vaulted", accent="minecraft:blue_concrete"),
        "ms_1261": mk("minecraft:smooth_sandstone", "minecraft:red_nether_bricks", "minecraft:smooth_quartz",
                      "minecraft:cyan_stained_glass", "minecraft:light_gray_concrete", "minecraft:smooth_quartz",
                      "minecraft:polished_diorite", "flat", accent="minecraft:blue_wool"),
        "ms_1523": mk("minecraft:green_terracotta", "minecraft:white_concrete", "minecraft:white_concrete",
                      "minecraft:gray_stained_glass", "minecraft:bricks", "minecraft:red_terracotta",
                      "minecraft:oak_planks", "hipped"),
        "ms_286": mk("minecraft:white_terracotta", "minecraft:gray_concrete", "minecraft:white_concrete",
                     "minecraft:cyan_stained_glass", "minecraft:light_gray_concrete", "minecraft:gray_concrete",
                     "minecraft:polished_diorite", "flat"),
    }
    for bid in ("osm_574818160", "osm_574818162"):
        exact_mats[bid] = mk("minecraft:green_terracotta", "minecraft:white_concrete", "minecraft:smooth_sandstone",
                             "minecraft:gray_stained_glass", "minecraft:bricks", "minecraft:red_terracotta",
                             "minecraft:polished_andesite", "hipped", accent="minecraft:red_nether_bricks")
    for bid in ("ms_1508", "ms_434", "ms_538", "ms_692"):
        exact_mats[bid] = mk("minecraft:white_terracotta", "minecraft:green_terracotta", "minecraft:smooth_sandstone",
                             "minecraft:gray_stained_glass", "minecraft:white_concrete", "minecraft:light_gray_concrete",
                             "minecraft:smooth_quartz", "flat", accent="minecraft:terracotta")
    for bid in ("ms_103", "ms_334", "osm_1396716479"):
        exact_mats[bid] = mk("minecraft:white_concrete", "minecraft:light_gray_concrete", "minecraft:smooth_quartz",
                             "minecraft:light_blue_stained_glass", "minecraft:light_gray_concrete", "minecraft:white_concrete",
                             "minecraft:smooth_quartz", "flat")
    for bid in ("ms_155", "ms_439"):
        exact_mats[bid] = mk("minecraft:smooth_sandstone", "minecraft:white_terracotta", "minecraft:light_gray_concrete",
                             "minecraft:gray_stained_glass", "minecraft:light_gray_terracotta", "minecraft:stone_bricks",
                             "minecraft:polished_andesite", "hipped")
    for bid in ("osm_574057185", "osm_574057186", "osm_574057187", "ms_412"):
        exact_mats[bid] = mk("minecraft:smooth_sandstone", "minecraft:white_concrete", "minecraft:white_terracotta",
                             "minecraft:cyan_stained_glass", "minecraft:white_concrete", "minecraft:light_gray_concrete",
                             "minecraft:birch_planks", "flat")
    for bid in ("ms_719", "ms_760", "ms_220", "ms_1492", "ms_121", "ms_584", "ms_471"):
        exact_mats[bid] = mk("minecraft:white_terracotta", "minecraft:red_nether_bricks", "minecraft:white_concrete",
                             "minecraft:light_blue_stained_glass", "minecraft:red_terracotta", "minecraft:bricks",
                             "minecraft:birch_planks", "hipped")
    for bid in ("ms_932", "ms_1260"):
        exact_mats[bid] = mk("minecraft:white_concrete", "minecraft:light_gray_concrete", "minecraft:smooth_quartz",
                             "minecraft:light_blue_stained_glass", "minecraft:white_concrete", "minecraft:light_gray_concrete",
                             "minecraft:polished_diorite", "flat")
    for bid in ("ms_160", "ms_242", "ms_1320", "ms_341", "ms_585", "ms_690", "ms_1211", "ms_755", "ms_1475", "ms_108", "ms_1252"):
        exact_mats[bid] = mk("minecraft:smooth_sandstone", "minecraft:white_terracotta", "minecraft:white_concrete",
                             "minecraft:light_blue_stained_glass", "minecraft:bricks", "minecraft:red_terracotta",
                             "minecraft:oak_planks", "hipped", accent="minecraft:red_nether_bricks")
    for bid in ("ms_34", "ms_1506", "ms_464", "ms_530", "ms_910"):
        exact_mats[bid] = mk("minecraft:smooth_sandstone", "minecraft:cut_sandstone", "minecraft:white_concrete",
                             "minecraft:gray_stained_glass", "minecraft:terracotta", "minecraft:brown_terracotta",
                             "minecraft:polished_andesite", "hipped")
    for bid in ("ms_641", "ms_12", "ms_661", "ms_123"):
        exact_mats[bid] = mk("minecraft:white_terracotta", "minecraft:yellow_terracotta", "minecraft:white_concrete",
                             "minecraft:light_blue_stained_glass", "minecraft:orange_terracotta", "minecraft:terracotta",
                             "minecraft:birch_planks", "hipped")
    for bid in ("ms_297", "osm_775607805", "osm_1396845103"):
        exact_mats[bid] = mk("minecraft:white_concrete", "minecraft:cyan_concrete", "minecraft:gray_concrete",
                             "minecraft:cyan_stained_glass", "minecraft:gray_concrete", "minecraft:deepslate_tiles",
                             "minecraft:polished_deepslate", "flat", found="minecraft:deepslate_bricks")
    for bid in ("ms_734", "ms_746"):
        exact_mats[bid] = mk("minecraft:smooth_sandstone", "minecraft:cut_sandstone", "minecraft:end_stone_bricks",
                             "minecraft:tinted_glass", "minecraft:terracotta", "minecraft:red_terracotta",
                             "minecraft:polished_diorite", "hipped")
    for bid in ("osm_574818161", "osm_1353144287"):
        exact_mats[bid] = mk("minecraft:white_concrete", "minecraft:light_blue_terracotta", "minecraft:light_gray_concrete",
                             "minecraft:light_blue_stained_glass", "minecraft:light_gray_concrete", "minecraft:white_concrete",
                             "minecraft:polished_andesite", "hipped")
    for bid in ("osm_1396716480", "ms_1480", "osm_1396716482", "ms_1198", "ms_1177"):
        exact_mats[bid] = mk("minecraft:white_terracotta", "minecraft:light_gray_concrete", "minecraft:white_concrete",
                             "minecraft:gray_stained_glass", "minecraft:light_gray_concrete", "minecraft:stone_bricks",
                             "minecraft:polished_andesite", "hipped")

    # Profiled buildings whose walls come from profile and roofs come from ESRI z=16 sampling
    profile_wall_only: Dict[str, dict] = {
        "ms_1226": {"wall": "minecraft:white_terracotta", "trim": "minecraft:smooth_quartz", "pilaster": "minecraft:white_concrete", "glass": "minecraft:light_blue_stained_glass", "floor": "minecraft:polished_diorite"},
        "ms_404": {"wall": "minecraft:white_terracotta", "trim": "minecraft:light_gray_concrete", "pilaster": "minecraft:white_concrete", "glass": "minecraft:gray_stained_glass", "floor": "minecraft:polished_andesite"},
        "ms_600": {"wall": "minecraft:white_terracotta", "trim": "minecraft:light_gray_concrete", "pilaster": "minecraft:white_concrete", "glass": "minecraft:gray_stained_glass", "floor": "minecraft:polished_andesite"},
        "osm_627563227": {"wall": "minecraft:smooth_sandstone", "trim": "minecraft:white_terracotta", "pilaster": "minecraft:white_concrete", "glass": "minecraft:gray_stained_glass", "floor": "minecraft:polished_andesite"},
        "ms_1485": {"wall": "minecraft:smooth_sandstone", "trim": "minecraft:white_concrete", "pilaster": "minecraft:white_terracotta", "glass": "minecraft:light_blue_stained_glass", "floor": "minecraft:birch_planks"},
    }
    for bid in ("ms_196", "ms_551", "ms_188", "ms_490", "osm_627563229"):
        profile_wall_only[bid] = {"wall": "minecraft:white_terracotta", "trim": "minecraft:light_gray_concrete", "pilaster": "minecraft:white_concrete", "glass": "minecraft:gray_stained_glass", "floor": "minecraft:polished_andesite"}
    for bid in ("osm_1353144277", "osm_1353144278", "osm_1353144279", "osm_1353144280", "osm_1353144281", "osm_1353144282", "osm_1353144283",
                "ms_154", "ms_738", "ms_1166", "ms_422", "ms_550", "ms_778"):
        profile_wall_only[bid] = {"wall": "minecraft:smooth_sandstone", "trim": "minecraft:white_terracotta", "pilaster": "minecraft:white_concrete", "glass": "minecraft:glass_pane", "floor": "minecraft:birch_planks"}
    for bid in ("osm_1353144284", "osm_1396716495", "osm_1396716496"):
        profile_wall_only[bid] = {"wall": "minecraft:white_terracotta", "trim": "minecraft:yellow_terracotta", "pilaster": "minecraft:white_concrete", "glass": "minecraft:light_blue_stained_glass", "floor": "minecraft:birch_planks"}

    defaults_by_arch = {
        "hero_teknokent": ("minecraft:deepslate_bricks", "minecraft:white_concrete", "minecraft:cyan_concrete", "minecraft:gray_concrete", "minecraft:cyan_stained_glass", "minecraft:polished_deepslate"),
        "academic_muhendislik": ("minecraft:stone_bricks", "minecraft:smooth_sandstone", "minecraft:white_terracotta", "minecraft:white_concrete", "minecraft:light_blue_stained_glass", "minecraft:oak_planks"),
        "academic_rektorluk": ("minecraft:stone_bricks", "minecraft:white_terracotta", "minecraft:light_gray_concrete", "minecraft:white_concrete", "minecraft:light_blue_stained_glass", "minecraft:polished_andesite"),
        "workshop_lab": ("minecraft:stone_bricks", "minecraft:light_gray_concrete", "minecraft:gray_concrete", "minecraft:gray_concrete", "minecraft:glass", "minecraft:polished_andesite"),
        "residential_lojman": ("minecraft:stone_bricks", "minecraft:white_terracotta", "minecraft:smooth_sandstone", "minecraft:white_concrete", "minecraft:glass_pane", "minecraft:birch_planks"),
        "utility_small": ("minecraft:cobblestone", "minecraft:light_gray_concrete", "minecraft:gray_concrete", "minecraft:stone_bricks", "minecraft:glass", "minecraft:polished_andesite"),
    }

    counts = Counter()
    for b in accepted:
        bid = b["id"]
        arch = b["archetype"]
        if bid in exact_mats:
            mat = dict(exact_mats[bid])
            if sat_arr is not None:
                mat["sampled_roof_rgb"] = _sample_roof_rgb(b["poly"], sat_arr, sat_meta)
            b["materials"] = mat
            counts["verified_profile"] += 1
            continue

        rgb = _sample_roof_rgb(b["poly"], sat_arr, sat_meta) if sat_arr is not None else [168, 160, 152]
        roof, roof_edge, wall_hint, roof_style = _classify_satellite_roof(rgb, arch)
        if bid in profile_wall_only:
            pw = profile_wall_only[bid]
            b["materials"] = {
                "foundation": "minecraft:stone_bricks",
                "wall": pw["wall"],
                "trim": pw["trim"],
                "pilaster": pw["pilaster"],
                "glass": pw["glass"],
                "roof": roof,
                "roof_edge": roof_edge,
                "floor": pw["floor"],
                "accent": pw["trim"],
                "roof_style": roof_style,
                "color_source": "verified_profile+satellite_roof",
                "sampled_roof_rgb": rgb,
            }
            counts["verified_profile+satellite_roof"] += 1
        else:
            fd, w0, tr, pil, gl, fl = defaults_by_arch.get(arch, defaults_by_arch["academic_rektorluk"])
            wall = wall_hint if arch in ("academic_muhendislik", "academic_rektorluk", "residential_lojman") else w0
            b["materials"] = {
                "foundation": fd,
                "wall": wall,
                "trim": tr,
                "pilaster": pil,
                "glass": gl,
                "roof": roof,
                "roof_edge": roof_edge,
                "floor": fl,
                "accent": tr,
                "roof_style": "flat" if arch in ("workshop_lab", "hero_teknokent") else roof_style,
                "color_source": "satellite_esri_z16",
                "sampled_roof_rgb": rgb,
            }
            counts["satellite_esri_z16"] += 1
    return dict(counts)


def main() -> None:
    print("Loading GIS data...")
    with open(os.path.join(DATA_DIR, "osm_firat.json"), "r", encoding="utf-8") as f:
        osm = json.load(f)
    with open(os.path.join(DATA_DIR, "ms_buildings.json"), "r", encoding="utf-8") as f:
        ms_feats = json.load(f)
    with open(os.path.join(DATA_DIR, "elevation_grid.json"), "r", encoding="utf-8") as f:
        dem = json.load(f)

    nodes = {e["id"]: (e["lat"], e["lon"]) for e in osm["elements"] if e["type"] == "node"}
    node_tags = [e for e in osm["elements"] if e["type"] == "node" and "tags" in e]
    ways = [e for e in osm["elements"] if e["type"] == "way"]

    # Campus polygon W438269427
    campus_way = next(w for w in ways if w["id"] == 438269427)
    campus_poly = poly_from_coords_ll([nodes[n] for n in campus_way["nodes"] if n in nodes])
    assert campus_poly is not None

    # Extended campus inclusion region (captures Teknokent west edge & Hospital east edge cleanly)
    teknokent_box = Polygon([
        ll_to_xz(38.6808, 39.1736), ll_to_xz(38.6808, 39.1795),
        ll_to_xz(38.6836, 39.1795), ll_to_xz(38.6836, 39.1736),
    ])
    hospital_box = Polygon([
        ll_to_xz(38.6772, 39.2035), ll_to_xz(38.6772, 39.2078),
        ll_to_xz(38.6832, 39.2078), ll_to_xz(38.6832, 39.2035),
    ])
    campus_include = unary_union([campus_poly.buffer(20.0), teknokent_box, hospital_box])
    world_box = Polygon([(X_MIN + 40, Z_MIN + 40), (X_MAX - 40, Z_MIN + 40), (X_MAX - 40, Z_MAX - 40), (X_MIN + 40, Z_MAX - 40)])

    # Extract special OSM ways (parks, pitches, stadium, solar, parking, hospital boundary)
    parks: List[dict] = []
    pitches: List[dict] = []
    parking_lots: List[dict] = []
    solar_polys: List[Polygon] = []
    stadium_poly: Optional[Polygon] = None
    hospital_boundary: Optional[Polygon] = None
    roads_primary: List[Tuple[LineString, str]] = []
    roads_internal: List[Tuple[LineString, int, str]] = []
    footpaths: List[LineString] = []
    forest_polys: List[Polygon] = []

    for w in ways:
        t = w.get("tags", {})
        wid = w["id"]
        coords_ll = [nodes[n] for n in w["nodes"] if n in nodes]
        if len(coords_ll) < 2:
            continue

        if wid == 438276345:
            hospital_boundary = poly_from_coords_ll(coords_ll)
            continue

        if wid == 973495893 or t.get("power") == "generator":
            p = poly_from_coords_ll(coords_ll)
            if p and p.intersects(campus_include):
                solar_polys.append(p)
            continue

        if t.get("leisure") == "stadium":
            p = poly_from_coords_ll(coords_ll)
            if p and p.intersects(campus_include):
                stadium_poly = p
            continue

        if t.get("leisure") == "pitch":
            p = poly_from_coords_ll(coords_ll)
            if p and p.intersects(campus_include) and p.intersects(world_box):
                pitches.append({"id": wid, "sport": t.get("sport", "soccer"), "poly": p})
            continue

        if t.get("leisure") == "park":
            p = poly_from_coords_ll(coords_ll)
            if p and p.intersects(campus_include) and p.intersects(world_box):
                parks.append({"id": wid, "name": t.get("name", ""), "poly": p})
            continue

        if t.get("landuse") == "forest" or t.get("natural") == "wood":
            p = poly_from_coords_ll(coords_ll)
            if p and p.intersects(world_box):
                forest_polys.append(p)
            continue

        if t.get("amenity") == "parking":
            p = poly_from_coords_ll(coords_ll)
            if p and p.intersects(campus_include) and p.intersects(world_box):
                parking_lots.append({"id": wid, "poly": p})
            continue

        hw = t.get("highway")
        if hw:
            pts_xz = [ll_to_xz(la, lo) for la, lo in coords_ll]
            ls = LineString(pts_xz)
            if not ls.intersects(world_box):
                continue
            ls_clip = ls.intersection(world_box)
            geoms = list(ls_clip.geoms) if hasattr(ls_clip, "geoms") else [ls_clip]
            for g in geoms:
                if not isinstance(g, LineString) or g.length < 2.0:
                    continue
                if hw in ("trunk", "primary", "secondary", "trunk_link", "primary_link", "secondary_link"):
                    roads_primary.append((g, t.get("name", "")))
                elif hw in ("tertiary", "unclassified", "residential"):
                    roads_internal.append((g, 7, t.get("name", "")))
                elif hw in ("service", "track"):
                    roads_internal.append((g, 5, t.get("name", "")))
                elif hw in ("footway", "pedestrian", "path", "steps"):
                    footpaths.append(g)

    all_road_lines = [ls for ls, _ in roads_primary] + [ls for ls, _, _ in roads_internal]
    major_road_lines = [ls for ls, _ in roads_primary] + [ls for ls, w, _ in roads_internal if w >= 7]

    # Exclusion union for MS buildings (pitches, stadium, solar)
    no_build_geoms = [sp for sp in solar_polys]
    if stadium_poly:
        no_build_geoms.append(stadium_poly)
    for pt in pitches:
        no_build_geoms.append(pt["poly"])
    no_build_union = unary_union(no_build_geoms) if no_build_geoms else Polygon()

    # 1. Build base topography heightmap from Copernicus DEM (bicubic spline)
    print("Generating elevation heightmap...")
    lats_g = np.array(dem["lats"], dtype=np.float64)
    lons_g = np.array(dem["lons"], dtype=np.float64)
    elev_2d = np.array(dem["elevations"], dtype=np.float64).reshape(dem["ny"], dem["nx"])
    spline = RectBivariateSpline(lats_g, lons_g, elev_2d, kx=3, ky=3)

    x_vec = np.arange(X_MIN, X_MAX + 1, dtype=np.float64)
    z_vec = np.arange(Z_MIN, Z_MAX + 1, dtype=np.float64)
    lon_vec = LON0 + x_vec / (METERS_PER_DEG_LON * SCALE)
    lat_vec = LAT0 - z_vec / (METERS_PER_DEG_LAT * SCALE)

    # RectBivariateSpline requires ascending query arrays for grid=True!
    lat_asc = lat_vec[::-1]
    elev_interp_asc = spline(lat_asc, lon_vec, grid=True)
    elev_interp = elev_interp_asc[::-1, :]  # back to Z ascending (north->south)

    # Gentle Elazığ slope mapping at 1:1 scale
    y_raw = 64.0 + (elev_interp - 1055.0) * 0.38
    y_raw = gaussian_filter(y_raw, sigma=4.5)
    y_raw = np.clip(y_raw, 63.0, 138.0)

    # Smooth cosine blend to Y = 63 over outermost 36 blocks on all 4 sides (zero cliffs vs flat world!)
    dx_edge = np.minimum(np.arange(W), (W - 1) - np.arange(W))
    dz_edge = np.minimum(np.arange(D), (D - 1) - np.arange(D))
    d_edge = np.minimum(dz_edge[:, None], dx_edge[None, :]).astype(np.float64)
    edge_blend = np.where(d_edge < 36.0, 0.5 * (1.0 - np.cos(np.pi * d_edge / 36.0)), 1.0)
    y_float = 63.0 * (1.0 - edge_blend) + y_raw * edge_blend

    # 2. Extract and deduplicate buildings (OSM first, then MS footprints)
    print("Deduplicating OSM and Microsoft Building Footprints...")
    accepted: List[dict] = []
    accepted_polys: List[Polygon] = []

    mosque_inner = None
    mosque_outer = None

    for w in ways:
        t = w.get("tags", {})
        wid = w["id"]
        if "building" not in t:
            continue
        if wid == 438276345:  # Hospital compound boundary, never extrude as single block
            continue
        coords_ll = [nodes[n] for n in w["nodes"] if n in nodes]
        poly = poly_from_coords_ll(coords_ll)
        if poly is None or not poly.intersects(campus_include) or not poly.intersects(world_box):
            continue
        if poly.area / (SCALE * SCALE) < 20.0:
            continue

        if wid == 397467731:
            mosque_inner = poly
            accepted.append({
                "id": f"osm_{wid}",
                "osm_id": wid,
                "source": "osm",
                "tags": t,
                "poly": poly,
                "name": "Murad Camii",
            })
            accepted_polys.append(poly)
            continue

        if wid == 1353144274:
            mosque_outer = poly
            continue  # handled after mosque_inner is known

        accepted.append({
            "id": f"osm_{wid}",
            "osm_id": wid,
            "source": "osm",
            "tags": t,
            "poly": poly,
            "name": t.get("name", ""),
        })
        accepted_polys.append(poly)

    # Special Murad Camii courtyard polygon
    if mosque_outer is not None:
        courtyard_poly = mosque_outer.difference(mosque_inner.buffer(0.5)) if mosque_inner else mosque_outer
        if hasattr(courtyard_poly, "geoms"):
            courtyard_poly = max(courtyard_poly.geoms, key=lambda g: g.area)
        if isinstance(courtyard_poly, Polygon) and courtyard_poly.area > 50:
            accepted.append({
                "id": "osm_1353144274",
                "osm_id": 1353144274,
                "source": "osm",
                "tags": {"amenity": "place_of_worship", "building": "mosque_courtyard"},
                "poly": mosque_outer,  # full outer frame for courtyard paving/arcades
                "inner_cutout": mosque_inner,
                "name": "Murad Camii Avlusu ve Genclik Merkezi",
            })
            accepted_polys.append(mosque_outer)

    # Add MS footprints (skip duplicates, pitches, stadium, solar farm, tiny sheds)
    existing_union = unary_union(accepted_polys) if accepted_polys else Polygon()
    ms_added = 0
    for idx, feat in enumerate(ms_feats):
        ring = feat["geometry"]["coordinates"][0]
        coords_ll = [(pt[1], pt[0]) for pt in ring]
        poly = poly_from_coords_ll(coords_ll)
        if poly is None:
            continue
        real_area_m2 = poly.area / (SCALE * SCALE)
        if real_area_m2 < 25.0:
            continue
        if not poly.intersects(campus_include) or not poly.intersects(world_box):
            continue
        if not no_build_union.is_empty and poly.intersection(no_build_union).area > 0.25 * poly.area:
            continue
        if not existing_union.is_empty and poly.intersection(existing_union).area > 0.25 * poly.area:
            continue
        accepted.append({
            "id": f"ms_{idx}",
            "osm_id": None,
            "source": "ms",
            "tags": {"building": "yes"},
            "poly": poly,
            "name": "",
        })
        accepted_polys.append(poly)
        ms_added += 1

    print(f"Accepted buildings: {len(accepted)} (OSM={len(accepted) - ms_added}, MS={ms_added})")

    # 3. Classify archetypes & Hero Landmarks
    def dist_ll(b: dict, lat: float, lon: float) -> float:
        tx, tz = ll_to_xz(lat, lon)
        return math.hypot(b["poly"].centroid.x - tx, b["poly"].centroid.y - tz)

    def real_area(b: dict) -> float:
        return b["poly"].area / (SCALE * SCALE)

    for b in accepted:
        b["archetype"] = None
        b["hero_label"] = ""
        b["floors"] = 3
        b["floor_h"] = 4

    # Exact OSM IDs
    for b in accepted:
        oid = b["osm_id"]
        if oid == 397467731:
            b["archetype"] = "hero_mosque"
            b["name"] = "Murad Camii"
            b["hero_label"] = "Murad Camii"
            b["floors"] = 1
            b["floor_h"] = 12
        elif oid == 1353144274:
            b["archetype"] = "hero_mosque_courtyard"
            b["name"] = "Murad Camii Avlusu ve Genclik Merkezi"
            b["floors"] = 1
            b["floor_h"] = 6
        elif oid == 1353144286:
            b["archetype"] = "hero_library"
            b["name"] = "Merkez Kutuphane"
            b["hero_label"] = "Merkez Kutuphane"
            b["floors"] = 4
            b["floor_h"] = 5
        elif oid == 627563231:
            b["archetype"] = "hero_sports_hall"
            b["name"] = "Cok Amacli Spor Salonu"
            b["hero_label"] = "Spor Salonu"
            b["floors"] = 1
            b["floor_h"] = 14
        elif oid == 1133586389:
            b["archetype"] = "hero_faculty"
            b["name"] = "Mimarlik Fakultesi"
            b["hero_label"] = "Mimarlik Fakultesi"
            b["floors"] = 4
            b["floor_h"] = 4
        elif oid == 574818160:
            b["archetype"] = "hero_faculty"
            b["name"] = "Egitim Fakultesi A Blok"
            b["hero_label"] = "Egitim Fak. A"
            b["floors"] = 4
            b["floor_h"] = 4
        elif oid == 574818162:
            b["archetype"] = "hero_faculty"
            b["name"] = "Egitim Fakultesi B Blok"
            b["hero_label"] = "Egitim Fak. B"
            b["floors"] = 4
            b["floor_h"] = 4
        elif oid == 574818161:
            b["archetype"] = "hero_faculty"
            b["name"] = "Teknoloji Fakultesi"
            b["hero_label"] = "Teknoloji Fak."
            b["floors"] = 4
            b["floor_h"] = 4
        elif oid == 1353144287:
            b["archetype"] = "hero_faculty"
            b["name"] = "Teknoloji Fakultesi Ek Bina"
            b["floors"] = 4
            b["floor_h"] = 4
        elif oid in (627563227, 627563229):
            b["archetype"] = "hero_faculty"
            b["name"] = "Veteriner Fakultesi / Hayvan Hastanesi"
            b["hero_label"] = "Veteriner Fak." if oid == 627563227 else ""
            b["floors"] = 4
            b["floor_h"] = 4

    # Coordinate-matched Hero Landmarks
    def assign_nearest(lat: float, lon: float, min_area: float, max_dist_m: float, arch: str, name: str, label: str, floors: int, floor_h: int):
        cands = [
            b for b in accepted
            if b["archetype"] is None and real_area(b) >= min_area and dist_ll(b, lat, lon) <= max_dist_m * SCALE
        ]
        if not cands:
            print(f"  WARN: No match for {name} near ({lat}, {lon})")
            return None
        best = min(cands, key=lambda b: dist_ll(b, lat, lon))
        best["archetype"] = arch
        best["name"] = name
        best["hero_label"] = label
        best["floors"] = floors
        best["floor_h"] = floor_h
        blat, blon = xz_to_ll(best["poly"].centroid.x, best["poly"].centroid.y)
        print(f"  Matched {name:38s} -> {best['id']:14s} ({blat:.5f},{blon:.5f}) area={real_area(best):.0f}m2")
        return best

    b_rek = assign_nearest(38.67779, 39.20167, 800, 120, "hero_rektorluk", "Rektorluk Binasi", "Rektorluk", 4, 5)
    b_daire = assign_nearest(38.67764, 39.20298, 600, 120, "hero_daire", "Daire Baskanliklari", "Daire Baskanliklari", 3, 4)
    b_akm = assign_nearest(38.67374, 39.18921, 900, 160, "hero_akm", "Ataturk Kultur Merkezi", "Ataturk Kultur Merkezi", 2, 7)
    b_muze = assign_nearest(38.67295, 39.19015, 900, 100, "hero_faculty", "Elazig Arkeoloji ve Etnografya Muzesi", "Arkeoloji Muzesi", 3, 4)
    b_cs1 = assign_nearest(38.67241, 39.18805, 800, 120, "hero_faculty", "Bilgisayar Muhendisligi", "Bilgisayar Muh.", 4, 4)
    b_cs2 = assign_nearest(38.67268, 39.18904, 800, 120, "hero_faculty", "Muhendislik Fakultesi", "Muhendislik Fak.", 4, 4)

    # Hospital complex wings (inside OSM W438276345)
    hosp_cands = []
    for b in accepted:
        if b["archetype"] is not None:
            continue
        c = b["poly"].centroid
        blat, blon = xz_to_ll(c.x, c.y)
        in_hosp = (hospital_boundary is not None and b["poly"].intersects(hospital_boundary)) or (
            38.6801 <= blat <= 38.6828 and 39.2040 <= blon <= 39.2068
        )
        if in_hosp and real_area(b) >= 600:
            hosp_cands.append(b)
    hosp_cands.sort(key=lambda b: -real_area(b))
    hosp_main = None
    hosp_wings = []
    for i, b in enumerate(hosp_cands):
        if i == 0:
            b["archetype"] = "hero_hospital_main"
            b["name"] = "Firat Universitesi Hastanesi (Ana Blok)"
            b["hero_label"] = "F.U. Hastanesi"
            b["floors"] = 7
            b["floor_h"] = 4
            hosp_main = b
        else:
            b["archetype"] = "hero_hospital_wing"
            b["name"] = f"Firat Universitesi Hastanesi Blok {i + 1}"
            b["floors"] = 6 if i == 1 else 5
            b["floor_h"] = 4
            hosp_wings.append(b)
        blat, blon = xz_to_ll(b["poly"].centroid.x, b["poly"].centroid.y)
        print(f"  Matched {b['name']:38s} -> {b['id']:14s} ({blat:.5f},{blon:.5f}) area={real_area(b):.0f}m2")

    # Tıp Fakültesi & Diş Hekimliği (just south of hospital)
    for b in accepted:
        if b["archetype"] is not None:
            continue
        blat, blon = xz_to_ll(b["poly"].centroid.x, b["poly"].centroid.y)
        if 38.6785 <= blat <= 38.6802 and 39.2042 <= blon <= 39.2068 and real_area(b) >= 1000:
            b["archetype"] = "hero_faculty"
            b["name"] = "Tip ve Dis Hekimligi Fakultesi"
            b["hero_label"] = "Tip Fakultesi" if real_area(b) > 2500 else ""
            b["floors"] = 5
            b["floor_h"] = 4

    # Fen Fakültesi & İnsani ve Sosyal Bilimler Fakültesi (just NW of Rektörlük)
    fen_assigned = False
    for b in accepted:
        if b["archetype"] is not None:
            continue
        blat, blon = xz_to_ll(b["poly"].centroid.x, b["poly"].centroid.y)
        if 38.6788 <= blat <= 38.6810 and 39.1995 <= blon <= 39.2015 and real_area(b) >= 1200:
            b["archetype"] = "hero_faculty"
            b["name"] = "Fen ve Insani Sosyal Bilimler Fak."
            if not fen_assigned:
                b["hero_label"] = "Fen Fakultesi"
                fen_assigned = True
            b["floors"] = 4
            b["floor_h"] = 4

    # Fırat Teknokent (west side)
    tk_cands = []
    for b in accepted:
        if b["archetype"] is not None:
            continue
        blat, blon = xz_to_ll(b["poly"].centroid.x, b["poly"].centroid.y)
        if 38.6810 <= blat <= 38.6832 and 39.1742 <= blon <= 39.1782 and real_area(b) >= 180:
            tk_cands.append(b)
    tk_cands.sort(key=lambda b: -real_area(b))
    tk_main = None
    for i, b in enumerate(tk_cands):
        b["archetype"] = "hero_teknokent"
        b["name"] = "Firat Teknokent" if i == 0 else f"Firat Teknokent Ar-Ge {i + 1}"
        if i == 0:
            b["hero_label"] = "Firat Teknokent"
            tk_main = b
        b["floors"] = 4 if i == 0 else 3
        b["floor_h"] = 5
        blat, blon = xz_to_ll(b["poly"].centroid.x, b["poly"].centroid.y)
        print(f"  Matched {b['name']:38s} -> {b['id']:14s} ({blat:.5f},{blon:.5f}) area={real_area(b):.0f}m2")

    # Classify all remaining buildings
    for b in accepted:
        if b["archetype"] is not None:
            continue
        t = b["tags"]
        area = real_area(b)
        blat, blon = xz_to_ll(b["poly"].centroid.x, b["poly"].centroid.y)
        if t.get("building") == "apartments":
            b["archetype"] = "residential_lojman"
            b["floors"] = 5
            b["floor_h"] = 4
        elif area < 160:
            b["archetype"] = "utility_small"
            b["floors"] = 1 if area < 70 else 2
            b["floor_h"] = 4
        elif area < 450 and blon < 39.1965:
            b["archetype"] = "workshop_lab"
            b["floors"] = 2
            b["floor_h"] = 4
        elif blon < 39.1945:
            b["archetype"] = "academic_muhendislik"
            b["floors"] = 4 if area > 1200 else 3
            b["floor_h"] = 4
        else:
            b["archetype"] = "academic_rektorluk"
            b["floors"] = 4 if area > 1000 else 3
            b["floor_h"] = 4

    # Apply visually & satellite-verified landmark overrides (verified_landmarks.json)
    vl_paths = [
        os.path.join(DATA_DIR, "verified_landmarks.json"),
        os.path.join(BASE_DIR, "reference_data", "verified_landmarks.json"),
    ]
    override_floor_h_1to1 = {
        "hero_mosque": 12,
        "hero_mosque_courtyard": 6,
        "hero_sports_hall": 14,
        "hero_akm": 7,
        "hero_library": 5,
        "hero_rektorluk": 5,
        "hero_teknokent": 5,
    }
    for vl_path in vl_paths:
        if os.path.exists(vl_path):
            with open(vl_path, "r", encoding="utf-8") as vf:
                vl_data = json.load(vf)
            overrides = vl_data.get("overrides", {})
            applied = 0
            for b in accepted:
                ov = overrides.get(b["id"])
                if ov:
                    b["name"] = ov["name"]
                    b["hero_label"] = ov["hero_label"]
                    b["archetype"] = ov["archetype"]
                    b["floors"] = ov["floors"]
                    # Rescale v2/v3 1.5x floor_h cleanly to 1:1 proportions
                    arch_ov = ov["archetype"]
                    if arch_ov in override_floor_h_1to1:
                        b["floor_h"] = override_floor_h_1to1[arch_ov]
                    else:
                        b["floor_h"] = 4
                    b["campus_zone"] = ov.get("campus_zone", "")
                    b["tags"] = ov.get("tags", [])
                    applied += 1
            print(f"Applied {applied} verified landmark overrides from {vl_path} (rescaled floor_h to 1:1)")
            break

    # Exclude parking-lot footprint artifacts (e.g., ms_1205) and paint them as open SURF_PARKING
    excluded_artifacts = []
    kept_buildings = []
    for b in accepted:
        if b["id"] == "ms_1205" or "footprint_artefakti" in b.get("tags", []):
            parking_lots.append({"id": b["id"], "poly": b["poly"]})
            excluded_artifacts.append({"id": b["id"], "name": b["name"], "reason": "open_parking_lot_artifact"})
            print(f"  Excluded artifact -> SURF_PARKING: {b['id']} ({b['name']})")
        else:
            kept_buildings.append(b)
    accepted = kept_buildings
    hosp_wings = [w for w in hosp_wings if w["id"] != "ms_1205"]

    # Assign color-accurate Minecraft 1.20.4 materials from v3 profiles + ESRI z=16 satellite RGB
    mat_counts = assign_building_materials(accepted)
    print(f"Material color sources: {mat_counts}")

    # Compute OBB & front direction facing nearest road for every building
    for b in accepted:
        b["obb"] = compute_obb(b["poly"])
        c = b["poly"].centroid
        _, rx, rz, _, _ = find_nearest_road_pt((c.x, c.y), major_road_lines or all_road_lines)
        vx, vz = rx - c.x, rz - c.y
        vn = math.hypot(vx, vz) or 1.0
        b["front_dir"] = [round(vx / vn, 4), round(vz / vn, 4)]

    # Force Rektörlük front_dir to face North-East/North toward Kültür Park & main plaza? Wait: let's check road positions
    # Bus stop 'Rektörlük' is at (38.67817, 39.20171) which is NORTH of b_rek (38.67779, 39.20167)!
    if b_rek:
        rbs_x, rbs_z = ll_to_xz(38.67817, 39.20171)
        vx, vz = rbs_x - b_rek["poly"].centroid.x, rbs_z - b_rek["poly"].centroid.y
        vn = math.hypot(vx, vz) or 1.0
        b_rek["front_dir"] = [round(vx / vn, 4), round(vz / vn, 4)]

    # 4. Flatten pads for stadium, pitches, solar farm, hero plazas, and buildings
    print("Flattening sports fields, hero plazas, and building pads...")

    def stamp_pad(poly: Polygon, y_target: int, buf: float = 1.5, feather: float = 4.5):
        outer = poly.buffer(buf + feather)
        minx, minz, maxx, maxz = outer.bounds
        ix0 = max(36, int(math.floor(minx - X_MIN)))
        ix1 = min(W - 37, int(math.ceil(maxx - X_MIN)))
        iz0 = max(36, int(math.floor(minz - Z_MIN)))
        iz1 = min(D - 37, int(math.ceil(maxz - Z_MIN)))
        if ix1 <= ix0 or iz1 <= iz0:
            return
        # Rasterize inner mask via PIL for speed
        sub_w, sub_h = ix1 - ix0 + 1, iz1 - iz0 + 1
        im = Image.new("L", (sub_w, sub_h), 0)
        dr = ImageDraw.Draw(im)
        inner = poly.buffer(buf)
        def to_sub(p_obj):
            if hasattr(p_obj, "geoms"):
                for g in p_obj.geoms:
                    if isinstance(g, Polygon):
                        to_sub(g)
                return
            pts = [(px - X_MIN - ix0, pz - Z_MIN - iz0) for px, pz in p_obj.exterior.coords]
            if len(pts) >= 3:
                dr.polygon(pts, fill=255)
        to_sub(inner)
        mask_inner = np.asarray(im, dtype=np.uint8) > 0
        # Soft ramp using Gaussian blur on inner mask
        ramp_im = Image.new("L", (sub_w, sub_h), 0)
        dr2 = ImageDraw.Draw(ramp_im)
        def to_sub_r(p_obj):
            if hasattr(p_obj, "geoms"):
                for g in p_obj.geoms:
                    if isinstance(g, Polygon):
                        to_sub_r(g)
                return
            pts = [(px - X_MIN - ix0, pz - Z_MIN - iz0) for px, pz in p_obj.exterior.coords]
            if len(pts) >= 3:
                dr2.polygon(pts, fill=255)
        to_sub_r(poly.buffer(buf + 0.8))
        soft = gaussian_filter(np.asarray(ramp_im, dtype=np.float64) / 255.0, sigma=max(1.2, feather * 0.45))
        soft = np.clip(soft * 1.4, 0.0, 1.0)
        soft[mask_inner] = 1.0
        patch = y_float[iz0 : iz1 + 1, ix0 : ix1 + 1]
        y_float[iz0 : iz1 + 1, ix0 : ix1 + 1] = patch * (1.0 - soft) + float(y_target) * soft

    def sample_poly_elev(poly: Polygon, pct: float = 50.0) -> int:
        minx, minz, maxx, maxz = poly.bounds
        ix0 = max(36, int(math.floor(minx - X_MIN)))
        ix1 = min(W - 37, int(math.ceil(maxx - X_MIN)))
        iz0 = max(36, int(math.floor(minz - Z_MIN)))
        iz1 = min(D - 37, int(math.ceil(maxz - Z_MIN)))
        if ix1 <= ix0 or iz1 <= iz0:
            return 64
        sub = y_float[iz0 : iz1 + 1, ix0 : ix1 + 1]
        val = int(round(float(np.percentile(sub, pct))))
        return max(64, min(155, val))

    # Stadium & pitches & solar farm
    stadium_y = None
    if stadium_poly:
        stadium_y = sample_poly_elev(stadium_poly, 50)
        stamp_pad(stadium_poly, stadium_y, buf=4.0, feather=7.0)
    for pt in pitches:
        pt["y_base"] = sample_poly_elev(pt["poly"], 50)
        stamp_pad(pt["poly"], pt["y_base"], buf=2.0, feather=4.0)
    solar_meta = []
    for sp in solar_polys:
        sy = sample_poly_elev(sp, 50)
        stamp_pad(sp, sy, buf=2.0, feather=5.0)
        solar_meta.append({"poly": poly_to_json(sp), "y_base": sy, "obb": compute_obb(sp)})

    # Hero plazas
    plazas = []
    if b_rek:
        fx, fz = b_rek["front_dir"]
        c = b_rek["poly"].centroid
        pcx, pcz = c.x + fx * 25.0, c.y + fz * 25.0
        rek_plaza_poly = Polygon([
            (pcx - 28, pcz - 16), (pcx + 28, pcz - 16),
            (pcx + 28, pcz + 16), (pcx - 28, pcz + 16),
        ])
        rek_y = sample_poly_elev(b_rek["poly"], 60)
        stamp_pad(rek_plaza_poly, rek_y, buf=3.0, feather=6.0)
        plazas.append({"name": "Rektorluk Toren Meydani", "poly": rek_plaza_poly, "y_base": rek_y})

    if b_daire and b_rek:
        # keep daire smooth with Rektörlük
        pass

    # Buildings (hero first so hero pads dominate nearby edges)
    ordered = sorted(accepted, key=lambda b: (0 if b["archetype"].startswith("hero_") else 1, -b["poly"].area))
    for b in ordered:
        if b["archetype"] == "hero_mosque_courtyard" and mosque_inner:
            inner_b = next((x for x in accepted if x["osm_id"] == 397467731), None)
            y_b = inner_b["y_base"] if inner_b and "y_base" in inner_b else sample_poly_elev(b["poly"], 60)
        elif b["archetype"] == "hero_rektorluk" and plazas:
            y_b = plazas[0]["y_base"]
        else:
            y_b = sample_poly_elev(b["poly"], 60)
        b["y_base"] = y_b
        # Avoid towering spikes on large steep buildings (esp. Teknokent hillside)
        stamp_pad(b["poly"], y_b, buf=1.5, feather=4.5)

    # Final integer heightmap clamped safely
    heightmap = np.clip(np.rint(y_float), 62, 155).astype(np.int16)
    # Guarantee outer border rows/cols are EXACTLY 63 (matches minecraft:flat world outside!)
    heightmap[0, :] = 63
    heightmap[-1, :] = 63
    heightmap[:, 0] = 63
    heightmap[:, -1] = 63
    np.save(os.path.join(DATA_DIR, "heightmap.npy"), heightmap)
    print(f"Heightmap saved: min={heightmap.min()}, max={heightmap.max()}, shape={heightmap.shape}")

    def ground_y(x: float, z: float) -> int:
        ix = max(0, min(W - 1, int(round(x - X_MIN))))
        iz = max(0, min(D - 1, int(round(z - Z_MIN))))
        return int(heightmap[iz, ix])

    # 5. Rasterize crisp surface masks via PIL
    print("Rasterizing surface masks (roads, sidewalks, parks, pitches, parking, plazas)...")
    img = Image.new("L", (W, D), SURF_NATURAL)
    dr = ImageDraw.Draw(img)

    # Campus lawn polygon
    raster_poly(dr, campus_poly, SURF_LAWN)

    # Parks (with flowerbeds & fountain paths later in architecture)
    park_meta = []
    for pk in parks:
        raster_poly(dr, pk["poly"], SURF_LAWN)
        park_meta.append({
            "id": pk["id"],
            "name": pk["name"],
            "poly": poly_to_json(pk["poly"]),
            "cx": round(pk["poly"].centroid.x, 1),
            "cz": round(pk["poly"].centroid.y, 1),
            "obb": compute_obb(pk["poly"]),
        })

    # Parking lots (includes ms_1205 open-air parking lot artifact!)
    for pl in parking_lots:
        raster_poly(dr, pl["poly"], SURF_PARKING)

    # Footpaths
    for fp in footpaths:
        raster_line(dr, list(fp.coords), 3, SURF_FOOTPATH)

    # Sidewalks & curbs & asphalt (internal first, then primary on top)
    for ls, width, _ in roads_internal:
        raster_line(dr, list(ls.coords), width + 4, SURF_SIDEWALK)
    for ls, _ in roads_primary:
        raster_line(dr, list(ls.coords), 10 + 6, SURF_SIDEWALK)

    for ls, width, _ in roads_internal:
        raster_line(dr, list(ls.coords), width + 2, SURF_CURB)
    for ls, _ in roads_primary:
        raster_line(dr, list(ls.coords), 10 + 2, SURF_CURB)

    for ls, width, _ in roads_internal:
        raster_line(dr, list(ls.coords), width, SURF_ROAD_INTERNAL)
    for ls, _ in roads_primary:
        raster_line(dr, list(ls.coords), 10, SURF_ROAD_PRIMARY)

    # White dashed lane centerlines on primary & wide internal roads
    for ls, _ in roads_primary:
        draw_dashed_line(dr, ls, SURF_LANE_MARK, dash=4.0, gap=4.0)
    for ls, width, _ in roads_internal:
        if width >= 7:
            draw_dashed_line(dr, ls, SURF_LANE_MARK, dash=4.0, gap=5.0)

    # Crosswalks near named bus stops
    bus_stops = []
    for n in node_tags:
        nt = n["tags"]
        if nt.get("highway") == "bus_stop" and nt.get("name"):
            bx, bz = ll_to_xz(n["lat"], n["lon"])
            if X_MIN + 44 < bx < X_MAX - 44 and Z_MIN + 44 < bz < Z_MAX - 44:
                d_r, rx, rz, dx, dz = find_nearest_road_pt((bx, bz), all_road_lines)
                draw_crosswalk(dr, rx, rz, dx, dz, 4, SURF_LANE_MARK)
                bus_stops.append({
                    "name": nt["name"],
                    "x": int(round(bx)),
                    "z": int(round(bz)),
                    "y": ground_y(bx, bz),
                    "road_x": round(rx, 1),
                    "road_z": round(rz, 1),
                    "dir_x": round(dx, 3),
                    "dir_z": round(dz, 3),
                })

    # Plazas
    for pz in plazas:
        raster_poly(dr, pz["poly"], SURF_PLAZA)

    # Kültür Park central ornamental pond & paths (1:1 scale)
    kp = next((p for p in parks if "Kültür" in p["name"] or p["id"] == 253570726), None)
    kp_fountain = None
    if kp:
        kc = kp["poly"].centroid
        kp_fountain = {"cx": int(round(kc.x)), "cz": int(round(kc.y)), "y": ground_y(kc.x, kc.y), "r": 9}
        # Cross stone paths in Kültür Park
        raster_line(dr, [(kc.x - 36, kc.y), (kc.x + 36, kc.y)], 3, SURF_PARK_PATH)
        raster_line(dr, [(kc.x, kc.y - 30), (kc.x, kc.y + 30)], 3, SURF_PARK_PATH)
        dr.ellipse(
            [kc.x - X_MIN - 13, kc.y - Z_MIN - 13, kc.x - X_MIN + 13, kc.y - Z_MIN + 13],
            fill=SURF_PARK_PATH,
        )
        dr.ellipse(
            [kc.x - X_MIN - 9, kc.y - Z_MIN - 9, kc.x - X_MIN + 9, kc.y - Z_MIN + 9],
            fill=SURF_WATER,
        )

    # Misafirhane outdoor swimming pool beside ms_1226 (#284, verified on Google Hybrid z=18)
    b_misaf = next((x for x in accepted if x["id"] == "ms_1226"), None)
    if b_misaf is not None:
        mpx, mpz = b_misaf["poly"].centroid.x - 14.0, b_misaf["poly"].centroid.y
        pool_poly = Polygon([(mpx - 4, mpz - 2.5), (mpx + 4, mpz - 2.5), (mpx + 4, mpz + 2.5), (mpx - 4, mpz + 2.5)])
        if not any(x["poly"].intersects(pool_poly) for x in accepted):
            raster_poly(dr, pool_poly.buffer(1.0), SURF_PLAZA)
            raster_poly(dr, pool_poly, SURF_WATER)

    # Solar farm gravel pad
    for sp in solar_polys:
        raster_poly(dr, sp, SURF_SOLAR)

    # Stadium & outdoor sports pitches
    stadium_meta = None
    if stadium_poly:
        raster_poly(dr, stadium_poly, SURF_TRACK)
        obb = compute_obb(stadium_poly)
        stadium_meta = {
            "poly": poly_to_json(stadium_poly),
            "y_base": stadium_y,
            "obb": obb,
        }
    pitches_meta = []
    for pt in pitches:
        sport = pt["sport"]
        if sport == "basketball":
            raster_poly(dr, pt["poly"], SURF_BASKETBALL)
        elif sport == "tennis":
            raster_poly(dr, pt["poly"], SURF_TENNIS)
        else:
            raster_poly(dr, pt["poly"], SURF_SOCCER)
        pitches_meta.append({
            "id": pt["id"],
            "sport": sport,
            "poly": poly_to_json(pt["poly"]),
            "y_base": pt["y_base"],
            "obb": compute_obb(pt["poly"]),
        })

    # Building pads painted last (underneath buildings)
    for b in accepted:
        if b["archetype"] == "hero_mosque_courtyard":
            raster_poly(dr, b["poly"], SURF_PLAZA)
        else:
            raster_poly(dr, b["poly"], SURF_BUILDING_PAD)

    surface_mask = np.asarray(img, dtype=np.uint8)
    np.save(os.path.join(DATA_DIR, "surface_mask.npy"), surface_mask)

    # 6. Entrance Arches snapped to roads (1:1 scale)
    arches = []
    for name, lat, lon, span_w in [
        ("FIRAT UNIVERSITESI", 38.67762, 39.20551, 14),
        ("MUHENDISLIK KAMPUSU", 38.67280, 39.18825, 12),
    ]:
        tx, tz = ll_to_xz(lat, lon)
        _, rx, rz, dx, dz = find_nearest_road_pt((tx, tz), major_road_lines or all_road_lines)
        arches.append({
            "name": name,
            "x": int(round(rx)),
            "z": int(round(rz)),
            "y": ground_y(rx, rz),
            "dir_x": round(dx, 4),
            "dir_z": round(dz, 4),
            "half_span": span_w // 2,
        })
        print(f"  Arch '{name}' at ({int(round(rx))}, {ground_y(rx, rz)}, {int(round(rz))})")

    # 7. Streetlamps along major roads (1:1 spacing)
    lamps = []
    for ls, _ in roads_primary:
        total = ls.length
        pos = 12.0
        side = 1
        while pos < total - 12.0:
            p = ls.interpolate(pos)
            p_a = ls.interpolate(max(0.0, pos - 2.0))
            p_b = ls.interpolate(min(total, pos + 2.0))
            dx, dz = p_b.x - p_a.x, p_b.y - p_a.y
            norm = math.hypot(dx, dz) or 1.0
            nx, nz = -dz / norm * side, dx / norm * side
            lx, lz = int(round(p.x + nx * 7.0)), int(round(p.y + nz * 7.0))
            if 8 < lx - X_MIN < W - 8 and 8 < lz - Z_MIN < D - 8:
                if surface_mask[lz - Z_MIN, lx - X_MIN] == SURF_SIDEWALK:
                    lamps.append([lx, ground_y(lx, lz), lz])
            side *= -1
            pos += 22.0
    for ls, width, _ in roads_internal:
        if width < 7:
            continue
        total = ls.length
        pos = 14.0
        side = 1
        while pos < total - 14.0:
            p = ls.interpolate(pos)
            p_a = ls.interpolate(max(0.0, pos - 2.0))
            p_b = ls.interpolate(min(total, pos + 2.0))
            dx, dz = p_b.x - p_a.x, p_b.y - p_a.y
            norm = math.hypot(dx, dz) or 1.0
            nx, nz = -dz / norm * side, dx / norm * side
            lx, lz = int(round(p.x + nx * 5.0)), int(round(p.y + nz * 5.0))
            if 8 < lx - X_MIN < W - 8 and 8 < lz - Z_MIN < D - 8:
                if surface_mask[lz - Z_MIN, lx - X_MIN] == SURF_SIDEWALK:
                    lamps.append([lx, ground_y(lx, lz), lz])
            side *= -1
            pos += 26.0
    print(f"Streetlamps placed: {len(lamps)}")

    # 8. Deterministic Trees (Elazığ pine/spruce, oak, birch, cypress, 1:1 density)
    rng = random.Random(23119)
    trees = []
    tree_blocked = np.isin(
        surface_mask,
        [SURF_ROAD_PRIMARY, SURF_ROAD_INTERNAL, SURF_SIDEWALK, SURF_FOOTPATH, SURF_PLAZA,
         SURF_PARKING, SURF_TRACK, SURF_SOCCER, SURF_BASKETBALL, SURF_TENNIS,
         SURF_SOLAR, SURF_BUILDING_PAD, SURF_WATER, SURF_LANE_MARK, SURF_CURB, SURF_PARK_PATH],
    )
    bpad_im = Image.fromarray((surface_mask == SURF_BUILDING_PAD).astype(np.uint8) * 255)
    bpad_dr = ImageDraw.Draw(bpad_im)
    for b in accepted:
        raster_poly(bpad_dr, b["poly"].buffer(3.5), 255)
    tree_blocked |= (np.asarray(bpad_im) > 0)

    park_im = Image.new("L", (W, D), 0)
    pdr = ImageDraw.Draw(park_im)
    for pk in parks:
        raster_poly(pdr, pk["poly"], 255)
    for fp in forest_polys:
        raster_poly(pdr, fp, 255)
    in_park_or_forest = np.asarray(park_im) > 0

    def try_add_tree(tx: int, tz: int, kind: str) -> bool:
        ix, iz = tx - X_MIN, tz - Z_MIN
        if ix < 14 or ix >= W - 14 or iz < 14 or iz >= D - 14:
            return False
        if tree_blocked[iz, ix]:
            return False
        trees.append([tx, int(heightmap[iz, ix]), tz, kind, rng.randint(0, 999)])
        # Block tiny 4x4 footprint to avoid overlapping trunks at 1:1
        tree_blocked[max(0, iz - 3) : min(D, iz + 4), max(0, ix - 3) : min(W, ix + 4)] = True
        return True

    attempts = 0
    while len(trees) < 850 and attempts < 18000:
        attempts += 1
        ix = rng.randint(16, W - 17)
        iz = rng.randint(16, D - 17)
        if in_park_or_forest[iz, ix] and not tree_blocked[iz, ix]:
            kind = rng.choices(["pine", "oak", "cypress", "birch"], weights=[40, 30, 20, 10])[0]
            try_add_tree(X_MIN + ix, Z_MIN + iz, kind)

    attempts = 0
    while len(trees) < 2000 and attempts < 36000:
        attempts += 1
        ix = rng.randint(18, W - 19)
        iz = rng.randint(18, D - 19)
        if tree_blocked[iz, ix]:
            continue
        is_lawn = surface_mask[iz, ix] == SURF_LAWN
        if not is_lawn and rng.random() > 0.35:
            continue
        kind = rng.choices(["pine", "oak", "cypress", "birch"], weights=[45, 25, 18, 12])[0]
        try_add_tree(X_MIN + ix, Z_MIN + iz, kind)
    print(f"Trees placed: {len(trees)}")

    # 9. Spawn Point, 50. Yıl Anıtı & Fast-Travel Teleport Hub (ID-based lookup!)
    def clear_spot_in_front(b: Optional[dict], dist_out: float, fallback_ll: Tuple[float, float]) -> Tuple[int, int, int, float]:
        if b is None:
            tx, tz = ll_to_xz(*fallback_ll)
            return (int(round(tx)), ground_y(tx, tz) + 1, int(round(tz)), 0.0)
        c = b["poly"].centroid
        fx, fz = b["front_dir"]
        obb = b["obb"]
        proj_r = abs(fx * math.cos(obb["angle"]) + fz * math.sin(obb["angle"])) * (obb["lu"] / 2.0) + \
                 abs(-fx * math.sin(obb["angle"]) + fz * math.cos(obb["angle"])) * (obb["wv"] / 2.0)
        tx = c.x + fx * (proj_r + dist_out)
        tz = c.y + fz * (proj_r + dist_out)
        for step in range(8):
            pt = Point(tx, tz)
            hit = any(x["poly"].buffer(1.2).contains(pt) for x in accepted if x["archetype"] != "hero_mosque_courtyard")
            if not hit:
                break
            tx += fx * 3.0
            tz += fz * 3.0
        tx_i, tz_i = int(round(tx)), int(round(tz))
        yaw = math.degrees(math.atan2(fx, -fz))
        return (tx_i, ground_y(tx_i, tz_i) + 1, tz_i, round(yaw, 1))

    by_id = {b["id"]: b for b in accepted}
    b_rek = by_id.get("ms_494")
    b_daire = by_id.get("ms_1437")
    b_lib = by_id.get("osm_1353144286")
    b_mosq = by_id.get("osm_397467731")
    b_cs1 = by_id.get("ms_932")
    b_akm = by_id.get("ms_1261")
    b_mim = by_id.get("osm_1133586389")
    hosp_main = by_id.get("ms_1508")
    tk_main = by_id.get("ms_297")
    b_sport = by_id.get("osm_627563231")

    spawn_x, spawn_y, spawn_z, spawn_yaw = clear_spot_in_front(b_rek, 15.0, (38.67810, 39.20170))
    hub_x, hub_z = spawn_x + 11, spawn_z - 1
    for _ in range(10):
        if any(x["poly"].buffer(3.0).contains(Point(hub_x, hub_z)) for x in accepted):
            hub_x -= 3
        else:
            break
    hub_y = ground_y(hub_x, hub_z)

    # 50. Yıl Anıtı on the opposite flank of Rektörlük Tören Meydanı (keeps spawn unobstructed)
    mon_x, mon_z = spawn_x - 11, spawn_z - 1
    for _ in range(10):
        if any(x["poly"].buffer(3.0).contains(Point(mon_x, mon_z)) for x in accepted):
            mon_x += 3
        else:
            break
    mon_y = ground_y(mon_x, mon_z)
    monument_50 = {"x": mon_x, "y": mon_y, "z": mon_z}

    teleports = [
        {"label": "Rektorluk", "sub": "Ana Meydan", "x": spawn_x, "y": spawn_y, "z": spawn_z},
        {"label": "Kutuphane", "sub": "Merkez", "x": 0, "y": 0, "z": 0},
        {"label": "Murad Camii", "sub": "Ilahiyat", "x": 0, "y": 0, "z": 0},
        {"label": "Muhendislik", "sub": "Bilgisayar", "x": 0, "y": 0, "z": 0},
        {"label": "Ataturk KM", "sub": "Konferans", "x": 0, "y": 0, "z": 0},
        {"label": "Mimarlik", "sub": "Fakulte", "x": 0, "y": 0, "z": 0},
        {"label": "Hastane", "sub": "Tip Fak.", "x": 0, "y": 0, "z": 0},
        {"label": "Teknokent", "sub": "Ar-Ge", "x": 0, "y": 0, "z": 0},
        {"label": "Spor Salonu", "sub": "Stadyum", "x": 0, "y": 0, "z": 0},
    ]
    dest_sources = [
        (1, b_lib, 10.0, (38.6800, 39.1959)),
        (2, b_mosq, 12.0, (38.6798, 39.1978)),
        (3, b_cs1, 10.0, (38.6728, 39.1883)),
        (4, b_akm, 10.0, (38.6741, 39.1897)),
        (5, b_mim, 10.0, (38.6752, 39.1920)),
        (6, hosp_main, 12.0, (38.6818, 39.2044)),
        (7, tk_main, 10.0, (38.6820, 39.1765)),
        (8, b_sport, 12.0, (38.6828, 39.1942)),
    ]
    for idx_tp, b_obj, d_out, fb in dest_sources:
        tx, ty, tz, _ = clear_spot_in_front(b_obj, d_out, fb)
        teleports[idx_tp]["x"] = tx
        teleports[idx_tp]["y"] = ground_y(tx, tz) + 1
        teleports[idx_tp]["z"] = tz

    # Build JSON-serializable scene manifest
    buildings_json = []
    for b in accepted:
        entry = {
            "id": b["id"],
            "osm_id": b["osm_id"],
            "source": b["source"],
            "archetype": b["archetype"],
            "name": b["name"],
            "hero_label": b["hero_label"],
            "floors": b["floors"],
            "floor_h": b["floor_h"],
            "y_base": int(b["y_base"]),
            "obb": b["obb"],
            "front_dir": b["front_dir"],
            "poly": poly_to_json(b["poly"]),
            "materials": b["materials"],
        }
        if b.get("campus_zone"):
            entry["campus_zone"] = b["campus_zone"]
        if b.get("tags"):
            entry["tags"] = b["tags"]
        if "inner_cutout" in b and b["inner_cutout"] is not None:
            entry["inner_cutout"] = poly_to_json(b["inner_cutout"])
        buildings_json.append(entry)

    # Hospital skybridge between main and largest wing
    skybridges = []
    if hosp_main and hosp_wings:
        c1 = hosp_main["poly"].centroid
        c2 = hosp_wings[0]["poly"].centroid
        if c1.distance(c2) < 110:
            skybridges.append({
                "x1": round(c1.x, 1), "z1": round(c1.y, 1),
                "x2": round(c2.x, 1), "z2": round(c2.y, 1),
                "y_floor": min(hosp_main["y_base"], hosp_wings[0]["y_base"]) + 12,
            })

    scene = {
        "bounds": {"x_min": X_MIN, "x_max": X_MAX, "z_min": Z_MIN, "z_max": Z_MAX, "w": W, "d": D},
        "projection": {"lat0": LAT0, "lon0": LON0, "scale": SCALE},
        "spawn": {"x": spawn_x, "y": spawn_y, "z": spawn_z, "yaw": spawn_yaw},
        "teleport_hub": {"x": hub_x, "y": hub_y, "z": hub_z},
        "monument_50": monument_50,
        "teleports": teleports,
        "buildings": buildings_json,
        "excluded_artifacts": excluded_artifacts,
        "arches": arches,
        "bus_stops": bus_stops,
        "parks": park_meta,
        "kultur_park_fountain": kp_fountain,
        "solar_farms": solar_meta,
        "stadium": stadium_meta,
        "pitches": pitches_meta,
        "skybridges": skybridges,
        "lamps": lamps,
        "trees": trees,
        "campus_poly": poly_to_json(campus_poly),
        "plazas": [{"name": p["name"], "poly": poly_to_json(p["poly"]), "y_base": p["y_base"]} for p in plazas],
    }

    out_json = os.path.join(DATA_DIR, "scene.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False)

    arch_counts = Counter(b["archetype"] for b in buildings_json)
    print("\n=== SCENE SUMMARY ===")
    print(f"World size: {W} x {D} blocks ({W // 16} x {D // 16} chunks)")
    print(f"Elevation Y range: {int(heightmap.min())} .. {int(heightmap.max())}")
    print(f"Total buildings: {len(buildings_json)} (excluded_artifacts={len(excluded_artifacts)})")
    for k, v in sorted(arch_counts.items()):
        print(f"  {k:24s}: {v}")
    print(f"Bus stops: {len(bus_stops)}, Arches: {len(arches)}, Pitches: {len(pitches_meta)}, "
          f"Solar: {len(solar_meta)}, Stadium: {stadium_meta is not None}")
    print(f"Spawn: ({spawn_x}, {spawn_y}, {spawn_z}) yaw={spawn_yaw} | Hub: ({hub_x}, {hub_y}, {hub_z}) | 50.Yil: ({mon_x}, {mon_y}, {mon_z})")
    print(f"Teleports:")
    for tp in teleports:
        print(f"  - {tp['label']:14s}: ({tp['x']:5d}, {tp['y']:3d}, {tp['z']:5d})")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
