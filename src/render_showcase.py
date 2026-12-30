#!/usr/bin/env python3
"""High-detail vectorized 3D DDA voxel raycaster generating 14 HD showcase renders directly from .mca."""

import io
import json
import math
import multiprocessing as mp
import os
import struct
import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import nbtlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, distance_transform_edt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_and_render import ART_DIR, BLOCK_COLORS, DATA_DIR, WORLD_DIR, read_region_box, unpack_116_indices

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _load_font(size: int, bold: bool = True):
    try:
        return ImageFont.truetype(FONT_PATH if bold else FONT_REG_PATH, size)
    except Exception:
        return ImageFont.load_default()


def _is_transparent(name: str) -> bool:
    return ("glass" in name) or (name == "minecraft:water")


def _is_emissive(name: str) -> bool:
    return name in (
        "minecraft:sea_lantern",
        "minecraft:lantern",
        "minecraft:shroomlight",
        "minecraft:end_rod",
        "minecraft:glowstone",
    )


def _is_non_occluding(name: str) -> bool:
    return (
        name == "minecraft:air"
        or "glass" in name
        or name in (
            "minecraft:water",
            "minecraft:short_grass",
            "minecraft:poppy",
            "minecraft:dandelion",
            "minecraft:white_tulip",
            "minecraft:oxeye_daisy",
            "minecraft:iron_bars",
            "minecraft:chain",
            "minecraft:stone_button",
            "minecraft:oak_wall_sign",
        )
    )


def _apply_micro_texture(
    base_rgb: np.ndarray,
    names_arr: List[str],
    gids: np.ndarray,
    axis: np.ndarray,
    dir_sign: np.ndarray,
    fu: np.ndarray,
    fv: np.ndarray,
) -> np.ndarray:
    """Apply crisp procedural Minecraft-style block face textures using local UV (fu, fv) in [0, 1]."""
    out = base_rgb.copy()
    is_top = (axis == 1) & (dir_sign < 0)     # ray going down hits +Y top face
    is_side = axis != 1

    # Unique block IDs present among hits
    uniq = np.unique(gids)
    # Precompute 4x4 / 8x8 pixel coords
    px = np.clip((fu * 16.0).astype(np.int32), 0, 15)
    py = np.clip((fv * 16.0).astype(np.int32), 0, 15)

    for gid in uniq:
        nm = names_arr[int(gid)]
        m = gids == gid
        if not m.any():
            continue

        if nm == "minecraft:grass_block":
            # Green top with subtle organic blades; dirt brown side with green overhang rim!
            ms = m & is_side
            if ms.any():
                overhang = py[ms] >= 12
                noise = (((px[ms] * 7 + py[ms] * 13) & 3) - 1.5) * 4.5
                col = np.empty((int(ms.sum()), 3), dtype=np.float32)
                col[:] = np.array([134.0, 96.0, 66.0]) + noise[:, None]
                col[overhang] = np.array([98.0, 148.0, 62.0]) + noise[overhang, None] * 0.7
                out[ms] = col
            mt = m & is_top
            if mt.any():
                noise = (((px[mt] * 11 + py[mt] * 5) & 3) - 1.5) * 3.8
                out[mt] = out[mt] + noise[:, None]

        elif nm in (
            "minecraft:bricks", "minecraft:red_nether_bricks",
            "minecraft:stone_bricks", "minecraft:deepslate_bricks", "minecraft:end_stone_bricks",
        ):
            row = py[m] // 4
            off = (row & 1) * 4
            mortar = (py[m] % 4 == 0) | (((px[m] + off) % 8) == 0)
            factor = np.where(mortar, 0.72, 1.0 + (((px[m] // 4 + row) & 3) - 1.5) * 0.03)
            out[m] = out[m] * factor[:, None]

        elif nm in ("minecraft:bookshelf", "minecraft:chiseled_bookshelf"):
            ms = m & is_side
            if ms.any():
                p_x = px[ms]; p_y = py[ms]
                is_shelf = (p_y < 2) | (p_y >= 14) | ((p_y >= 7) & (p_y <= 8))
                spine_id = ((p_x // 2) + (p_y // 8) * 5) % 6
                palette_s = np.array([
                    [156, 42, 42],   # red book
                    [44, 88, 152],   # blue book
                    [48, 128, 68],   # green book
                    [196, 156, 56],  # ochre book
                    [128, 52, 118],  # plum book
                    [204, 196, 174], # cream book
                ], dtype=np.float32)
                c = palette_s[spine_id]
                # Dark divider between books
                gap = (p_x % 2 == 0) & ((p_x // 2) % 3 == 1)
                c[gap] *= 0.65
                c[is_shelf] = np.array([154.0, 118.0, 74.0])
                out[ms] = c

        elif nm in ("minecraft:oak_planks", "minecraft:birch_planks", "minecraft:spruce_planks", "minecraft:dark_oak_planks"):
            seam = (py[m] % 4 == 0) | ((px[m] + (py[m] // 4) * 5) % 16 == 0)
            grain = (((px[m] * 3 + py[m] * 7) & 3) - 1.5) * 2.5
            out[m] = out[m] * np.where(seam, 0.82, 1.0)[:, None] + grain[:, None]

        elif nm == "minecraft:quartz_pillar":
            ms = m & is_side
            if ms.any():
                flute = (px[ms] % 4 == 0)
                cap = (py[ms] == 0) | (py[ms] == 15)
                out[ms] = out[ms] * np.where(cap, 0.90, np.where(flute, 0.88, 1.03))[:, None]

        elif nm in (
            "minecraft:smooth_quartz", "minecraft:white_concrete",
            "minecraft:polished_diorite", "minecraft:polished_andesite", "minecraft:light_gray_concrete",
        ):
            edge = (px[m] == 0) | (py[m] == 0) | (px[m] == 15) | (py[m] == 15)
            out[m] = out[m] * np.where(edge, 0.94, 1.0)[:, None]

        elif nm.endswith("_leaves"):
            blotch = (((px[m] // 2) * 7 + (py[m] // 2) * 13) & 3)
            out[m] = out[m] * (0.86 + blotch * 0.08)[:, None]

        elif nm.endswith("_carpet"):
            weave = ((px[m] + py[m]) & 1) == 0
            out[m] = out[m] * np.where(weave, 1.04, 0.94)[:, None]

        elif nm == "minecraft:oak_wall_sign":
            txt = (py[m] in (4, 8, 11)) if False else ((py[m] % 4 == 1) & (px[m] >= 2) & (px[m] <= 13))
            out[m] = out[m] * np.where(txt, 0.35, 1.0)[:, None]

        elif nm == "minecraft:gray_concrete":
            noise = (((px[m] * 5 + py[m] * 9) & 3) - 1.5) * 2.2
            out[m] = out[m] + noise[:, None]

        elif nm == "minecraft:daylight_detector":
            grid = (px[m] % 5 == 0) | (py[m] % 5 == 0)
            out[m] = np.where(grid[:, None], np.array([170.0, 182.0, 198.0]), np.array([34.0, 62.0, 132.0]))

        elif nm == "minecraft:sea_lantern":
            border = (px[m] <= 1) | (py[m] <= 1) | (px[m] >= 14) | (py[m] >= 14)
            out[m] = np.where(border[:, None], np.array([148.0, 204.0, 202.0]), np.array([232.0, 250.0, 248.0]))

    return out


def _nudge_camera_to_air(vol: np.ndarray, names: List[str], x0: int, y0: int, z0: int, cam_xyz: Sequence[float], look_xyz: Sequence[float]) -> np.ndarray:
    """Ensure camera starts inside air rather than clipping a wall or tree leaf."""
    is_solid = np.array([nm != "minecraft:air" and "glass" not in nm for nm in names], dtype=bool)
    h, d, w = vol.shape
    cx, cy, cz = float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])
    fwd = np.array(look_xyz, dtype=np.float64) - np.array(cam_xyz, dtype=np.float64)
    fwd /= (np.linalg.norm(fwd) or 1.0)
    for step in range(12):
        ix, iy, iz = int(math.floor(cx - x0)), int(math.floor(cy - y0)), int(math.floor(cz - z0))
        if not (0 <= ix < w and 0 <= iy < h and 0 <= iz < d):
            break
        if not is_solid[vol[iy, iz, ix]]:
            break
        cx += fwd[0] * 1.2
        cz += fwd[2] * 1.2
        cy += 0.35
    return np.array([cx, cy, cz], dtype=np.float64)


def _cast_shadow_rays(
    vol: np.ndarray,
    occludes: np.ndarray,
    ox: np.ndarray,
    oy: np.ndarray,
    oz: np.ndarray,
    sun_dir: np.ndarray,
    max_steps: int = 85,
) -> np.ndarray:
    """Fast vectorized 3D DDA shadow rays returning boolean array `in_shadow`."""
    n = ox.size
    in_shadow = np.zeros(n, dtype=bool)
    if n == 0:
        return in_shadow
    h, d, w = vol.shape
    dx, dy, dz = float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2])
    sx = 1 if dx >= 0 else -1
    sy = 1 if dy >= 0 else -1
    sz = 1 if dz >= 0 else -1
    tdx = abs(1.0 / dx) if abs(dx) > 1e-6 else 1e9
    tdy = abs(1.0 / dy) if abs(dy) > 1e-6 else 1e9
    tdz = abs(1.0 / dz) if abs(dz) > 1e-6 else 1e9

    ix = np.floor(ox).astype(np.int32)
    iy = np.floor(oy).astype(np.int32)
    iz = np.floor(oz).astype(np.int32)
    tmx = ((ix + (1 if sx > 0 else 0)) - ox) / dx if abs(dx) > 1e-6 else np.full(n, 1e9, dtype=np.float32)
    tmy = ((iy + (1 if sy > 0 else 0)) - oy) / dy if abs(dy) > 1e-6 else np.full(n, 1e9, dtype=np.float32)
    tmz = ((iz + (1 if sz > 0 else 0)) - oz) / dz if abs(dz) > 1e-6 else np.full(n, 1e9, dtype=np.float32)

    active = np.arange(n, dtype=np.int32)
    for _ in range(max_steps):
        if active.size == 0:
            break
        ax = tmx[active]; ay = tmy[active]; az = tmz[active]
        step_x = (ax <= ay) & (ax <= az)
        step_y = (~step_x) & (ay <= az)
        step_z = (~step_x) & (~step_y)

        ix[active[step_x]] += sx; tmx[active[step_x]] += tdx
        iy[active[step_y]] += sy; tmy[active[step_y]] += tdy
        iz[active[step_z]] += sz; tmz[active[step_z]] += tdz

        ax_i = ix[active]; ay_i = iy[active]; az_i = iz[active]
        inb = (ax_i >= 0) & (ax_i < w) & (ay_i >= 0) & (ay_i < h) & (az_i >= 0) & (az_i < d)
        # Drop out-of-bounds rays
        active = active[inb]
        if active.size == 0:
            break
        hit = occludes[vol[iy[active], iz[active], ix[active]]]
        if hit.any():
            in_shadow[active[hit]] = True
            active = active[~hit]
    return in_shadow


def render_perspective(
    box: Tuple[int, int, int, int, int, int],
    cam_pos: Sequence[float],
    look_at: Sequence[float],
    title: str,
    subtitle: str = "",
    width: int = 960,
    height: int = 540,
    fov_deg: float = 62.0,
    sun_dir: Sequence[float] = (0.48, 0.72, -0.50),
    interior: bool = False,
    max_steps: int = 320,
    ambient_boost: float = 0.0,
) -> Image.Image:
    """Render a true 3D perspective voxel frame directly from .mca files with shadows, AO & glass."""
    x0, y0, z0, x1, y1, z1 = box
    vol, names = read_region_box(x0, y0, z0, x1, y1, z1)
    h, d, w = vol.shape

    colors = np.array([BLOCK_COLORS.get(nm, (190, 140, 190)) for nm in names], dtype=np.float32)
    is_air = np.array([nm == "minecraft:air" for nm in names], dtype=bool)
    is_trans = np.array([_is_transparent(nm) for nm in names], dtype=bool)
    is_emissive = np.array([_is_emissive(nm) for nm in names], dtype=bool)
    occludes = np.array([not _is_non_occluding(nm) for nm in names], dtype=bool)

    cam_w = _nudge_camera_to_air(vol, names, x0, y0, z0, cam_pos, look_at)
    cam_l = cam_w - np.array([x0, y0, z0], dtype=np.float64)
    tgt_l = np.array(look_at, dtype=np.float64) - np.array([x0, y0, z0], dtype=np.float64)

    fwd = tgt_l - cam_l
    fwd /= (np.linalg.norm(fwd) or 1.0)
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    aspect = width / float(height)
    tan_half = math.tan(math.radians(fov_deg * 0.5))
    us = np.linspace(-1.0, 1.0, width, dtype=np.float32) * (aspect * tan_half)
    vs = np.linspace(1.0, -1.0, height, dtype=np.float32) * tan_half
    uu, vv = np.meshgrid(us, vs)

    rd = (
        fwd[None, None, :].astype(np.float32)
        + uu[:, :, None] * right[None, None, :].astype(np.float32)
        + vv[:, :, None] * up[None, None, :].astype(np.float32)
    )
    rd /= np.maximum(np.linalg.norm(rd, axis=2, keepdims=True), 1e-6)
    rd_flat = rd.reshape(-1, 3)
    n_rays = rd_flat.shape[0]

    # Sky background gradient (warm Elazığ horizon -> crisp azure zenith)
    ry_sky = np.clip(rd_flat[:, 1], -0.2, 1.0)
    t_sky = np.clip((ry_sky + 0.05) / 0.85, 0.0, 1.0)[:, None]
    horizon_col = np.array([224.0, 236.0, 248.0], dtype=np.float32)
    zenith_col = np.array([82.0, 146.0, 218.0], dtype=np.float32)
    if interior:
        horizon_col = np.array([164.0, 184.0, 206.0], dtype=np.float32)
        zenith_col = np.array([112.0, 148.0, 192.0], dtype=np.float32)
    sky_rgb = horizon_col * (1.0 - t_sky) + zenith_col * t_sky

    # Advance rays into bounding box if camera is outside box
    ox = np.full(n_rays, cam_l[0], dtype=np.float32)
    oy = np.full(n_rays, cam_l[1], dtype=np.float32)
    oz = np.full(n_rays, cam_l[2], dtype=np.float32)
    dx = rd_flat[:, 0]; dy = rd_flat[:, 1]; dz = rd_flat[:, 2]

    # Ray-AABB intersection to start inside [0, w] x [0, h] x [0, d]
    inv_dx = np.where(np.abs(dx) > 1e-6, 1.0 / dx, 1e9)
    inv_dy = np.where(np.abs(dy) > 1e-6, 1.0 / dy, 1e9)
    inv_dz = np.where(np.abs(dz) > 1e-6, 1.0 / dz, 1e9)
    tx1, tx2 = (0.001 - ox) * inv_dx, (w - 0.001 - ox) * inv_dx
    ty1, ty2 = (0.001 - oy) * inv_dy, (h - 0.001 - oy) * inv_dy
    tz1, tz2 = (0.001 - oz) * inv_dz, (d - 0.001 - oz) * inv_dz
    tmin = np.maximum(np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2)), np.minimum(tz1, tz2))
    tmax = np.minimum(np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2)), np.maximum(tz1, tz2))
    t_start = np.maximum(0.0, tmin)
    valid_aabb = (tmax > t_start) & (tmax > 0.0)

    px0 = ox + dx * (t_start + 0.001)
    py0 = oy + dy * (t_start + 0.001)
    pz0 = oz + dz * (t_start + 0.001)

    ix = np.clip(np.floor(px0).astype(np.int32), 0, w - 1)
    iy = np.clip(np.floor(py0).astype(np.int32), 0, h - 1)
    iz = np.clip(np.floor(pz0).astype(np.int32), 0, d - 1)
    sx = np.where(dx >= 0, 1, -1).astype(np.int32)
    sy = np.where(dy >= 0, 1, -1).astype(np.int32)
    sz = np.where(dz >= 0, 1, -1).astype(np.int32)
    tdx = np.abs(inv_dx)
    tdy = np.abs(inv_dy)
    tdz = np.abs(inv_dz)
    tmx = np.where(np.abs(dx) > 1e-6, ((ix + (sx > 0).astype(np.int32)) - px0) * inv_dx, 1e9).astype(np.float32)
    tmy = np.where(np.abs(dy) > 1e-6, ((iy + (sy > 0).astype(np.int32)) - py0) * inv_dy, 1e9).astype(np.float32)
    tmz = np.where(np.abs(dz) > 1e-6, ((iz + (sz > 0).astype(np.int32)) - pz0) * inv_dz, 1e9).astype(np.float32)

    acc_rgb = np.zeros((n_rays, 3), dtype=np.float32)
    trans = np.ones(n_rays, dtype=np.float32)
    hit_flag = np.zeros(n_rays, dtype=bool)
    hit_gid = np.zeros(n_rays, dtype=np.uint16)
    hit_ix = np.zeros(n_rays, dtype=np.int32)
    hit_iy = np.zeros(n_rays, dtype=np.int32)
    hit_iz = np.zeros(n_rays, dtype=np.int32)
    hit_axis = np.zeros(n_rays, dtype=np.int8)
    hit_sign = np.zeros(n_rays, dtype=np.int8)
    hit_t = np.zeros(n_rays, dtype=np.float32)
    last_trans_gid = np.zeros(n_rays, dtype=np.uint16)

    # Check if starting voxel itself is solid/opaque
    active = np.nonzero(valid_aabb)[0].astype(np.int32)
    cur_t = t_start.astype(np.float32)
    cur_axis = np.full(n_rays, 1, dtype=np.int8)
    cur_sign = np.full(n_rays, -1, dtype=np.int8)

    for step in range(max_steps):
        if active.size == 0:
            break
        ax_i = ix[active]; ay_i = iy[active]; az_i = iz[active]
        gids = vol[ay_i, az_i, ax_i]

        non_air = ~is_air[gids]
        if non_air.any():
            na_idx = active[non_air]
            na_g = gids[non_air]
            tr_m = is_trans[na_g]

            # Handle semi-transparent glass/water
            if tr_m.any():
                tg_idx = na_idx[tr_m]
                tg_g = na_g[tr_m]
                new_pane = tg_g != last_trans_gid[tg_idx]
                if new_pane.any():
                    np_i = tg_idx[new_pane]
                    np_g = tg_g[new_pane]
                    alpha = np.where(np.array([names[int(g)] == "minecraft:water" for g in np_g]), 0.46, 0.34).astype(np.float32)
                    acc_rgb[np_i] += (trans[np_i] * alpha)[:, None] * colors[np_g]
                    trans[np_i] *= (1.0 - alpha)
                last_trans_gid[tg_idx] = tg_g

            # Handle opaque hit
            op_m = ~tr_m
            if op_m.any():
                op_i = na_idx[op_m]
                hit_flag[op_i] = True
                hit_gid[op_i] = na_g[op_m]
                hit_ix[op_i] = ix[op_i]
                hit_iy[op_i] = iy[op_i]
                hit_iz[op_i] = iz[op_i]
                hit_axis[op_i] = cur_axis[op_i]
                hit_sign[op_i] = cur_sign[op_i]
                hit_t[op_i] = cur_t[op_i]
                # Remove hit rays from active
                keep_all = np.ones(active.size, dtype=bool)
                non_air_pos = np.nonzero(non_air)[0]
                keep_all[non_air_pos[op_m]] = False
                active = active[keep_all]
                if active.size == 0:
                    break
        else:
            last_trans_gid[active] = 0

        # Also retire rays whose transmittance dropped low
        still_vis = trans[active] > 0.08
        if not still_vis.all():
            active = active[still_vis]
            if active.size == 0:
                break

        # Advance DDA step
        ax = tmx[active]; ay = tmy[active]; az = tmz[active]
        step_x = (ax <= ay) & (ax <= az)
        step_y = (~step_x) & (ay <= az)
        step_z = (~step_x) & (~step_y)

        if step_x.any():
            xi = active[step_x]
            cur_t[xi] = tmx[xi]
            ix[xi] += sx[xi]
            tmx[xi] += tdx[xi]
            cur_axis[xi] = 0
            cur_sign[xi] = sx[xi]
        if step_y.any():
            yi = active[step_y]
            cur_t[yi] = tmy[yi]
            iy[yi] += sy[yi]
            tmy[yi] += tdy[yi]
            cur_axis[yi] = 1
            cur_sign[yi] = sy[yi]
        if step_z.any():
            zi = active[step_z]
            cur_t[zi] = tmz[zi]
            iz[zi] += sz[zi]
            tmz[zi] += tdz[zi]
            cur_axis[zi] = 2
            cur_sign[zi] = sz[zi]

        inb = (ix[active] >= 0) & (ix[active] < w) & (iy[active] >= 0) & (iy[active] < h) & (iz[active] >= 0) & (iz[active] < d)
        active = active[inb]

    # Shade hits
    final_rgb = acc_rgb + trans[:, None] * sky_rgb
    hi = np.nonzero(hit_flag)[0]
    if hi.size:
        gx = hit_ix[hi]; gy = hit_iy[hi]; gz = hit_iz[hi]
        ax_h = hit_axis[hi]; sg_h = hit_sign[hi]; tt = hit_t[hi]
        gids = hit_gid[hi]

        # Exact world-local hit point for micro-textures & shadow origin
        hp_x = px0[hi] + dx[hi] * (tt - t_start[hi])
        hp_y = py0[hi] + dy[hi] * (tt - t_start[hi])
        hp_z = pz0[hi] + dz[hi] * (tt - t_start[hi])
        fx_u = hp_x - np.floor(hp_x)
        fy_u = hp_y - np.floor(hp_y)
        fz_u = hp_z - np.floor(hp_z)
        fu = np.where(ax_h == 0, fz_u, fx_u)
        fv = np.where(ax_h == 1, fz_u, fy_u)

        base = _apply_micro_texture(colors[gids], names, gids, ax_h, sg_h, fu, fv)

        # Hit normal pointing back toward camera
        nx = np.where(ax_h == 0, -sg_h, 0).astype(np.int32)
        ny = np.where(ax_h == 1, -sg_h, 0).astype(np.int32)
        nz = np.where(ax_h == 2, -sg_h, 0).astype(np.int32)

        # Fast voxel Ambient Occlusion (4 orthogonal neighbors on face tangent plane)
        px_adj = np.clip(gx + nx, 0, w - 1)
        py_adj = np.clip(gy + ny, 0, h - 1)
        pz_adj = np.clip(gz + nz, 0, d - 1)
        occ_cnt = np.zeros(hi.size, dtype=np.float32)
        for da in (-1, 1):
            # Tangent 1
            t1x = np.clip(px_adj + np.where(ax_h == 0, 0, da), 0, w - 1)
            t1y = np.clip(py_adj + np.where(ax_h == 1, 0, np.where(ax_h == 0, da, 0)), 0, h - 1)
            t1z = np.clip(pz_adj + np.where(ax_h == 2, 0, np.where(ax_h == 1, da, 0)), 0, d - 1)
            occ_cnt += occludes[vol[t1y, t1z, t1x]].astype(np.float32)
            # Tangent 2
            t2x = np.clip(px_adj + np.where(ax_h == 2, da, 0), 0, w - 1)
            t2y = np.clip(py_adj + np.where(ax_h == 2, da, np.where(ax_h == 1, 0, da)), 0, h - 1)
            t2z = np.clip(pz_adj + np.where(ax_h == 0, da, 0), 0, d - 1)
            occ_cnt += occludes[vol[t2y, t2z, t2x]].astype(np.float32)
        ao = np.clip(1.0 - occ_cnt * 0.055, 0.72, 1.0)

        sun_v = np.asarray(sun_dir, dtype=np.float32)
        sun_v /= (np.linalg.norm(sun_v) or 1.0)
        ndotl = nx * sun_v[0] + ny * sun_v[1] + nz * sun_v[2]

        if not interior:
            # Directional daylight + crisp ray-cast sun shadows
            face_shade = np.where(
                ny > 0, 1.04,
                np.where(ny < 0, 0.56, np.where(ndotl > 0.1, 0.88 + 0.14 * ndotl, 0.72)),
            )
            sh_ox = np.clip(gx + nx * 0.52 + 0.5, 0.05, w - 0.05)
            sh_oy = np.clip(gy + ny * 0.52 + 0.5, 0.05, h - 0.05)
            sh_oz = np.clip(gz + nz * 0.52 + 0.5, 0.05, d - 0.05)
            lit_face = ndotl > 0.05
            in_shadow = np.zeros(hi.size, dtype=bool)
            if lit_face.any():
                in_shadow[lit_face] = _cast_shadow_rays(
                    vol, occludes, sh_ox[lit_face], sh_oy[lit_face], sh_oz[lit_face], sun_v, max_steps=90
                )
            shade = face_shade * ao * np.where(in_shadow, 0.64, 1.0)
            shaded = base * shade[:, None]
            # Cool sky bounce in shadows
            if in_shadow.any():
                shaded[in_shadow] = shaded[in_shadow] * 0.94 + np.array([10.0, 14.0, 24.0])
            # Emissive glow even outdoors (lanterns, sea_lantern, shroomlight)
            em_m = is_emissive[gids]
            if em_m.any():
                shaded[em_m] = np.clip(base[em_m] * 1.15, 0, 255)
            # Subtle atmospheric aerial haze for depth
            fog = np.clip((tt - 110.0) / 380.0, 0.0, 0.24)[:, None]
            shaded = shaded * (1.0 - fog) + horizon_col[None, :] * fog
        else:
            # Warm indoor lighting from emissive light sources + generous bounce fill
            em_y, em_z, em_x = np.nonzero(is_emissive[vol])
            glow_boost = np.zeros(hi.size, dtype=np.float32)
            if em_y.size > 0:
                # Sample up to 64 closest light sources spread across interior
                stride = max(1, em_y.size // 48)
                ly = em_y[::stride].astype(np.float32)
                lz = em_z[::stride].astype(np.float32)
                lx = em_x[::stride].astype(np.float32)
                for j in range(ly.size):
                    dist2 = (hp_x - lx[j]) ** 2 + (hp_y - ly[j]) ** 2 + (hp_z - lz[j]) ** 2
                    glow_boost += 1.0 / (1.0 + dist2 * 0.012)
                glow_boost = np.clip(glow_boost * 0.22, 0.0, 0.42)
            face_shade = np.where(ny > 0, 1.02, np.where(ny < 0, 0.78, np.where(ndotl > 0, 0.94, 0.84)))
            shade = (0.72 + ambient_boost + glow_boost) * face_shade * ao
            shaded = base * shade[:, None] + (glow_boost * 24.0)[:, None] * np.array([1.0, 0.88, 0.68])
            em_m = is_emissive[gids]
            if em_m.any():
                shaded[em_m] = np.clip(base[em_m] * 1.18, 0, 255)

        final_rgb[hi] = acc_rgb[hi] + trans[hi, None] * np.clip(shaded, 0, 255)

    img = Image.fromarray(np.clip(final_rgb, 0, 255).astype(np.uint8).reshape(height, width, 3), "RGB")
    return _stamp_banner(img, title, subtitle)


def _stamp_banner(img: Image.Image, title: str, subtitle: str = "") -> Image.Image:
    dr = ImageDraw.Draw(img, "RGBA")
    f_t = _load_font(20, True)
    f_s = _load_font(13, False)
    bh = 44 if not subtitle else 54
    dr.rectangle([0, img.height - bh, img.width, img.height], fill=(32, 12, 18, 215))
    dr.rectangle([0, img.height - bh, 8, img.height], fill=(196, 38, 56, 255))
    dr.text((20, img.height - bh + 8), title, fill=(255, 255, 255, 255), font=f_t)
    if subtitle:
        dr.text((20, img.height - 22), subtitle, fill=(224, 214, 216, 255), font=f_s)
    return img


def render_topdown_native_patch(x0: int, z0: int, x1: int, z1: int, title: str, scene: dict) -> Image.Image:
    """Ultra-crisp 1:1 native resolution (1 block = 1 pixel) relief-shaded aerial map from .mca."""
    vol, names = read_region_box(x0, 56, z0, x1, 180, z1)
    h, d, w = vol.shape
    is_air = np.array([nm == "minecraft:air" for nm in names], dtype=bool)
    cols = np.array([BLOCK_COLORS.get(nm, (180, 120, 180)) for nm in names], dtype=np.float32)

    rev = (~is_air[vol])[::-1, :, :]
    first_from_top = np.argmax(rev, axis=0)
    top_y = (56 + h - 1) - first_from_top
    top_gid = vol[top_y - 56, np.arange(d)[:, None], np.arange(w)[None, :]]
    rgb = cols[top_gid]

    gy = np.zeros_like(top_y, dtype=np.float32)
    gx = np.zeros_like(top_y, dtype=np.float32)
    gy[1:-1, :] = (top_y[2:, :] - top_y[:-2, :]) * 0.5
    gx[:, 1:-1] = (top_y[:, 2:] - top_y[:, :-2]) * 0.5
    shade = np.clip(1.0 - (gx * 0.11 + gy * 0.11), 0.58, 1.24)
    im = Image.fromarray(np.clip(rgb * shade[:, :, None], 0, 255).astype(np.uint8), "RGB")

    # Resize nicely if very wide while keeping razor sharpness
    if im.width > 1600:
        nh = int(im.height * 1600 / im.width)
        im = im.resize((1600, nh), Image.NEAREST)
    sx_r = im.width / float(w)
    sz_r = im.height / float(d)

    dr = ImageDraw.Draw(im)
    f_l = _load_font(15, True)
    seen = set()
    for b in scene["buildings"]:
        lbl = b.get("hero_label")
        if not lbl or lbl in seen:
            continue
        bx, bz = b["obb"]["cx"], b["obb"]["cz"]
        if not (x0 <= bx <= x1 and z0 <= bz <= z1):
            continue
        seen.add(lbl)
        px = (bx - x0) * sx_r
        pz = (bz - z0) * sz_r
        dx_l, dy_l = 9, -9
        if lbl == "Rektorluk":
            dx_l, dy_l = -82, 10
        elif lbl == "Daire Baskanliklari":
            dx_l, dy_l = 9, 12
        dr.ellipse([px - 5, pz - 5, px + 5, pz + 5], fill=(220, 38, 48), outline=(255, 255, 255), width=2)
        dr.text((px + dx_l, pz + dy_l), lbl, fill=(255, 255, 255), stroke_width=3, stroke_fill=(15, 18, 22), font=f_l)

    return _stamp_banner(im, title, f"Koordinat Alani: X=[{x0}..{x1}], Z=[{z0}..{z1}] | Olcek: 1.5 blok = 1 metre")


def _library_interior_pole(b: dict) -> Tuple[int, int]:
    pts = b["poly"]
    xs = [p[0] for p in pts]; zs = [p[1] for p in pts]
    bx0, bz0 = int(math.floor(min(xs))) - 2, int(math.floor(min(zs))) - 2
    w, h = int(math.ceil(max(xs))) + 2 - bx0 + 1, int(math.ceil(max(zs))) + 2 - bz0 + 1
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([(p[0] - bx0, p[1] - bz0) for p in pts], fill=255)
    er2 = binary_erosion(np.asarray(im) > 0, iterations=2, border_value=0)
    edt = distance_transform_edt(er2)
    iz, ix = np.unravel_index(np.argmax(edt), edt.shape)
    return bx0 + int(ix), bz0 + int(iz)


def _render_job(job: dict) -> str:
    t0 = time.time()
    out_path = os.path.join(ART_DIR, job["file"])
    if job["type"] == "single":
        im = render_perspective(**job["kwargs"])
        im.save(out_path)
    elif job["type"] == "duo":
        im1 = render_perspective(**job["top"])
        im2 = render_perspective(**job["bottom"])
        combo = Image.new("RGB", (max(im1.width, im2.width), im1.height + im2.height + 6), (22, 24, 28))
        combo.paste(im1, (0, 0))
        combo.paste(im2, (0, im1.height + 6))
        combo.save(out_path)
    elif job["type"] == "maps":
        im1 = render_topdown_native_patch(*job["east"])
        im2 = render_topdown_native_patch(*job["west"])
        tw = max(im1.width, im2.width)
        combo = Image.new("RGB", (tw, im1.height + im2.height + 10), (20, 22, 26))
        combo.paste(im1, ((tw - im1.width) // 2, 0))
        combo.paste(im2, ((tw - im2.width) // 2, im1.height + 10))
        combo.save(out_path)
    print(f"  [{job['file']}] done in {time.time() - t0:.1f}s")
    return job["file"]


def build_jobs(scene: dict) -> List[dict]:
    def find_b(nm: str) -> dict:
        return next(x for x in scene["buildings"] if x["name"] == nm)

    b_lib = find_b("Merkez Kutuphane")
    lib_cx, lib_cz = _library_interior_pole(b_lib)
    b_akm = find_b("Ataturk Kultur Merkezi")
    akm_ang = b_akm["obb"]["angle"]
    ca, sa = math.cos(akm_ang), math.sin(akm_ang)
    fx, fz = b_akm["front_dir"]
    if (-sa * fx + ca * fz) < 0:
        ca, sa = -ca, -sa
    def akm_pt(u, v, dy):
        return (
            b_akm["obb"]["cx"] + u * ca - v * sa,
            b_akm["y_base"] + dy,
            b_akm["obb"]["cz"] + u * sa + v * ca,
        )

    jobs = [
        # 1. Rektörlük + Portico + Flags + Teleport Hub
        {
            "file": "shot_01_rektorluk_meydan.png",
            "type": "single",
            "kwargs": dict(
                box=(1370, 68, 25, 1650, 130, 165),
                cam_pos=(1416, 102, 42),
                look_at=(1462, 84, 114),
                title="Rektorluk Binasi, Toren Meydani ve Isinlanma Kosku",
                subtitle="6 sutunlu mermer portik, Turk ve Firat bayraklari, 9 dugmeli Teleport Hub  |  /tp @p 1451 76 69",
                sun_dir=(-0.40, 0.72, -0.56),
            ),
        },
        # 2. Ana Giriş Takı
        {
            "file": "shot_02_ana_giris_taki.png",
            "type": "single",
            "kwargs": dict(
                box=(1895, 66, 115, 2005, 110, 210),
                cam_pos=(1988, 84, 178),
                look_at=(1938, 82, 156),
                title="Ana Giris Taki (Rektorluk Kampusu Kapisi)",
                subtitle="Kuvars ve bordo anitsal kemer, guvenlik kulubeleri, cift seritli bulvar  |  X=1940, Y=73, Z=158",
                sun_dir=(0.45, 0.72, -0.52),
            ),
        },
        # 3. Murad Camii & Courtyard
        {
            "file": "shot_03_murad_camii_dis.png",
            "type": "single",
            "kwargs": dict(
                box=(870, 72, -260, 1015, 152, -105),
                cam_pos=(1004, 128, -242),
                look_at=(936, 98, -154),
                title="Firat Universitesi Murad Camii ve Sadirvanli Avlu",
                subtitle="Kursun ana kubbe, 4 yarim kubbe, cift serefeli 2 minare ve sekizgen sadirvan  |  /tp @p 987 80 -166",
                sun_dir=(0.50, 0.68, -0.53),
            ),
        },
        # 4. Merkez Kütüphane Exterior
        {
            "file": "shot_04_kutuphane_dis.png",
            "type": "single",
            "kwargs": dict(
                box=(610, 74, -345, 810, 132, -165),
                cam_pos=(795, 122, -330),
                look_at=(696, 92, -248),
                title="Merkez Kutuphane Binasi",
                subtitle="L-planli cam giydirme cephe, bordo giris sacagi ve merkezi cam tavan  |  /tp @p 756 83 -292",
                sun_dir=(0.52, 0.72, -0.46),
            ),
        },
        # 5. Fırat Üniversitesi Hastanesi + Helipad + Acil Servis
        {
            "file": "shot_05_hastane_helipad.png",
            "type": "single",
            "kwargs": dict(
                box=(1735, 72, -685, 2095, 190, -280),
                cam_pos=(1748, 178, -320),
                look_at=(1920, 102, -552),
                title="Firat Universitesi Hastanesi ve Tip Kompleksi",
                subtitle="7 katli beyaz-mavi hastane bloklari, Acil Servis girisi ve cati Helipad (H)  |  /tp @p 1813 82 -462",
                sun_dir=(-0.45, 0.74, 0.48),
                max_steps=640,
            ),
        },
        # 6. Teknokent + Solar Farm (2-panel)
        {
            "file": "shot_06_teknokent_ges.png",
            "type": "duo",
            "top": dict(
                box=(-1880, 112, -630, -1630, 175, -455),
                cam_pos=(-1665, 160, -472),
                look_at=(-1758, 132, -568),
                title="Firat Teknokent ve Ar-Ge Yerleskesi",
                subtitle="Antrasit-cam cepheler, isikli dikey paneller ve cati gunes panelleri  |  /tp @p -1759 125 -530",
                width=960, height=440,
                sun_dir=(0.45, 0.70, 0.55),
            ),
            "bottom": dict(
                box=(-880, 100, -595, -565, 145, -365),
                cam_pos=(-590, 140, -395),
                look_at=(-720, 110, -486),
                title="Kampus Gunes Enerji Santrali (GES)",
                subtitle="Guney yonlu egimli fotovoltaik panel dizileri ve cevre citleri  |  X=-719, Y=109, Z=-486",
                width=960, height=440,
                sun_dir=(0.42, 0.74, 0.52),
            ),
        },
        # 7. AKM + Mimarlık/Mühendislik (2-panel)
        {
            "file": "shot_07_muhendislik_mimarlik.png",
            "type": "duo",
            "top": dict(
                box=(-285, 68, 700, -90, 128, 880),
                cam_pos=(-258, 110, 718),
                look_at=(-173, 86, 796),
                title="Ataturk Kultur Merkezi (Dis Cephe)",
                subtitle="Dikey beyaz tas kanatlar, genis cam fuaye ve bordo sacak  |  /tp @p -206 80 751",
                width=960, height=440,
                sun_dir=(-0.48, 0.70, -0.52),
            ),
            "bottom": dict(
                box=(40, 68, 470, 390, 138, 790),
                cam_pos=(60, 132, 510),
                look_at=(222, 84, 635),
                title="Mimarlik Fakultesi ve Muhendislik Yerleskesi",
                subtitle="Modern beton-cam atolye mimarisi ve cati aydinlatmalari  |  /tp @p 120 76 585",
                width=960, height=440,
                sun_dir=(-0.50, 0.72, -0.48),
                max_steps=600,
            ),
        },
        # 8. Spor Salonu + Stadyum (2-panel)
        {
            "file": "shot_08_spor_stadyum.png",
            "type": "duo",
            "top": dict(
                box=(285, 80, -855, 530, 148, -625),
                cam_pos=(515, 138, -640),
                look_at=(390, 98, -756),
                title="Cok Amacli Spor Salonu",
                subtitle="Bordo kirisli tonoz cati, ust serit camlar ve genis otopark  |  /tp @p 489 89 -706",
                width=960, height=440,
                sun_dir=(0.50, 0.72, 0.48),
            ),
            "bottom": dict(
                box=(-1090, 74, 690, -720, 160, 1030),
                cam_pos=(-748, 152, 1008),
                look_at=(-918, 86, 856),
                title="Kampus Stadyumu ve Atletizm Pisti",
                subtitle="Kirmizi kosu pisti, cizgili cim saha, kapali tribun ve projektor kuleleri  |  X=-918, Y=81, Z=858",
                width=960, height=440,
                sun_dir=(0.48, 0.70, 0.52),
                max_steps=600,
            ),
        },
        # 9. Kültür Park + Fen Fakültesi
        {
            "file": "shot_09_kultur_park.png",
            "type": "single",
            "kwargs": dict(
                box=(1340, 72, -370, 1595, 128, -110),
                cam_pos=(1578, 114, -126),
                look_at=(1482, 82, -214),
                title="Kultur Park Sus Havuzu, Cardaklar ve Agaclandirma",
                subtitle="Ortada aydinlatmali fiskiye, 4 ahsap cardak, granit yollar ve Elazig agaclari  |  X=1499, Y=78, Z=-197",
                sun_dir=(0.48, 0.72, 0.50),
            ),
        },
        # 10. Interior — Rektörlük Atrium
        {
            "file": "shot_10_ic_rektorluk.png",
            "type": "single",
            "kwargs": dict(
                box=(1395, 74, 100, 1525, 104, 138),
                cam_pos=(1447, 78.5, 108),
                look_at=(1462, 81.0, 126),
                title="Ic Mekan — Rektorluk Binasi Atriyumu",
                subtitle="Mermer zemin, kirmizi hali yolu, karsilama bankosu, avize ve cift katli bosluk",
                fov_deg=74.0,
                interior=True,
                ambient_boost=0.06,
                max_steps=120,
            ),
        },
        # 11. Interior — Murad Camii Harim (realistic player eye height looking up under chandelier!)
        {
            "file": "shot_11_ic_murad_camii.png",
            "type": "single",
            "kwargs": dict(
                box=(908, 78, -174, 965, 130, -124),
                cam_pos=(936, 81.8, -166),
                look_at=(935, 84.5, -135),
                title="Ic Mekan — Murad Camii Harim Alani",
                subtitle="Turkuaz-altin saflar, altin mihrap, ahsap minber, aski avize ve vitray pencereler",
                fov_deg=76.0,
                interior=True,
                ambient_boost=0.05,
                max_steps=120,
            ),
        },
        # 12. Interior — Merkez Kütüphane Atrium & Bookshelves
        {
            "file": "shot_12_ic_kutuphane.png",
            "type": "single",
            "kwargs": dict(
                box=(644, 80, -310, 752, 114, -195),
                cam_pos=(lib_cx - 7.5, 86.0, lib_cz - 7.5),
                look_at=(lib_cx + 4.0, 88.5, lib_cz + 5.0),
                title="Ic Mekan — Merkez Kutuphane Atriyumu ve Kitapliklar",
                subtitle="4 katli isikli okuma atriyumu, fenerli calisma masalari, cam balkonlar ve kitaplik raflari",
                fov_deg=75.0,
                interior=True,
                ambient_boost=0.06,
                max_steps=140,
            ),
        },
        # 13. Interior — AKM Auditorium + Spor Salonu Court (2-panel)
        {
            "file": "shot_13_ic_akm_spor.png",
            "type": "duo",
            "top": dict(
                box=(-232, 76, 758, -128, 102, 842),
                cam_pos=akm_pt(0.0, 18.0, 13.0),
                look_at=akm_pt(0.0, -14.0, 5.0),
                title="Ic Mekan — Ataturk Kultur Merkezi Konferans Salonu",
                subtitle="9 kademeli kirmizi koltuk sirasi, orta hali koridor, ahsap sahne ve kadife perdeler",
                width=960, height=440,
                fov_deg=74.0,
                interior=True,
                ambient_boost=0.08,
                max_steps=120,
            ),
            "bottom": dict(
                box=(314, 86, -830, 464, 124, -680),
                cam_pos=(352, 101.0, -778),
                look_at=(388, 95.0, -754),
                title="Ic Mekan — Cok Amacli Spor Salonu Arenasi",
                subtitle="Genis ahsap basketbol sahasi, 8 kademeli bordo-beyaz tribunler ve asili skorboard",
                width=960, height=440,
                fov_deg=74.0,
                interior=True,
                ambient_boost=0.08,
                max_steps=160,
            ),
        },
        # 14. Native 1:1 zoomed East + West campus aerial maps (clean label margins)
        {
            "file": "shot_14_zoomed_maps.png",
            "type": "maps",
            "east": (
                260, -860, 2240, 280,
                "Yakin Plan — Dogu ve Merkez Yerleske (1:1 Blok Cozunurlugu)",
                scene,
            ),
            "west": (
                -1900, -640, 520, 1150,
                "Yakin Plan — Bati ve Guney Yerleske (Teknokent, GES, Muhendislik, Stadyum)",
                scene,
            ),
        },
    ]
    return jobs


def main() -> None:
    t0 = time.time()
    os.makedirs(ART_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "scene.json"), "r", encoding="utf-8") as f:
        scene = json.load(f)

    jobs = build_jobs(scene)
    # Allow selective re-render by filename via CLI args
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        jobs = [j for j in jobs if j["file"] in wanted]
    print(f"Rendering {len(jobs)} high-detail showcase images using 4 workers...")

    with mp.Pool(processes=4) as pool:
        for _ in pool.imap_unordered(_render_job, jobs):
            pass

    print(f"ALL {len(jobs)} SHOWCASE RENDERS COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
