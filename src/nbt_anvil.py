#!/usr/bin/env python3
"""Fast pure-Python + NumPy Minecraft Java 1.20.4 (DataVersion 3700) NBT & Anvil (.mca) writer."""

import gzip
import io
import json
import os
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DATA_VERSION = 3700
MIN_Y = -64
MAX_Y = 319
MIN_SECTION_Y = -4
MAX_SECTION_Y = 19  # inclusive (24 sections total)

# NBT tag IDs
TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12


@dataclass(frozen=True)
class Byte:
    value: int


@dataclass(frozen=True)
class Short:
    value: int


@dataclass(frozen=True)
class Int:
    value: int


@dataclass(frozen=True)
class Long:
    value: int


@dataclass(frozen=True)
class Float:
    value: float


@dataclass(frozen=True)
class Double:
    value: float


@dataclass(frozen=True)
class ByteArray:
    data: bytes


@dataclass(frozen=True)
class IntArray:
    values: Sequence[int]


@dataclass(frozen=True)
class LongArray:
    data: bytes  # pre-packed big-endian >i8 bytes or sequence of ints


@dataclass(frozen=True)
class TagList:
    elem_type: int
    items: Sequence[object]


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def _tag_type(val) -> int:
    if isinstance(val, bool) or isinstance(val, Byte):
        return TAG_BYTE
    if isinstance(val, Short):
        return TAG_SHORT
    if isinstance(val, Int) or isinstance(val, int):
        return TAG_INT
    if isinstance(val, Long):
        return TAG_LONG
    if isinstance(val, Float):
        return TAG_FLOAT
    if isinstance(val, Double) or isinstance(val, float):
        return TAG_DOUBLE
    if isinstance(val, ByteArray):
        return TAG_BYTE_ARRAY
    if isinstance(val, str):
        return TAG_STRING
    if isinstance(val, TagList) or isinstance(val, list):
        return TAG_LIST
    if isinstance(val, dict):
        return TAG_COMPOUND
    if isinstance(val, IntArray):
        return TAG_INT_ARRAY
    if isinstance(val, LongArray):
        return TAG_LONG_ARRAY
    raise TypeError(f"Unsupported NBT value type: {type(val)!r}")


def _write_payload(out: List[bytes], t: int, val) -> None:
    if t == TAG_BYTE:
        v = int(val.value if isinstance(val, Byte) else val)
        out.append(struct.pack(">b", v))
    elif t == TAG_SHORT:
        out.append(struct.pack(">h", int(val.value)))
    elif t == TAG_INT:
        v = int(val.value if isinstance(val, Int) else val)
        out.append(struct.pack(">i", v))
    elif t == TAG_LONG:
        out.append(struct.pack(">q", int(val.value)))
    elif t == TAG_FLOAT:
        out.append(struct.pack(">f", float(val.value)))
    elif t == TAG_DOUBLE:
        v = float(val.value if isinstance(val, Double) else val)
        out.append(struct.pack(">d", v))
    elif t == TAG_BYTE_ARRAY:
        d = val.data
        out.append(struct.pack(">i", len(d)))
        out.append(d)
    elif t == TAG_STRING:
        out.append(_pack_string(val))
    elif t == TAG_LIST:
        if isinstance(val, TagList):
            et = val.elem_type
            items = val.items
        else:
            items = val
            et = _tag_type(items[0]) if items else TAG_END
        out.append(struct.pack(">bi", et, len(items)))
        for item in items:
            _write_payload(out, et, item)
    elif t == TAG_COMPOUND:
        for k, v in val.items():
            vt = _tag_type(v)
            out.append(struct.pack(">B", vt))
            out.append(_pack_string(k))
            _write_payload(out, vt, v)
        out.append(b"\x00")
    elif t == TAG_INT_ARRAY:
        arr = np.asarray(val.values, dtype=">i4")
        out.append(struct.pack(">i", arr.size))
        out.append(arr.tobytes())
    elif t == TAG_LONG_ARRAY:
        if isinstance(val.data, (bytes, bytearray, memoryview)):
            raw = bytes(val.data)
            n = len(raw) // 8
            out.append(struct.pack(">i", n))
            out.append(raw)
        else:
            arr = np.asarray(val.data, dtype=">i8")
            out.append(struct.pack(">i", arr.size))
            out.append(arr.tobytes())
    else:
        raise ValueError(f"Unknown NBT tag type {t}")


def dumps_nbt(root: dict, root_name: str = "") -> bytes:
    """Serialize a root compound dictionary to uncompressed NBT bytes."""
    out: List[bytes] = [struct.pack(">B", TAG_COMPOUND), _pack_string(root_name)]
    _write_payload(out, TAG_COMPOUND, root)
    return b"".join(out)


def parse_block_state(spec: str) -> dict:
    """Convert 'minecraft:oak_leaves[persistent=true]' into NBT block state compound."""
    if "[" in spec and spec.endswith("]"):
        name, prop_str = spec[:-1].split("[", 1)
        props = {}
        for part in prop_str.split(","):
            k, v = part.split("=", 1)
            props[k.strip()] = v.strip()
        return {"Name": name, "Properties": props}
    return {"Name": spec}


def pack_indices_116(values: np.ndarray, bits: int) -> bytes:
    """Pack 1D uint64 array into Minecraft 1.16+ non-spanning big-endian signed long array bytes."""
    flat = np.asarray(values, dtype=np.uint64).ravel()
    per_long = 64 // bits
    n_vals = flat.size
    n_longs = (n_vals + per_long - 1) // per_long
    padded = np.zeros(n_longs * per_long, dtype=np.uint64)
    padded[:n_vals] = flat
    mat = padded.reshape(n_longs, per_long)
    longs = np.zeros(n_longs, dtype=np.uint64)
    for j in range(per_long):
        longs |= mat[:, j] << np.uint64(j * bits)
    return longs.astype(">u8").tobytes()


def make_block_state_section(
    section_blocks_yzx: np.ndarray,
    palette_entries: List[dict],
) -> dict:
    """Build NBT `block_states` compound from a [16, 16, 16] uint16 array in (Y, Z, X) order."""
    uniq, inv = np.unique(section_blocks_yzx, return_inverse=True)
    if uniq.size == 1:
        return {"palette": TagList(TAG_COMPOUND, [palette_entries[int(uniq[0])]])}
    pal_nbt = [palette_entries[int(gid)] for gid in uniq]
    bits = max(4, (len(pal_nbt) - 1).bit_length())
    packed = pack_indices_116(inv.astype(np.uint64), bits)
    return {
        "palette": TagList(TAG_COMPOUND, pal_nbt),
        "data": LongArray(packed),
    }


def make_uniform_section_nbt(sy: int, block_entry: dict, biome: str = "minecraft:plains") -> dict:
    return {
        "Y": Byte(sy),
        "block_states": {"palette": TagList(TAG_COMPOUND, [block_entry])},
        "biomes": {"palette": TagList(TAG_STRING, [biome])},
    }


def make_sign_block_entity(
    x: int,
    y: int,
    z: int,
    lines: Sequence[str],
    color: str = "white",
    glowing: bool = True,
) -> dict:
    """Create a valid Minecraft 1.20.4 sign block entity NBT dict."""
    padded = list(lines[:4]) + [""] * max(0, 4 - len(lines))
    front_msgs = [json.dumps({"text": str(ln)}, ensure_ascii=False) for ln in padded]
    back_msgs = ['{"text":""}'] * 4
    return {
        "id": "minecraft:sign",
        "x": Int(x),
        "y": Int(y),
        "z": Int(z),
        "keepPacked": Byte(0),
        "is_waxed": Byte(1),
        "front_text": {
            "has_glowing_text": Byte(1 if glowing else 0),
            "color": color,
            "messages": TagList(TAG_STRING, front_msgs),
        },
        "back_text": {
            "has_glowing_text": Byte(0),
            "color": "black",
            "messages": TagList(TAG_STRING, back_msgs),
        },
    }


def make_command_block_entity(x: int, y: int, z: int, command: str) -> dict:
    """Create a valid Minecraft 1.20.4 impulse command block entity NBT dict."""
    return {
        "id": "minecraft:command_block",
        "x": Int(x),
        "y": Int(y),
        "z": Int(z),
        "keepPacked": Byte(0),
        "Command": command,
        "auto": Byte(0),
        "powered": Byte(0),
        "conditionMet": Byte(0),
        "TrackOutput": Byte(0),
        "SuccessCount": Int(0),
        "UpdateLastExecution": Byte(1),
    }


class BlockPalette:
    """Global block-state ID registry for a builder / worker process."""

    def __init__(self) -> None:
        self.spec_to_id: Dict[str, int] = {}
        self.id_to_spec: List[str] = []
        self.entries: List[dict] = []
        self.is_air: List[bool] = []
        self.is_fluid: List[bool] = []
        self.is_leaf: List[bool] = []
        self.is_motion_blocking: List[bool] = []
        # Reserve ID 0 as air
        self.get("minecraft:air")

    def get(self, spec: str) -> int:
        gid = self.spec_to_id.get(spec)
        if gid is not None:
            return gid
        gid = len(self.id_to_spec)
        self.spec_to_id[spec] = gid
        self.id_to_spec.append(spec)
        self.entries.append(parse_block_state(spec))
        base = spec.split("[", 1)[0]
        air = base in ("minecraft:air", "minecraft:cave_air", "minecraft:void_air")
        fluid = base in ("minecraft:water", "minecraft:lava")
        leaf = base.endswith("_leaves")
        non_blocking = air or base in (
            "minecraft:short_grass",
            "minecraft:tall_grass",
            "minecraft:fern",
            "minecraft:poppy",
            "minecraft:dandelion",
            "minecraft:orange_tulip",
            "minecraft:white_tulip",
            "minecraft:red_tulip",
            "minecraft:pink_tulip",
            "minecraft:oxeye_daisy",
            "minecraft:cornflower",
            "minecraft:azure_bluet",
            "minecraft:allium",
            "minecraft:rose_bush",
            "minecraft:lilac",
            "minecraft:peony",
            "minecraft:dead_bush",
            "minecraft:red_carpet",
            "minecraft:cyan_carpet",
            "minecraft:light_blue_carpet",
            "minecraft:white_carpet",
            "minecraft:gray_carpet",
            "minecraft:blue_carpet",
            "minecraft:yellow_carpet",
            "minecraft:green_carpet",
            "minecraft:torch",
            "minecraft:wall_torch",
            "minecraft:oak_sign",
            "minecraft:oak_wall_sign",
            "minecraft:spruce_wall_sign",
            "minecraft:birch_wall_sign",
            "minecraft:dark_oak_wall_sign",
            "minecraft:stone_button",
            "minecraft:oak_button",
            "minecraft:rail",
            "minecraft:lever",
            "minecraft:red_banner",
            "minecraft:white_banner",
            "minecraft:red_wall_banner",
            "minecraft:white_wall_banner",
        )
        self.is_air.append(air)
        self.is_fluid.append(fluid)
        self.is_leaf.append(leaf)
        self.is_motion_blocking.append(not non_blocking)
        return gid


def compute_heightmaps_from_chunk(
    chunk_yzx: np.ndarray,
    y_start: int,
    palette: BlockPalette,
) -> dict:
    """
    Compute the 4 heightmaps for a [H, 16, 16] uint16 chunk slice (Y, Z, X) covering y_start..y_start+H-1.
    Values below y_start are assumed solid (stone/deepslate/bedrock).
    Returns NBT Heightmaps compound with 37-long arrays (9-bit packed).
    """
    h = chunk_yzx.shape[0]
    air_lut = np.asarray(palette.is_air, dtype=bool)
    fluid_lut = np.asarray(palette.is_fluid, dtype=bool)
    leaf_lut = np.asarray(palette.is_leaf, dtype=bool)
    mb_lut = np.asarray(palette.is_motion_blocking, dtype=bool)

    def highest_y_plus_1(mask_yzx: np.ndarray) -> np.ndarray:
        # Reverse along Y axis to find first True from top
        rev = mask_yzx[::-1, :, :]
        any_hit = rev.any(axis=0)
        first_from_top = np.argmax(rev, axis=0)
        y_top = (y_start + h - 1) - first_from_top
        y_top = np.where(any_hit, y_top, y_start - 1)
        # Heightmap value = (y_top + 1) - MIN_Y = y_top + 65
        return np.clip(y_top + 1 - MIN_Y, 0, 511).astype(np.uint64).ravel()

    solid_non_air = ~air_lut[chunk_yzx]
    ocean_floor_mask = mb_lut[chunk_yzx] & (~fluid_lut[chunk_yzx]) & (~leaf_lut[chunk_yzx])
    motion_blocking_mask = mb_lut[chunk_yzx] | fluid_lut[chunk_yzx]
    mb_no_leaves_mask = motion_blocking_mask & (~leaf_lut[chunk_yzx])

    return {
        "WORLD_SURFACE": LongArray(pack_indices_116(highest_y_plus_1(solid_non_air), 9)),
        "OCEAN_FLOOR": LongArray(pack_indices_116(highest_y_plus_1(ocean_floor_mask), 9)),
        "MOTION_BLOCKING": LongArray(pack_indices_116(highest_y_plus_1(motion_blocking_mask), 9)),
        "MOTION_BLOCKING_NO_LEAVES": LongArray(pack_indices_116(highest_y_plus_1(mb_no_leaves_mask), 9)),
    }


class RegionWriter:
    """Writes a single 32x32-chunk Anvil region file (.mca)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.locations = [0] * 1024
        self.timestamps = [0] * 1024
        self.chunks_data: List[Tuple[int, bytes]] = []
        self.next_sector = 2
        self.now = int(time.time())

    def add_chunk(self, cx: int, cz: int, chunk_nbt: dict) -> None:
        idx = (cx & 31) + (cz & 31) * 32
        raw = dumps_nbt(chunk_nbt, "")
        comp = zlib.compress(raw, level=4)
        payload = struct.pack(">IB", len(comp) + 1, 2) + comp
        pad_len = (4096 - (len(payload) % 4096)) % 4096
        if pad_len:
            payload += b"\x00" * pad_len
        sector_count = len(payload) // 4096
        assert sector_count < 256, f"Chunk ({cx},{cz}) exceeds 255 sectors!"
        self.locations[idx] = (self.next_sector << 8) | sector_count
        self.timestamps[idx] = self.now
        self.chunks_data.append((self.next_sector, payload))
        self.next_sector += sector_count

    def write(self) -> None:
        if not self.chunks_data:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(struct.pack(">1024I", *self.locations))
            f.write(struct.pack(">1024I", *self.timestamps))
            for _, payload in self.chunks_data:
                f.write(payload)


def build_level_dat(
    out_path: str,
    level_name: str,
    spawn_x: int,
    spawn_y: int,
    spawn_z: int,
    spawn_angle: float = 0.0,
) -> None:
    """Write a clean Minecraft Java 1.20.4 (DataVersion 3700) level.dat."""
    now_ms = int(time.time() * 1000)
    seed_val = 23119023  # Elazığ plate code 23 / postcode 23119

    flat_layers = [
        {"block": "minecraft:bedrock", "height": Byte(1)},
        {"block": "minecraft:deepslate", "height": Byte(63)},
        {"block": "minecraft:stone", "height": Byte(60)},
        {"block": "minecraft:dirt", "height": Byte(3)},
        {"block": "minecraft:grass_block", "height": Byte(1)},
    ]  # Total height = 128 blocks from Y=-64 -> grass_block top is Y = 63!

    data = {
        "DataVersion": Int(DATA_VERSION),
        "version": Int(19133),
        "Version": {
            "Id": Int(DATA_VERSION),
            "Name": "1.20.4",
            "Series": "main",
            "Snapshot": Byte(0),
        },
        "LevelName": level_name,
        "LastPlayed": Long(now_ms),
        "initialized": Byte(1),
        "GameType": Int(1),  # Creative
        "allowCommands": Byte(1),
        "Difficulty": Byte(0),  # Peaceful
        "DifficultyLocked": Byte(0),
        "hardcore": Byte(0),
        "MapFeatures": Byte(0),
        "raining": Byte(0),
        "thundering": Byte(0),
        "rainTime": Int(1000000),
        "thunderTime": Int(1000000),
        "clearWeatherTime": Int(1000000),
        "Time": Long(4000),
        "DayTime": Long(4000),  # Bright mid-morning sunlight
        "SpawnX": Int(spawn_x),
        "SpawnY": Int(spawn_y),
        "SpawnZ": Int(spawn_z),
        "SpawnAngle": Float(spawn_angle),
        "WanderingTraderSpawnChance": Int(0),
        "WanderingTraderSpawnDelay": Int(0),
        "BorderCenterX": Double(0.0),
        "BorderCenterZ": Double(0.0),
        "BorderDamagePerBlock": Double(0.2),
        "BorderSafeZone": Double(5.0),
        "BorderSize": Double(59999968.0),
        "BorderSizeLerpTarget": Double(59999968.0),
        "BorderSizeLerpTime": Long(0),
        "BorderWarningBlocks": Double(5.0),
        "BorderWarningTime": Double(15.0),
        "GameRules": {
            "doDaylightCycle": "false",
            "doWeatherCycle": "false",
            "doMobSpawning": "false",
            "doFireTick": "false",
            "keepInventory": "true",
            "announceAdvancements": "false",
            "doPatrolSpawning": "false",
            "doTraderSpawning": "false",
            "randomTickSpeed": "0",
            "commandBlockOutput": "false",
        },
        "DataPacks": {
            "Enabled": TagList(TAG_STRING, ["vanilla"]),
            "Disabled": TagList(TAG_STRING, []),
        },
        "WorldGenSettings": {
            "bonus_chest": Byte(0),
            "generate_features": Byte(0),
            "seed": Long(seed_val),
            "dimensions": {
                "minecraft:overworld": {
                    "type": "minecraft:overworld",
                    "generator": {
                        "type": "minecraft:flat",
                        "settings": {
                            "biome": "minecraft:plains",
                            "features": Byte(0),
                            "lakes": Byte(0),
                            "layers": TagList(TAG_COMPOUND, flat_layers),
                            "structure_overrides": TagList(TAG_STRING, []),
                        },
                    },
                },
                "minecraft:the_nether": {
                    "type": "minecraft:the_nether",
                    "generator": {
                        "type": "minecraft:noise",
                        "settings": "minecraft:nether",
                        "biome_source": {
                            "type": "minecraft:multi_noise",
                            "preset": "minecraft:nether",
                        },
                    },
                },
                "minecraft:the_end": {
                    "type": "minecraft:the_end",
                    "generator": {
                        "type": "minecraft:noise",
                        "settings": "minecraft:end",
                        "biome_source": {
                            "type": "minecraft:the_end",
                        },
                    },
                },
            },
        },
        "DragonFight": {
            "NeedsStateScanning": Byte(1),
            "Gateways": IntArray([]),
            "DragonKilled": Byte(0),
            "PreviouslyKilled": Byte(0),
        },
    }

    root_bytes = dumps_nbt({"Data": data}, "")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=6) as f:
        f.write(root_bytes)


def _self_test() -> None:
    import tempfile
    import nbtlib

    with tempfile.TemporaryDirectory() as td:
        pal = BlockPalette()
        id_air = pal.get("minecraft:air")
        id_stone = pal.get("minecraft:stone")
        id_grass = pal.get("minecraft:grass_block")
        id_leaf = pal.get("minecraft:oak_leaves[persistent=true]")
        id_sign = pal.get("minecraft:oak_wall_sign[facing=south]")
        id_cmd = pal.get("minecraft:command_block[facing=up]")

        # Build a test chunk spanning y=56..87 (2 sections: sy=3,4)
        chunk_yzx = np.full((32, 16, 16), id_air, dtype=np.uint16)
        chunk_yzx[0:7, :, :] = id_stone  # y=56..62
        chunk_yzx[7, :, :] = id_grass  # y=63
        chunk_yzx[8, 4, 4] = id_leaf  # y=64
        chunk_yzx[8, 5, 5] = id_sign
        chunk_yzx[7, 5, 6] = id_cmd

        sections = [
            make_uniform_section_nbt(-4, pal.entries[pal.get("minecraft:bedrock")]),
            make_uniform_section_nbt(3, pal.entries[id_stone]),  # placeholder overwritten below
        ]
        # Replace section 3 and add section 4
        sections = [make_uniform_section_nbt(-4, pal.entries[pal.get("minecraft:bedrock")])]
        for s_idx, sy in enumerate((3, 4)):
            sl = chunk_yzx[s_idx * 16 : (s_idx + 1) * 16]
            sections.append(
                {
                    "Y": Byte(sy),
                    "block_states": make_block_state_section(sl, pal.entries),
                    "biomes": {"palette": TagList(TAG_STRING, ["minecraft:plains"])},
                }
            )
        hm = compute_heightmaps_from_chunk(chunk_yzx, 56, pal)
        chunk_nbt = {
            "DataVersion": Int(DATA_VERSION),
            "xPos": Int(0),
            "zPos": Int(0),
            "yPos": Int(MIN_SECTION_Y),
            "Status": "minecraft:full",
            "isLightOn": Byte(0),
            "LastUpdate": Long(0),
            "InhabitedTime": Long(0),
            "sections": TagList(TAG_COMPOUND, sections),
            "block_entities": TagList(
                TAG_COMPOUND,
                [
                    make_sign_block_entity(5, 64, 5, ["Fırat Üni", "Test Sign", "", ""]),
                    make_command_block_entity(6, 63, 5, "/tp @p 0 75 0"),
                ],
            ),
            "Heightmaps": hm,
        }
        mca_path = os.path.join(td, "r.0.0.mca")
        rw = RegionWriter(mca_path)
        rw.add_chunk(0, 0, chunk_nbt)
        rw.write()

        lvl_path = os.path.join(td, "level.dat")
        build_level_dat(lvl_path, "Test World", 0, 64, 0)

        # Read back with nbtlib!
        lvl = nbtlib.load(lvl_path)
        assert int(lvl["Data"]["DataVersion"]) == 3700
        assert lvl["Data"]["Version"]["Name"] == "1.20.4"
        assert len(lvl["Data"]["WorldGenSettings"]["dimensions"]["minecraft:overworld"]["generator"]["settings"]["layers"]) == 5

        with open(mca_path, "rb") as f:
            header = f.read(8192)
            loc = struct.unpack(">I", header[0:4])[0]
            offset, count = loc >> 8, loc & 0xFF
            assert offset == 2 and count >= 1
            f.seek(offset * 4096)
            length, comp_type = struct.unpack(">IB", f.read(5))
            assert comp_type == 2
            raw_chunk = zlib.decompress(f.read(length - 1))
        parsed = nbtlib.File.parse(io.BytesIO(raw_chunk))
        assert int(parsed["DataVersion"]) == 3700
        assert parsed["Status"] == "minecraft:full"
        assert int(parsed["isLightOn"]) == 0
        assert len(parsed["Heightmaps"]["WORLD_SURFACE"]) == 37
        assert len(parsed["block_entities"]) == 2
        assert parsed["block_entities"][0]["is_waxed"] == 1
        assert "Fırat Üni" in str(parsed["block_entities"][0]["front_text"]["messages"][0])
        print("nbt_anvil.py self-test PASSED (read back cleanly with nbtlib)!")


if __name__ == "__main__":
    _self_test()
