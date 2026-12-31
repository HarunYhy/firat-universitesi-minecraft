#!/usr/bin/env python3
"""Parallel 4-worker generator building the complete Fırat Üniversitesi Minecraft 1.20.4 world & zip."""

import json
import math
import multiprocessing as mp
import os
import shutil
import time
import zipfile
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from architecture import H_BUF, Y_MIN_BUF, RegionCanvas, populate_region
from nbt_anvil import (
    DATA_VERSION,
    MIN_SECTION_Y,
    TAG_COMPOUND,
    TAG_STRING,
    BlockPalette,
    Byte,
    Int,
    Long,
    RegionWriter,
    TagList,
    build_level_dat,
    compute_heightmaps_from_chunk,
    make_block_state_section,
    make_uniform_section_nbt,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
WORLD_NAME = "Firat_Universitesi"
WORLD_DIR = os.path.join(BASE_DIR, WORLD_NAME)
ZIP_PATH = os.path.join(BASE_DIR, "Firat_Universitesi_MC_1_20_4.zip")

# Globals loaded once per worker via initializer
_G_SCENE = None
_G_HM = None
_G_SM = None


def _init_worker() -> None:
    global _G_SCENE, _G_HM, _G_SM
    with open(os.path.join(DATA_DIR, "scene.json"), "r", encoding="utf-8") as f:
        _G_SCENE = json.load(f)
    _G_HM = np.load(os.path.join(DATA_DIR, "heightmap.npy"))
    _G_SM = np.load(os.path.join(DATA_DIR, "surface_mask.npy"))


def _build_one_region(args: Tuple[int, int]) -> Tuple[int, int, int, float, int]:
    rx, rz = args
    t0 = time.time()
    pal = BlockPalette()
    id_air = pal.get("minecraft:air")
    id_bedrock = pal.get("minecraft:bedrock")
    id_deepslate = pal.get("minecraft:deepslate")
    id_stone = pal.get("minecraft:stone")

    cv = RegionCanvas(rx, rz, pal)
    populate_region(cv, _G_SCENE, _G_HM, _G_SM)

    # Prebuild constant sections below Y=48 (sy = -4..2) and above Y=223 (sy = 14..19)
    sec_m4_arr = np.full((16, 16, 16), id_deepslate, dtype=np.uint16)
    sec_m4_arr[0, :, :] = id_bedrock
    sec_m4_bs = make_block_state_section(sec_m4_arr, pal.entries)
    sec_m4 = {
        "Y": Byte(-4),
        "block_states": sec_m4_bs,
        "biomes": {"palette": TagList(TAG_STRING, ["minecraft:plains"])},
    }
    const_deep = [make_uniform_section_nbt(sy, pal.entries[id_deepslate]) for sy in (-3, -2, -1)]
    const_stone = [make_uniform_section_nbt(sy, pal.entries[id_stone]) for sy in (0, 1, 2)]
    const_air_top = [make_uniform_section_nbt(sy, pal.entries[id_air]) for sy in range(14, 20)]

    mca_path = os.path.join(WORLD_DIR, "region", f"r.{rx}.{rz}.mca")
    rw = RegionWriter(mca_path)

    be_total = 0
    for cz_l in range(32):
        cz = rz * 32 + cz_l
        z_off = cz_l * 16
        for cx_l in range(32):
            cx = rx * 32 + cx_l
            x_off = cx_l * 16
            chunk_yzx = cv.blocks[:, z_off : z_off + 16, x_off : x_off + 16]

            sections = [sec_m4]
            sections.extend(const_deep)
            sections.extend(const_stone)
            for s_idx in range(H_BUF // 16):  # 11 sections: sy = 3..13
                sy = 3 + s_idx
                sl = chunk_yzx[s_idx * 16 : (s_idx + 1) * 16]
                sections.append(
                    {
                        "Y": Byte(sy),
                        "block_states": make_block_state_section(sl, pal.entries),
                        "biomes": {"palette": TagList(TAG_STRING, ["minecraft:plains"])},
                    }
                )
            sections.extend(const_air_top)

            bes = cv.block_entities.get((cx, cz), [])
            be_total += len(bes)
            hm_nbt = compute_heightmaps_from_chunk(chunk_yzx, Y_MIN_BUF, pal)
            chunk_nbt = {
                "DataVersion": Int(DATA_VERSION),
                "xPos": Int(cx),
                "zPos": Int(cz),
                "yPos": Int(MIN_SECTION_Y),
                "Status": "minecraft:full",
                "isLightOn": Byte(0),
                "LastUpdate": Long(0),
                "InhabitedTime": Long(0),
                "sections": TagList(TAG_COMPOUND, sections),
                "block_entities": TagList(TAG_COMPOUND, bes),
                "Heightmaps": hm_nbt,
            }
            rw.add_chunk(cx, cz, chunk_nbt)

    rw.write()
    return rx, rz, 1024, time.time() - t0, be_total


def make_world_icon(scene: dict, out_path: str) -> None:
    """Create crisp 64x64 Minecraft world icon (bordo & white Fırat University emblem style)."""
    im = Image.new("RGBA", (64, 64), (118, 22, 42, 255))  # Fırat bordo
    dr = ImageDraw.Draw(im)
    dr.rectangle([2, 2, 61, 61], outline=(245, 245, 245, 255), width=3)
    dr.rectangle([7, 7, 56, 56], outline=(212, 175, 55, 255), width=1)
    # Stylized white 'F' + stylized campus dome/arch silhouette
    dr.rectangle([16, 15, 24, 49], fill=(255, 255, 255, 255))
    dr.rectangle([16, 15, 44, 22], fill=(255, 255, 255, 255))
    dr.rectangle([16, 29, 38, 35], fill=(255, 255, 255, 255))
    # Subtle stylized dome + crescent accent in gold
    dr.arc([34, 34, 52, 52], start=180, end=360, fill=(240, 200, 80, 255), width=2)
    dr.rectangle([41, 29, 45, 35], fill=(240, 200, 80, 255))
    im.save(out_path, "PNG")


def write_readme_tr(scene: dict, out_path: str) -> None:
    sp = scene["spawn"]
    b = scene["bounds"]
    n_bldg = len(scene["buildings"])
    n_reg = ((b["x_max"] // 512) - (b["x_min"] // 512) + 1) * ((b["z_max"] // 512) - (b["z_min"] // 512) + 1)
    lines = [
        "# Fırat Üniversitesi — Minecraft Java Edition Dünyası (1.20.4 / 1.21+)",
        "",
        f"Elazığ **Fırat Üniversitesi** ana yerleşkesinin (Rektörlük, Mühendislik, Tıp Fakültesi / Hastanesi, Fırat Teknokent) gerçek OpenStreetMap + Microsoft Building Footprints, Copernicus DEM ve **81 doğrulanmış fotoğraf/video karesi + ESRI uydu renk analizi** kullanılarak **1:1 gerçek ölçekte** (1 metre = 1 blok, `{b['w']} × {b['d']}` blok, `{n_reg}` bölge) üretilmiş hazır Minecraft dünyasıdır.",
        "",
        "## Kurulum",
        "1. `Firat_Universitesi_MC_1_20_4.zip` dosyasını çıkarın.",
        "2. Çıkan `Firat_Universitesi` klasörünü `.minecraft/saves/` klasörünün içine kopyalayın.",
        "   - Windows: `%APPDATA%\\.minecraft\\saves\\`",
        "   - macOS: `~/Library/Application Support/minecraft/saves/`",
        "   - Linux: `~/.minecraft/saves/`",
        "3. Minecraft Java Edition (**1.20.4** veya **1.21+**) açıp Tek Oyunculu listesinden **Firat Universitesi (1:1)** dünyasına girin.",
        "",
        "## Özellikler",
        f"- **{n_bldg} gerçek kampüs binası** (OSM + Microsoft Building Footprints; otopark artefaktı `ms_1205` kaldırılıp otopark yüzeyine çevrildi)",
        "- **1:1 gerçek ölçek (1 metre = 1 blok)**: Gerçek mesafeler, cadde genişlikleri ve bina oranları",
        "- **Doğrulanmış gerçek renk paletleri**: 81 saha/video görseli, 32 mimari profil ve ESRI `z=16` uydu çatı RGB örneklemesiyle blok seçimi",
        "- **Hafif eğimli gerçek Elazığ topografyası** (sınır kenarlarında `Y=63` düz dünyaya yumuşak geçiş)",
        "- **Gezilebilir iç mekânlı simge yapılar**:",
        "  - Rektörlük Binası (6 sütunlu portik, ikiz bayrak direkleri, avize, Senato Salonu) ve **50. Yıl Anıtı**",
        "  - Merkez Kütüphane (beyaz çerçeve, dikey ahşap güneş kırıcılar, kırmızı parapet & resepsiyon, 4 katlı atriyum)",
        "  - Murad Camii & Avlusu (beyaz beton, beyaz kaburgalı **açık mavi kubbe**, 4 yarım kubbe, 2 ince beyaz minare, şadırvan)",
        "  - Atatürk Kültür Merkezi (yenilenmiş koyu antrasit eğimli koltuklar, mavi sahne perdesi & Türk bayrağı)",
        "  - Fırat Üniversitesi Hastanesi & Tıp Fakültesi (krem & adaçayı yeşili grid cephe, terracotta vurgular, ACİL SERVİS, çatı Helipad `H`)",
        "  - Mimarlık Fakültesi (kırmızı terracotta / mavi cam kule), Eğitim A Blok & Eczacılık (adaçayı yeşili cephe & bordo/kırmızı vurgular), Veteriner Anatomi Müzesi",
        "  - Fırat Teknokent, Çok Amaçlı Spor Salonu (gümüş tonozlu çatı, mavi üst kuşak), Stadyum, kırmızı-yeşil basketbol sahaları, Güneş Enerji Santrali, Kültür Park, 29 otobüs durağı, 2 parabolik kampüs giriş takı",
        "- **Hızlı Işınlanma Panosu**: Doğuş noktasının (`Rektörlük Meydanı`) hemen yanında 9 düğmeli ışınlanma köşkü ve her simge yapıda `Merkeze Dön` düğmesi.",
        "",
        "## Işınlanma Koordinatları (`/tp`)",
        "",
        "| Konum | Komut |",
        "| :--- | :--- |",
    ]
    for tp in scene["teleports"]:
        lines.append(f"| **{tp['label']}** ({tp['sub']}) | `/tp @p {tp['x']} {tp['y']} {tp['z']}` |")
    lines.extend([
        "",
        f"Başlangıç (Spawn) noktası: `{sp['x']}, {sp['y']}, {sp['z']}` (Kreatif mod, Barışçıl, sabah ışığı sabit).",
        "",
        "---",
        "Veri kaynakları: © OpenStreetMap katkıda bulunanlar (ODbL), Microsoft Global ML Building Footprints, Copernicus DEM (Open-Meteo), ESRI World Imagery.",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    t_start = time.time()
    with open(os.path.join(DATA_DIR, "scene.json"), "r", encoding="utf-8") as f:
        scene = json.load(f)

    # Clean previous world output
    if os.path.exists(WORLD_DIR):
        shutil.rmtree(WORLD_DIR)
    os.makedirs(os.path.join(WORLD_DIR, "region"), exist_ok=True)

    b = scene["bounds"]
    rx_min = b["x_min"] // 512
    rx_max = b["x_max"] // 512
    rz_min = b["z_min"] // 512
    rz_max = b["z_max"] // 512
    regions: List[Tuple[int, int]] = [
        (rx, rz) for rz in range(rz_min, rz_max + 1) for rx in range(rx_min, rx_max + 1)
    ]
    print(f"Generating {len(regions)} regions ({rx_min}..{rx_max} x {rz_min}..{rz_max}) = {len(regions) * 1024:,} chunks using 4 workers...")

    total_chunks = 0
    total_bes = 0
    with mp.Pool(processes=4, initializer=_init_worker) as pool:
        for i, (rx, rz, nc, dt, nbe) in enumerate(pool.imap_unordered(_build_one_region, regions), 1):
            total_chunks += nc
            total_bes += nbe
            if i % 6 == 0 or i == len(regions):
                elapsed = time.time() - t_start
                print(f"  [{i:2d}/{len(regions)}] r.{rx}.{rz}.mca ({dt:.1f}s, {nbe} BEs) | elapsed={elapsed:.1f}s")

    # Write level.dat, icon.png, README_TR.md
    sp = scene["spawn"]
    build_level_dat(
        os.path.join(WORLD_DIR, "level.dat"),
        "Firat Universitesi (1:1)",
        sp["x"], sp["y"], sp["z"],
        float(sp.get("yaw", 0.0)),
    )
    make_world_icon(scene, os.path.join(WORLD_DIR, "icon.png"))
    write_readme_tr(scene, os.path.join(WORLD_DIR, "README_TR.md"))

    # Create zip archive
    print(f"Packing {ZIP_PATH} ...")
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        for root, _, files in os.walk(WORLD_DIR):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, BASE_DIR)
                zf.write(full, arc)

    zip_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print(f"\nDONE in {time.time() - t_start:.1f}s!")
    print(f"Regions: {len(regions)}, Chunks: {total_chunks:,}, Block entities: {total_bes:,}")
    print(f"Zip: {ZIP_PATH} ({zip_mb:.1f} MB)")


if __name__ == "__main__":
    main()
