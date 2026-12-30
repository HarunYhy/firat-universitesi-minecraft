# Fırat Üniversitesi — Minecraft Java Edition Dünyası (1.20.4 / 1.21+)

Elazığ **Fırat Üniversitesi** ana yerleşkesinin (Rektörlük, Mühendislik, Tıp Fakültesi / Hastanesi, Fırat Teknokent) gerçek OpenStreetMap, Microsoft Global ML Building Footprints ve Copernicus DEM yükseklik verileri kullanılarak **1.5:1 büyütülmüş ölçekte** (`1 metre = 1.5 blok`) üretilmiş hazır Minecraft Java Edition dünyasıdır.

![Kampüs Kuş Bakışı Harita](previews/campus_overview_labeled.png)

## Hızlı Kurulum (Windows / macOS / Linux)

1. Repoyu klonla veya `Firat_Universitesi_MC_1_20_4.zip` dosyasını indir:
   ```bash
   git clone https://github.com/HarunYhy/firat-universitesi-minecraft.git
   ```
2. `Firat_Universitesi_MC_1_20_4.zip` dosyasına sağ tıklayıp **Tümünü Ayıkla (Extract All)** de.
3. Çıkan **`Firat_Universitesi`** klasörünü Minecraft'ın `saves` klasörüne kopyala:
   - **Windows:** `Win + R` → `%appdata%\.minecraft\saves`
   - **macOS:** `~/Library/Application Support/minecraft/saves`
   - **Linux:** `~/.minecraft/saves`
4. Minecraft Java Edition (**1.20.4** veya **1.21+**) açıp Tek Oyunculu listesinden **Firat Universitesi (1.5x)** dünyasına gir.

## Önizlemeler

| Rektörlük & Tören Meydanı | Murad Camii & Şadırvanlı Avlu |
| :---: | :---: |
| ![Rektörlük](previews/shot_01_rektorluk_meydan.png) | ![Murad Camii](previews/shot_03_murad_camii_dis.png) |

| F.Ü. Hastanesi & Helipad | Merkez Kütüphane (İç Mekân) |
| :---: | :---: |
| ![Hastane](previews/shot_05_hastane_helipad.png) | ![Kütüphane İç](previews/shot_12_ic_kutuphane.png) |

## Öne Çıkan Özellikler

- **351 gerçek kampüs binası** (`4704 × 2496` blok, `60` bölge / `61.440` chunk)
- **1.5:1 büyütülmüş ölçek:** Pencere çerçeveleri, sütunlar, saçaklar, cephe kabartmaları ve iç mekânlar detay kaybetmeden görünür
- **Hafif eğimli gerçek Elazığ topografyası (`Y = 63..135`)** ve dış sınırlarda `Y = 63` düz dünyaya sıfır uçurumla geçiş
- **Gezilebilir iç mekânlı simge yapılar:** Rektörlük (6 sütunlu portik, bayraklar, atriyum, Senato Salonu), Merkez Kütüphane (4 katlı cam atriyum, kitaplıklar), Murad Camii (kurşun kubbe, 2 uzun minare, şadırvan, halı, mihrap, minber), Atatürk Kültür Merkezi (konferans salonu & sahne), F.Ü. Hastanesi (Acil Servis & Helipad `H`), Fırat Teknokent, Çok Amaçlı Spor Salonu (kapalı basketbol sahası & tribünler)
- **Kampüs altyapısı:** Stadyum, Güneş Enerji Santrali, Kültür Park süs havuzu & çardaklar, 2 giriş takı, 29 gerçek EBUAŞ otobüs durağı, 1.619 sokak lambası, 2.800 dökülmeyen (`persistent=true`) ağaç
- **Hızlı Işınlanma Köşkü:** Doğuş noktası olan Rektörlük Meydanı'nda 9 düğmeli ışınlanma panosu ve her simge yapıda `Merkeze Dön` düğmesi

## Işınlanma Komutları (`/tp`)

| Konum | Komut |
| :--- | :--- |
| **Rektörlük & Ana Meydan (Spawn)** | `/tp @p 1451 76 69` |
| **Merkez Kütüphane** | `/tp @p 756 83 -292` |
| **Murad Camii** | `/tp @p 987 80 -166` |
| **Mühendislik & Bilgisayar Müh.** | `/tp @p -355 78 985` |
| **Atatürk Kültür Merkezi** | `/tp @p -206 80 751` |
| **Mimarlık Fakültesi** | `/tp @p 120 76 585` |
| **F.Ü. Hastanesi & Tıp Fak.** | `/tp @p 1813 82 -462` |
| **Fırat Teknokent** | `/tp @p -1759 125 -530` |
| **Çok Amaçlı Spor Salonu** | `/tp @p 489 89 -706` |

## Dünyayı Yeniden Üretme (Opsiyonel)

```bash
pip install numpy shapely nbtlib scipy pillow
python3 src/fetch_gis.py
python3 src/prepare_scene.py
python3 src/build_world.py
python3 src/verify_and_render.py
```

---
Veri kaynakları: © OpenStreetMap katkıda bulunanlar (ODbL), Microsoft Global ML Building Footprints, Copernicus DEM (Open-Meteo).
