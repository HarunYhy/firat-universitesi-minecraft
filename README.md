# Fırat Üniversitesi — Minecraft Java Edition Dünyası (1.20.4 / 1.21+)

Elazığ **Fırat Üniversitesi** ana yerleşkesinin (Rektörlük, Mühendislik, Tıp Fakültesi / Hastanesi, Fırat Teknokent) gerçek OpenStreetMap, Microsoft Global ML Building Footprints, Copernicus DEM ve **81 doğrulanmış fotoğraf/video karesi + 32 mimari profil + ESRI `z=16` uydu çatı RGB analizi** kullanılarak **1:1 gerçek ölçekte** (`1 metre = 1 blok`) yeniden üretilmiş hazır Minecraft Java Edition dünyasıdır.

![Kampüs Kuş Bakışı Harita](previews/campus_overview_labeled.png)

## Hızlı Kurulum (Windows / macOS / Linux)

1. Repoyu klonla veya `Firat_Universitesi_MC_1_20_4.zip` (`20.5 MB`) dosyasını indir:
   ```bash
   git clone https://github.com/HarunYhy/firat-universitesi-minecraft.git
   ```
2. `Firat_Universitesi_MC_1_20_4.zip` dosyasına sağ tıklayıp **Tümünü Ayıkla (Extract All)** de.
3. Çıkan **`Firat_Universitesi`** klasörünü Minecraft'ın `saves` klasörüne kopyala:
   - **Windows:** `Win + R` → `%appdata%\.minecraft\saves`
   - **macOS:** `~/Library/Application Support/minecraft/saves`
   - **Linux:** `~/.minecraft/saves`
4. Minecraft Java Edition (**1.20.4** veya **1.21+**) açıp Tek Oyunculu listesinden **Firat Universitesi (1:1)** dünyasına gir.

## Önizlemeler

| Rektörlük, 50. Yıl Anıtı & Işınlanma Köşkü | Murad Camii & Şadırvanlı Avlu |
| :---: | :---: |
| ![Rektörlük](previews/shot_01_rektorluk_meydan.png) | ![Murad Camii](previews/shot_03_murad_camii_dis.png) |

| F.Ü. Hastanesi, Helipad & Açık Otopark | Merkez Kütüphane (İç Mekân) |
| :---: | :---: |
| ![Hastane](previews/shot_05_hastane_helipad.png) | ![Kütüphane İç](previews/shot_12_ic_kutuphane.png) |

| Merkez Kütüphane (Dış Cephe) | AKM & Mimarlık Fakültesi |
| :---: | :---: |
| ![Kütüphane Dış](previews/shot_04_kutuphane_dis.png) | ![Mimarlık ve AKM](previews/shot_07_muhendislik_mimarlik.png) |

## Öne Çıkan Özellikler

- **350 gerçek kampüs binası** (`3200 × 1696` blok, `32` bölge / `32.768` chunk; otopark artefaktı `ms_1205` kaldırılıp açık otopark yüzeyine çevrildi)
- **1:1 gerçek ölçek (`1 metre = 1 blok`):** Gerçek kampüs mesafeleri, yol genişlikleri ve bina oranları
- **Fotoğraf & uydu tabanlı renk eşleştirme:** `69` bina doğrulanmış mimari profilden, `26` bina profil + uydu çatısından, `255` bina ise ESRI `z=16` medyan çatı RGB örneklemesinden algısal renk uzaklığıyla en yakın Minecraft 1.20.4 bloklarına eşlendi
- **Hafif eğimli gerçek Elazığ topografyası (`Y = 63..124`)** ve dış sınırlarda `Y = 63` düz dünyaya yumuşak geçiş
- **Gezilebilir iç mekânlı simge yapılar (gerçek renkleriyle):**
  - **Rektörlük Binası & 50. Yıl Anıtı:** 6 sütunlu portik, ikiz bayraklar, kırmızı ay-yıldızlı 50. Yıl Anıtı, atriyum ve Senato Salonu
  - **Merkez Kütüphane:** Beyaz çerçeve, dikey akasya ahşap güneş kırıcılar, kırmızı parapet & eğimli kırmızı danışma bankosu, 4 katlı ışıklı atriyum
  - **Murad Camii & Avlusu:** Beyaz beton cephe, beyaz kaburgalı **açık mavi kubbe**, 4 yarım kubbe, 2 ince beyaz minare, sekizgen şadırvan, turkuaz-altın halı, mihrap ve minber
  - **Atatürk Kültür Merkezi (AKM):** Yenilenmiş koyu antrasit eğimli koltuklar, mavi sahne perdesi ve Türk bayrağı
  - **F.Ü. Hastanesi & Tıp Kompleksi:** Krem & adaçayı yeşili grid cephe, terracotta köşe vurguları, Acil Servis saçağı, çatı Helipad (`H`) ve açık otopark
  - **Mimarlık, Eğitim A & Eczacılık, Veteriner:** Mimarlık kırmızı-terracotta/mavi-cam giriş kulesi; Eğitim A ve Eczacılık adaçayı yeşili cephe + bordo/kırmızı vurgular; Veteriner Anatomi Müzesi
  - **Spor Salonu & Stadyum:** Gümüş tonozlu çatılı & mavi kuşaklı Çok Amaçlı Spor Salonu; kırmızı-yeşil açık basketbol sahaları ve 6 kademeli tribünlü stadyum
- **Kampüs altyapısı:** Güneş Enerji Santrali (GES), Kültür Park süs havuzu & 4 ahşap çardak, 2 parabolik kampüs giriş takı, 29 EBUAŞ otobüs durağı, 1.112 sokak lambası, 2.000 dökülmeyen (`persistent=true`) ağaç
- **Hızlı Işınlanma Köşkü:** Doğuş noktası olan Rektörlük Meydanı'nda 9 düğmeli ışınlanma köşkü (`102` tabela, `17` komut bloğu) ve her simge yapıda `Merkeze Dön` düğmesi

## Işınlanma Komutları (`/tp`)

| Konum | Komut |
| :--- | :--- |
| **Rektörlük & Ana Meydan (Spawn)** | `/tp @p 967 75 46` |
| **Merkez Kütüphane** | `/tp @p 505 80 -195` |
| **Murad Camii** | `/tp @p 658 77 -111` |
| **Mühendislik & Bilgisayar Müh.** | `/tp @p -152 75 612` |
| **Atatürk Kültür Merkezi** | `/tp @p -138 78 500` |
| **Mimarlık Fakültesi** | `/tp @p 79 74 389` |
| **F.Ü. Hastanesi & Tıp Fak.** | `/tp @p 1208 79 -307` |
| **Fırat Teknokent** | `/tp @p -1173 115 -352` |
| **Çok Amaçlı Spor Salonu** | `/tp @p 327 85 -470` |

## Referans Görsel ve Coğrafi Veri Kataloğu

`reference_data/` klasörü; **48 fotoğraf**, **33 video karesi**, **13 storyboard**, **108 doğrulanmış landmark** (`verified_landmarks.json`), **32 mimari profil** (`geodata/building_architectural_profiles.json`), **850 OSM özelliği** ve çoklu sağlayıcı uydu/harita görsellerini **1:1 Minecraft koordinatlarıyla** (`mc_x, mc_y, mc_z`) birlikte saklar.

## Dünyayı Yeniden Üretme (Opsiyonel)

```bash
pip install numpy shapely nbtlib scipy pillow
python3 src/fetch_gis.py
python3 src/prepare_scene.py
python3 src/build_world.py
python3 src/verify_and_render.py
python3 src/render_showcase.py
```

---
Veri kaynakları: © OpenStreetMap katkıda bulunanlar (ODbL), Microsoft Global ML Building Footprints, Copernicus DEM (Open-Meteo), ESRI World Imagery.
