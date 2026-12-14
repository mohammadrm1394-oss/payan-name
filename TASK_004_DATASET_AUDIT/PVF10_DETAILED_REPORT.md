# PVF-10 detailed report

The canonical local inventory is PVF_10_Ori: 5,025 train TIFFs and 554 held-out test TIFFs. The two resized views and project helper folders are not independent datasets.

## Exact original folder classes

| Train class | Train count | Test class | Test count |
|---|---:|---|---:|
| 01bottom dirt | 340 | 06bottom dirt | 37 |
| 02break | 118 | 07break | 13 |
| 03Debris cover | 369 | 04Debris cover | 41 |
| 04junction box heat | 720 | 08junction box heat | 80 |
| 05hot cell | 852 | 09hot cell | 94 |
| 06shadow | 273 | 05shadow | 30 |
| 07short circuit panel | 385 | 02short circuit panel | 42 |
| 08string short circuit | 64 | 03string short circuit | 7 |
| 09substring open circuit | 536 | 01substring open circuit | 59 |
| 10healthy panel | 1368 | 10healthy panel | 151 |

## Interpretation

- The category explicitly naming cell heating is `hot cell`. The `junction box heat` class names heating at a different component; do not merge it into a hotspot-positive class without an explicit target definition. Other named fault classes are not verified thermal negatives. No box, mask, defect severity or validated temperature threshold is bundled.
- Healthy class: `10healthy panel`. No source definition for repairable/irreparable hierarchy was verified; status UNKNOWN.
- Cropped panels: the dataset title identifies thermal PV fault classification; file sizes, per-capture crop indices and folder structure support individual panel crops rather than complete aerial scenes.
- Pixel data: original training TIFFs store RGB samples; GDAL metadata observed in training files is not thermometric calibration. PNG derivatives contain resized imagery. Absolute temperature, raw calibrated measurements and original camera model are UNKNOWN.
- Color bars and overlays: see the permitted training visual spot-check below; held-out and whole-dataset prevalence UNKNOWN.
- Plant IDs, coordinates-to-plant mapping and verified plant-level grouping: UNKNOWN. Grouping by filename's source-frame key is possible and does not substitute for plant-level isolation.
- The original ZIP contains the main train/test representations. `PVF_10_112x112/g_test` and auxiliary folders are excluded from sampling. Training/test class prefixes differ, so use the full class strings and an explicit crosswalk.

## Split and image checks

- Original capture keys spanning train and test: 396. A key is the filename without the final crop index; this is a grouping clue, not proof of physical overlap.
- Original train/test stem intersection: 0.
- train unique stems by representation: PVF_10_110x60=5025; PVF_10_112x112=5025; PVF_10_Ori=5025; per-derivative intersection with original TIFF: PVF_10_110x60=5025; PVF_10_112x112=4528
- test unique stems by representation: PVF_10_110x60=554; PVF_10_112x112=554; PVF_10_Ori=554; per-derivative intersection with original TIFF: PVF_10_110x60=554; PVF_10_112x112=57
- Permitted readability and SHA-256 checks: 13604 images; decoder/verification errors: 0.
- Exact SHA-256 duplicate groups in allowed scan: within dataset=32, cross dataset=0. Near-duplicates and unsampled or held-out content equality UNKNOWN.
- Example duplicate group: dataset/New folder/PVF-10/PVF_10_110x60/train/05hot cell/DJI_20230227163409_0290_T_000001.png | dataset/New folder/PVF-10/PVF_10_110x60/train/05hot cell/DJI_20230227163409_0290_T_000005.png
- Example duplicate group: dataset/New folder/PVF-10/PVF_10_110x60/train/05hot cell/DJI_20230227163409_0290_T_000002.png | dataset/New folder/PVF-10/PVF_10_110x60/train/05hot cell/DJI_20230227163409_0290_T_000006.png
- Example duplicate group: dataset/New folder/PVF-10/PVF_10_110x60/train/10healthy panel/DJI_20230227163409_0290_T_000003.png | dataset/New folder/PVF-10/PVF_10_110x60/train/10healthy panel/DJI_20230227163409_0290_T_000007.png
- Class names encode neither verified repairability nor region coordinates. Filename capture groups are not site IDs.

13604 permitted files; 1596 distinct width × height pairs; width 20–170, height 26–212; PNG/RGB/8 bits, TIFF/RGB/(8, 8, 8) bits. Camera models reported by EXIF: UNKNOWN; JPEG EXIF blocks 0; date/time tags 0; FLIR APP1 signatures 0; FFF headers 0.

## Permitted visual spot-check

Ten permitted training views were manually checked: original TIFFs and corresponding 112×112 PNGs for bottom dirt, junction box heat, hot cell, shadow and healthy panel. They show pseudocolor renderings, black crop/padding areas and no visible temperature scale, legend or text overlay. This is a spot-check, not a whole-dataset claim. Source stems: `DJI_20230222130057_0210_T_000003`, `DJI_20230223113816_0762_T_000005`, `DJI_20230222130057_0210_T_000005`, `DJI_20230222132420_0852_T_000007`, `DJI_20230222130057_0210_T_000011`.
