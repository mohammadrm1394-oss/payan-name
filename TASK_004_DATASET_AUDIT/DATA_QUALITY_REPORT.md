# Data quality and isolation

No validation/test images or annotation contents were opened. Holdout duplicate or corruption rates are UNKNOWN; only inventory, names and group keys were used for held-out data. The SHA-256 scan used eligible training data or documented exploratory samples. A byte-identical file check does not measure scene overlap, resampled duplicates or capture proximity.

## Dataset 0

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

## Dataset 1

- NOT AVAILABLE

## Dataset 2

- Missing referenced images: 0; orphan image files: 0; repeated image references: 0.
- Permitted readability and SHA-256 checks: 60 images; decoder/verification errors: 0.
- Exact SHA-256 duplicate groups in allowed scan: within dataset=0, cross dataset=0. Near-duplicates and unsampled or held-out content equality UNKNOWN.
- No local predefined evaluation split or verified acquisition group map. Sampled IDs must be excluded from untouched final evaluation.

## Dataset 3

- Seven dated groups and numbered DJI files; repeated basenames across folders are not globally unique IDs. Date/position holdout is possible but group independence requires verification.
- Exact cross-session duplicates tested only on exploratory samples. Weather CSVs accompany sampled dates; they provide no per-image fault labels.
- Permitted readability and SHA-256 checks: 10 images; decoder/verification errors: 0.
- Exact SHA-256 duplicate groups in allowed scan: within dataset=0, cross dataset=0. Near-duplicates and unsampled or held-out content equality UNKNOWN.

## Dataset 4

- Module rows: 11; missing path references: 0; unmatched image files: 0.
- Permitted readability and SHA-256 checks: 15 images; decoder/verification errors: 0.
- Exact SHA-256 duplicate groups in allowed scan: within dataset=0, cross dataset=0. Near-duplicates and unsampled or held-out content equality UNKNOWN.

## Dataset 5

- dataset_1 originals: missing JSON=0, orphan JSON=0 (filenames only).
- dataset_2 originals: missing JSON=0, orphan JSON=0 (filenames only).
- train: images=84 and YOLO TXT=84; missing=0; orphan=0 (filenames only).
- val: images=24 and YOLO TXT=24; missing=0; orphan=0 (filenames only).
- test: images=12 and YOLO TXT=12; missing=0; orphan=0 (filenames only).
- TASK-001B: 58/119 consecutive IDs cross splits; all 24 validation and 12 test IDs fall within ±2 of a train ID. No pixels or held-out labels used in either calculation.
- Permitted readability and SHA-256 checks: 92 images; decoder/verification errors: 0.
- Exact SHA-256 duplicate groups in allowed scan: within dataset=0, cross dataset=0. Near-duplicates and unsampled or held-out content equality UNKNOWN.

## Dataset 6

- train: images=1048, labels=1048, source filename keys=248; missing labels=0, orphan labels=0.
- valid: images=140, labels=140, source filename keys=70; missing labels=0, orphan labels=0.
- test: images=72, labels=72, source filename keys=36; missing labels=0, orphan labels=0.
- Extracted train/valid shared source filename keys: 0.
- Extracted train/test shared source filename keys: 0.
- Extracted valid/test shared source filename keys: 0.
- Original export source-key overlap by split: train=248, valid=70, test=36
- The extracted tree combines 410 v1 and 850 v2 file entries. Root README is v1-specific. Filenames represent derivatives, not 1,260 independent captures.
- Permitted readability and SHA-256 checks: 1048 images; decoder/verification errors: 0.
- Exact SHA-256 duplicate groups in allowed scan: within dataset=56, cross dataset=0. Near-duplicates and unsampled or held-out content equality UNKNOWN.
- Example duplicate group: dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/train/images/img20220728_103722_bmp.rf.50d7ea88672791538fe9a7227f1ff742.jpg | dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/train/images/img20220728_103722_bmp.rf.ebc37260b592965dd5200918d85bb833.jpg
- Example duplicate group: dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/train/images/img20220728_110202_bmp.rf.9de526b7f55c57514e34570807224877.jpg | dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/train/images/img20220728_110202_bmp.rf.b4ae8fa86c6ecb1c00707b37b058aa50.jpg
- Example duplicate group: dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/train/images/img20220728_110203_bmp.rf.965066ad54ec8dcb24e56f1ab3b3e63c.jpg | dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/train/images/img20220728_110203_bmp.rf.d3e4f0046e2fee92c3aa18a24961db3e.jpg
- Training files excluded from content checks by held-out source keys: 0. Training augmentation may change the thermal intensity distribution.

## Follow-up evidence needed

- PVF-10: verify upstream license and dataset paper; confirm plant IDs, repairability, hotspot definition and calibration before asserting any of them.
- InfraredSolarModules: harmonize classes and define a group-aware held-out protocol; metadata has no box/mask geometry.
- Photovoltaic System Thermal Images: identify labeled fault instances if available and validate ordered series by date and source position.
- Paired IR/EL: verify acquisition source, grouping, and label semantics; separate modality and measurement condition.
- New Folder 5 and TRSAI: annotate hotspot geometry if needed; panel geometry is already available. Resolve temporal/source grouping independently of image-level splits.
- Treat all exploratory manifest IDs as exposed. Keep other crops or frames of the same source group out of untouched evaluation until identity has been checked.
