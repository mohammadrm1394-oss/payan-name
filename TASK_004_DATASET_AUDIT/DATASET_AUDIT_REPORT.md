# TASK-004 Dataset Audit

Local source audit. All formal validation/test image bytes and labels were excluded from content checks. Counts for held-out data use filenames, class directories or export inventories only. For unsplit collections, pixel/header checks used only the documented exploratory IDs. No training, source changes, uploads or new dataset splits.

Counts use files or label records as explicitly identified, not assumed physical modules. UNKNOWN means no sufficient evidence was available.

## Dataset 0 — PVF-10

- Source tree: `dataset/New folder`; subdirectories: PVF-10.
- Folder size: 385,270,291 bytes including local archives; 385,270,291 bytes after excluding transfer parts and Mac metadata tree.
- Primary image count: 5,579; all loose image files: 22,337; video files: 0; files by extension: {".png": 16758, ".tif": 5579, ".txt": 1, ".zip": 1}.
- Source: Local New Text Document.txt identifies the PVF-10 fine-grained UAV thermal dataset. Associated paper: PVF-10: A high-resolution unmanned aerial vehicle thermal infrared image dataset for fine-grained photovoltaic fault classification (local title). License: UNKNOWN.
- Local documentation: dataset/New folder/New Text Document.txt.
- Splits: Original TIFF: train=5025; test=554; no validation. Derivatives and aux in report.
- Annotations: 0 standalone; class folders. Image-level class directories No standalone box or mask annotations found 10healthy panel 05hot cell (train); 09hot cell (test) Severity, multilabel and repairability UNKNOWN
- Permitted image property distribution: 13604 permitted files; 1596 distinct width × height pairs; width 20–170, height 26–212; PNG/RGB/8 bits, TIFF/RGB/(8, 8, 8) bits. Camera models reported by EXIF: UNKNOWN; JPEG EXIF blocks 0; date/time tags 0; FLIR APP1 signatures 0; FFF headers 0. See IMAGE_PROPERTIES.csv for exact counts.
- Acquisition: DJI-style timestamp and crop indices identify candidate capture groups. Plant IDs, module revisit identity and time series ground truth are UNKNOWN. No videos found.
- Thermal measurement status: Original TIFFs are distributed RGB encodings with eight bits per sample; RGB storage does not prove a visible-light camera or pseudo-color. GDAL tags and rendered IR are not evidence of Kelvin/Celsius calibration.
- Compatibility: Variable-size RGB TIFF panel crops; 110x60 and 112x112 derivatives must stay with their original IDs.

## Dataset 1 — NOT AVAILABLE

NOT AVAILABLE. No sample archive was created.

## Dataset 2 — InfraredSolarModules

- Source tree: `dataset/New folder (2)`; subdirectories: __MACOSX; InfraredSolarModules.
- Folder size: 33,271,215 bytes including local archives; 33,271,095 bytes after excluding transfer parts and Mac metadata tree.
- Primary image count: 20,000; all loose image files: 20,000; video files: 0; files by extension: {"(none)": 1, ".jpg": 20000, ".json": 1, ".pdf": 1, ".zip": 1}.
- Source: Local 2020-02-14_InfraredSolarModules.zip and module_metadata.json. Associated paper: Related bundled paper: Drir, Mellit and Bettayeb, A Novel Ensemble CNN Framework With Weighted Feature Fusion for Fault Diagnosis of Photovoltaic Modules Using Thermography Images (2025). License: UNKNOWN.
- Local documentation: dataset/New folder (2)/A_Novel_Ensemble_CNN_Framework_With_Weighted_Feature_Fusion_for_Fault_Diagnosis_of_Photovoltaic_Modules_Using_Thermography_Images.pdf.
- Splits: No folder split; exploratory only
- Annotations: 1 JSON; 20000 records. Image-level JSON anomaly_class Single categorical value per record; no geometry No-Anomaly Hot-Spot; Hot-Spot-Multi Multi in a class name is not a multi-label schema; severity UNKNOWN
- Permitted image property distribution: 60 permitted files; 1 distinct width × height pairs; width 24–24, height 40–40; JPEG/L/8 bits. Camera models reported by EXIF: UNKNOWN; JPEG EXIF blocks 0; date/time tags 0; FLIR APP1 signatures 0; FFF headers 0. See IMAGE_PROPERTIES.csv for exact counts.
- Acquisition: Numeric file IDs do not establish time order; no group/timestamp mapping or videos found.
- Thermal measurement status: Exploratory crops decode as single-channel display JPEGs; no radiometric or temperature calibration source confirmed.
- Compatibility: Low-resolution 24x40 grayscale module crops; class taxonomy is not one-to-one with PVF-10.

## Dataset 3 — Photovoltaic System Thermal Images / PV_images_failures

- Source tree: `dataset/New folder (3)`; subdirectories: PV_images_failures.
- Folder size: 101,557,356 bytes including local archives; 101,557,356 bytes after excluding transfer parts and Mac metadata tree.
- Primary image count: 277; all loose image files: 277; video files: 0; files by extension: {".csv": 12, ".jpg": 277, ".pdf": 1, ".zip": 1}.
- Source: Mendeley Data V2 DOI 10.17632/82vzccxb6y.2, cited in bundled paper; identity supported by folder naming and content layout, not checksum-verified against publisher. Associated paper: Related bundled paper: Prajapati et al., Detection and Identification of faults in a PV Module using CNN based Algorithm. License: UNKNOWN.
- Local documentation: dataset/New folder (3)/Detection_and_Identification_of_faults_in_a_PV_Module_using_CNN_based_Algorithm.pdf.
- Splits: No split; seven date groups
- Annotations: 0 image-fault labels; 12 companion CSV. Environmental CSVs, not visible image fault annotations No local image-to-fault or bounding-box manifest found UNKNOWN UNKNOWN Paper's proposed fault classes are not annotations in this local copy
- Permitted image property distribution: 10 permitted files; 1 distinct width × height pairs; width 336–336, height 256–256; JPEG/RGB/8 bits. Camera models reported by EXIF: FLIR; JPEG EXIF blocks 10; date/time tags 10; FLIR APP1 signatures 10; FFF headers 10. See IMAGE_PROPERTIES.csv for exact counts.
- Acquisition: Seven date directories, scene positions, DJI counters and weather tables. The archive includes a six-frame filename-consecutive exploratory sequence, without inferred fixed cadence. No videos found.
- Thermal measurement status: FLIR container signatures indicate embedded camera metadata/payload candidates. Raw sensor extraction, emissivity and Celsius calibration are UNKNOWN.
- Compatibility: Aerial full scenes at several dates/positions; weather measurements do not label individual panels.

## Dataset 4 — Paired thermography/electroluminescence module experiments

- Source tree: `dataset/New folder (4)`; subdirectories: Eletroluminescence; Thermography.
- Folder size: 27,866,545 bytes including local archives; 27,866,545 bytes after excluding transfer parts and Mac metadata tree.
- Primary image count: 33; all loose image files: 33; video files: 0; files by extension: {".csv": 1, ".jpg": 33, ".zip": 1}.
- Source: Original upstream source UNKNOWN; experiments.csv links module IDs to image files and electrical values. Associated paper: UNKNOWN License: UNKNOWN.
- Local documentation: dataset/New folder (4)/experiments.csv.
- Splits: No split; group by module ID
- Annotations: 0 image-fault labels; 1 companion CSV. CSV links paired IR/EL images and electrical measurements by module ID Open/short circuit are measurement conditions; no box or mask labels found UNKNOWN UNKNOWN Electrical measurements are not class or severity labels
- Permitted image property distribution: 15 permitted files; 2 distinct width × height pairs; width 320–4000, height 240–3000; JPEG/RGB/8 bits. Camera models reported by EXIF: FLIR E6xt Wifi, Hero3-Black Edition; JPEG EXIF blocks 15; date/time tags 15; FLIR APP1 signatures 10; FFF headers 10. See IMAGE_PROPERTIES.csv for exact counts.
- Acquisition: Module-linked pairs under two IR conditions and one EL view; no time series or videos found.
- Thermal measurement status: FLIR signatures occur in IR JPEGs; EL files are a separate modality. Raw sensor extraction and calibration are UNKNOWN.
- Compatibility: Paired module-scale IR under two test conditions and EL; group by module, and keep EL distinct from IR.

## Dataset 5 — Local aerial panel annotations (dataset_1 and dataset_2)

- Source tree: `dataset/New folder (5)`; subdirectories: dataset_1; dataset_2; transfer_parts.
- Folder size: 610,513,566 bytes including local archives; 519,754,603 bytes after excluding transfer parts and Mac metadata tree.
- Primary image count: 137; all loose image files: 473; video files: 0; files by extension: {".7z": 1, ".cache": 2, ".jpg": 377, ".json": 137, ".png": 96, ".txt": 240, ".yaml": 1, ".zip": 1}.
- Source: Local archive.zip and project documentation; original institutional provenance UNKNOWN. Associated paper: UNKNOWN License: UNKNOWN.
- Local documentation: dataset/New folder (5)/dataset_1/output/data.yaml.
- Splits: dataset_1 train=84, val=24, test=12; dataset_2 unsplit (17)
- Annotations: 137 original JSON; 240 YOLO TXT, including copies. Original instance JSON plus single-class YOLO TXT for dataset_1 JSON corner quadrilaterals, center and defected_module flag; YOLO panel boxes defected_module=false (module flag, not validated health ground truth) UNKNOWN Generic boolean flag, not hotspot type/severity. No pixel masks found.
- Permitted image property distribution: 92 permitted files; 1 distinct width × height pairs; width 640–640, height 512–512; JPEG/RGB/8 bits. Camera models reported by EXIF: Vue Pro 640 9mm, XT2; JPEG EXIF blocks 92; date/time tags 92; FLIR APP1 signatures 92; FFF headers 92. See IMAGE_PROPERTIES.csv for exact counts.
- Acquisition: Sequential dataset_1 indices and timestamp-like dataset_2 names. TASK-001B indicates proximity leakage risk; repeated panels are not verified. Project-level AI MP4s are outside these datasets.
- Thermal measurement status: Selected eligible frames contain camera metadata and FLIR signatures. Relationship to valid per-pixel temperature and calibration is UNKNOWN.
- Compatibility: Aerial scenes, two archive subsets; panel boxes/polygons are not hotspot boxes.

## Dataset 6 — TRSAI Roboflow YOLO export

- Source tree: `dataset/New folder (6)`; subdirectories: Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency.
- Folder size: 216,624,409 bytes including local archives; 216,624,409 bytes after excluding transfer parts and Mac metadata tree.
- Primary image count: 1,260; all loose image files: 1,260; video files: 0; files by extension: {".jpg": 1260, ".txt": 1262, ".yaml": 1, ".zip": 3}.
- Source: Local README.dataset.txt, README.roboflow.txt, data.yaml and two original Roboflow export ZIPs; dataset slug trsai/trsai. Associated paper: UNKNOWN License: CC BY 4.0 as declared in the included Roboflow documentation.
- Local documentation: dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/data.yaml; dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/README.dataset.txt; dataset/New folder (6)/Thermal Imaging Dataset for Hotspot Detection on Solar Panels Impact of Bird Droppings on Efficiency/README.roboflow.txt.
- Splits: Extracted merged files train=1048, valid=140, test=72; ZIP v1=304/70/36, v2=744/70/36
- Annotations: 1260 YOLO TXT; 2 README TXT. Instance-level YOLO segmentation TXT Single PV class; normalized polygon vertices on inspected training files; no standalone raster masks UNKNOWN UNKNOWN Dataset title does not establish hotspot or bird-dropping labels; severity UNKNOWN
- Permitted image property distribution: 1048 permitted files; 1 distinct width × height pairs; width 640–640, height 640–640; JPEG/RGB/8 bits. Camera models reported by EXIF: UNKNOWN; JPEG EXIF blocks 0; date/time tags 0; FLIR APP1 signatures 0; FFF headers 0. See IMAGE_PROPERTIES.csv for exact counts.
- Acquisition: Source keys repeat because of export variants. Some keys appear timestamp-like; session structure and usable panel tracks are UNKNOWN. No videos found.
- Thermal measurement status: Exported JPEGs are resized and potentially augmented. Original sensor data and calibrated temperatures are UNKNOWN.
- Compatibility: Processed 640x640 exports; original source IDs, grayscale, exposure, rotation and stretch can confound evaluation.

## Evidence boundaries

The two bundled papers are related research, not label manifests. No known source-ID-to-plant map or common fault taxonomy was verified. For redistribution, check upstream terms for datasets whose local license is UNKNOWN. The sample archive copies original bytes; attached subset manifests enumerate derivative metadata tables.

See CLASS_DISTRIBUTION.csv, DATA_QUALITY_REPORT.md and RESEARCH_SUITABILITY.csv for full evidence.
