# Limitations

- These image labels are candidate/reference proxies, with no hotspot pixel annotations or physical temperature calibration. A bright crop can reflect rendering, non-hotspot faults or capture conditions.
- D0's source key is a filename-based proxy, not a full acquisition identifier. The original train/test source overlap threatens future evaluation even though formal test pixels were not opened. Near duplicates and capture links missed by filenames or exact hashes remain possible.
- D2 source grouping cannot be established reliably. Exact duplicate blocking does not rule out repeated or near-duplicate captures. The unaccessed reserved subset is not a formal independent test.
- Dataset class definitions, prevalence, image size and representations differ. AUC, PR and F1 cannot establish comparability or performance in deployment. Screened best features may benefit from sample selection; no confidence intervals or confirmatory claims are made.
- PVF-10 black mask may drop dark border points, retain nonblack padding, or miss true panel contours. Dataset 2 uses the native crop boundary only and not a verified panel boundary. Illustrations are selected examples, not counts or annotation.
- Timing covers CPU execution on this workstation. No CNN, YOLO or other ML model was trained, and no extra annotation was created.
