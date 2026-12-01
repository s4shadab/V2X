# Security Evaluation of V2X Message Falsification on Large-Scale Vehicular Message Data: Receiver-Time False Alarms and Safety-Warning Distortion

Code and numerical outputs for the manuscript of the same title (Shadab Alam, Jazan University).

The study calibrates misbehavior-detection thresholds on ten-second receiver blocks instead of individual messages, and measures whether falsified V2X messages that change a closest-approach safety warning are flagged when they arrive. Three compact scorers are compared on the public VeReMi NextGen benchmark: physical residuals, Isolation Forest, and supervised gradient-boosted trees.

## Repository layout

| Path | Contents |
| --- | --- |
| `work/download_data.py` | Downloads the version-pinned VeReMi NextGen archives and verifies their MD5 checksums |
| `work/run_study.py` | Feature extraction, scorer fitting, message and block calibration, source-only evaluation |
| `work/target_recalibration.py` | Urban benign recalibration (threshold only; scorers unchanged) |
| `work/summarize_results.py` | Writes the CSV tables of the main evaluation to `results/` |
| `work/extended_analyses.py` | Sender-level reporting rule, threshold sweep, message-level warning analysis, block statistics, join audit, Figures 1 and 2 |
| `work/baseline_comparison.py` | Message-level accuracy, precision, recall and F1 per attack, next to the published CaTch baseline of the dataset paper |
| `work/supplementary_tables.py` | Writes Supplementary Tables S1–S6 to `results/supplementary/` |
| `work/test_study.py` | Checks calibration resolution, receiver-time aggregation, and warning geometry |
| `work/data/record.json` | Zenodo record used to resolve download links |
| `work/data/download_manifest.json` | File names, byte counts, MD5 hashes, and URLs of the archives used |
| `work/data/split_audit.json` | Sender and unique-broadcast counts per official partition |
| `work/data/repo_tree.json` | Snapshot of the dataset generator repository tree |
| `results/` | Numerical outputs and figures reported in the manuscript |
| `results_released/` | The same outputs computed with the released receiver-position field (Section 4.3) |

## Data

The experiments use the public VeReMi NextGen dataset, DOI [10.5281/zenodo.19665762](https://doi.org/10.5281/zenodo.19665762): all 15 `InTAS_highway_2` attack variants, two `InTAS_urban_2` variants (constant position offset and random speed offset), and the corresponding unmodified data. About 905 MB of compressed archives are downloaded. Raw archives are not redistributed here.

The dataset is released under CC BY 4.0 by the Institute of Distributed Systems, Ulm University. Please cite the VeReMi NextGen paper (Hermann et al., IEEE VNC 2026, doi: 10.1109/VNC69225.2026.11629123) when using it.

## Requirements

Python 3.12 was used. Install the pinned dependencies:

```
pip install -r requirements.txt
```

## Reproducing the results

Run every command from the repository root (on Windows, use `python work\run_study.py` and so on).

```
python work/download_data.py          # fetch and verify the archives (~905 MB)
python work/test_study.py             # unit checks
python work/run_study.py              # features, scorers, source-only evaluation
python work/target_recalibration.py   # urban benign recalibration
python work/summarize_results.py      # main CSV tables -> results/
python work/extended_analyses.py      # reporting, sweep, warning analysis, audits, Figures 1 and 2 -> results/
python work/baseline_comparison.py    # comparison with the published baseline -> results/baseline_comparison.csv
python work/supplementary_tables.py   # Supplementary Tables S1-S6 -> results/supplementary/
```

Extracted features are cached in `work/cache/`, so an interrupted run resumes without repeating finished extractions. Set `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=2` to match the recorded fitting configuration. The random seed is fixed at 20261110.

## Receiver position source

In four released attack variants (dataReplay, suddenStop, randomPositionOffset, randomSpeedOffset) the receiver position stored in malicious records differs from the receiver's own track in the unmodified log of the same receiver (Section 2.1.3 of the manuscript). By default, the scripts take the receiver position of every matched record from the unmodified log. Set the environment variable `V2X_RELEASED_RECEIVER=1` before running the scripts to use the released field unchanged; those outputs are written to `results_released/` and support the comparison in Section 4.3.

## Outputs and where they are used

| File in `results/` | Manuscript item |
| --- | --- |
| `baseline_comparison.csv` | Table 2: message-level accuracy, precision, recall and F1 next to the published CaTch baseline |
| `benign.csv` | Tables 3 and 5: benign message and block false-alarm rates |
| `attacks.csv` | Tables 4–6: ROC-AUC, one-second and eventual episode recall, detection delay, warning-distortion measures |
| `calibration.csv` | Calibration set sizes and thresholds (Section 3.4) |
| `reporting.csv` | Reports per receiver-hour under the sender-level reporting rule (Section 3.2, Supplementary Table S2) |
| `threshold_sweep.csv`, `figure1_threshold_sweep.png` | Figure 1: benign block alarm rate against one-second episode recall |
| `block_statistics.csv`, `figure2_urban_block_maxima.png` | Figure 2 and Supplementary Table S3: block-maximum and messages-per-block distributions |
| `warning_messages.csv` | Table 6: flags on warning-changing messages, induced and suppressed warnings, flag timing |
| `warning_sensitivity.csv` | Warning horizon and distance grid (Section 3.5, Supplementary Table S4) |
| `join_audit.csv` | Join audit and receiver-position audit (Sections 2.1.3 and 2.3.1, Supplementary Table S1) |
| `sensitivity.csv` | Block-duration sensitivity (Section 3.6, Supplementary Table S5) |
| `runtime.csv` | Batch scoring time (Section 3.6, Supplementary Table S6) |
| `supplementary/table_S1 … table_S6` | Supplementary Tables S1–S6 |
| `results.json` | Complete numerical record, including the alpha = 0.05 operating point and the run environment |
| `consistency_checks.json` | Agreement of features and thresholds between `run_study.py` and `extended_analyses.py` |

## Notes on interpretation

- Scorers never use attack labels, permanent sender identifiers, noise realizations, driver profiles, or reference messages as input features. Labels are used for supervised fitting and evaluation only.
- Reference messages are used for the offline warning-distortion analysis, which compares attacked reports with the paired nominal reports, and as the source of the receiver's own position (see above).
- Flooding and Sybil variants have different identity continuity and matching support and are reported separately from motion attacks.
- Results are measured on released simulated traces with one training seed. Scoring times are single-run batch timings on one platform.

## License

Code is released under the MIT License (see `LICENSE`). The VeReMi NextGen data remain under their own CC BY 4.0 terms.
