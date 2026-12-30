# Receiver-time calibration of V2X misbehavior detection: revised analysis

Code and numerical outputs of the revised analysis on VeReMi NextGen (InTAS_highway_2 and InTAS_urban_2, all 15 attack variants each).

Run from this folder, in this order (Python 3.12 or 3.13; Windows: use `python work\...`):

```
pip install -r requirements.txt
python work/download_revision_data.py   # about 3 GB, checksums verified
python work/load_raw.py                 # flat arrays
python work/catch_rerun.py              # CaTch checks of the dataset authors
python work/evidence.py                 # road-map and duplicate-position evidence
python work/revision_experiments.py     # all tables -> results/
python work/robustness.py                # map error, joint model, seeds, offset size, time delay
python work/catch_retune.py 200          # CaTch re-tuned on corrected training records
python work/generator_test.py work/catch_code/attackGenerator.py work/data/InTAS_highway_2.zip work/generator_test
python work/figure_receiver.py          # receiver-position figure
python work/noise_scale.py              # warning changes compared with noise
python work/final_tables.py             # threshold sweep, episode-level warning measures, Figures 2-4
python work/join_audit.py               # join of attack records with the unmodified logs
python work/block_statistics.py         # block statistics and detection delay
```

| File in `results/` | Content |
| --- | --- |
| `r1_*` | Alarm rates, recall and AUC with 95% receiver-log bootstrap intervals |
| `r2_seeds.csv` | Ten training seeds |
| `r3_*` | Alternative alarm rules, block duration and block origin |
| `r4_*` | CaTch re-run on the same records, F1 reference, alarm burden |
| `r5_*` | Receiver-position audit and five ways of handling the field |
| `r6_*` | Urban recalibration with different benign references, diagnosis |
| `r7_*` | Warning rate on unmodified data, noise reference, vehicle-outline rule |
| `r8_*` | Road-map and duplicate-position evidence |
| `r10_*` | Road-map model, map error, seeds, offset size, time-delay test |
| `r11_catch_retuned.json` | CaTch re-tuned on corrected records |
| `r12_generator_test.csv` | Receiver-position fault recreated and removed in the dataset generator |
| `r9_within_episode.csv` | Scores by second after attack onset |
| `r13_*` | Threshold sweep and episode-level warning measures |
| `r14_join_audit.csv` | Join audit for all 30 archives |
| `r14_block_statistics.csv`, `r14_detection_delay.csv` | Message load per block; detection delay by scorer and threshold |
| `r14_scoring_time.csv` | Batch scoring time, measured once on the reference machine; rerunning gives other values |
| `Figure_1.png` to `Figure_4.png` | Figures of the article (600 dpi) |

The road network and CaTch functions come from the VeReMi NextGen repository (Apache License 2.0); the dataset is CC BY 4.0.

## Where each table and figure of the article comes from

| Article | Files in `results/` |
| --- | --- |
| Table 2 | `r4_catch.csv` |
| Table 3 | `r1_benign.csv` |
| Table 4 | `r1_attacks.csv` |
| Table 5 | `r6_urban_recalibration.csv` |
| Table 6 | `r7_warning_changes.csv` |
| Table 7 | `r10_map_robustness.csv`, `r10_joint_warning.csv` |
| Figure 1 | `figure_receiver.py` |
| Figure 2 | `r13_sweep.csv` |
| Figure 3 | `r6_urban_hotspot.csv` and stored scores |
| Figure 4 | `r10_map_robustness.csv` |
| Tables S1, S2, S3 | `r5_displacement_audit.csv`, `r12_generator_test.csv`, `r14_join_audit.csv` |
| Table S4 | `r4_catch.csv`, `r4_benign.csv`, `r11_catch_retuned.json` |
| Tables S5, S6, S7 | `r1_benign.csv`, `r3_alternatives.csv`, `r2_seeds.csv` |
| Tables S8, S9 | `r1_attacks.csv`, `r9_within_episode.csv` |
| Tables S10, S11, S12 | `r6_urban_diagnosis.csv` with `r6_urban_hotspot.csv`, `r6_urban_recalibration.csv`, `r14_block_statistics.csv` |
| Tables S13, S14, S15, S16 | `r7_warning_baseline.csv`, `r7_warning_changes.csv`, `r13_warning_episodes.csv`, `r7_warning_grid.csv` |
| Tables S17, S18 | `r10_map_robustness.csv`, `r8_evidence.csv` with `r8_benign.csv` |
| Tables S19, S20, S21 | `r3_block_duration.csv`, `r14_scoring_time.csv`, `r5_receiver_position.csv` |
