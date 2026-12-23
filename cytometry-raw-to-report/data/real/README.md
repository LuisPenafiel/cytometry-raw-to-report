# Real tubes

Three tubes of a public 8-colour T-cell panel, acquired on a BD LSR II, with the gates an expert drew in FlowJo.

- **Source:** the example data of [FlowKit](https://github.com/whitews/FlowKit) (`data/8_color_data_set`, commit `f215904`), BSD 3-Clause. The licence is in `LICENSE-FlowKit.txt`.
- **Changes:** random sample of 40,000 events per tube, short channel names, and the expert gates exported as 0/1 columns.
- **Rebuild:** `python scripts/prepare_data.py` downloads the originals and repeats these steps.
- `expert_counts_full_files.csv` holds the expert counts of the complete files, for comparison.

| Tube | Original file |
|---|---|
| tube_1 | `101_DEN084Y5_15_E01_008_clean.fcs` |
| tube_2 | `101_DEN084Y5_15_E03_009_clean.fcs` |
| tube_3 | `101_DEN084Y5_15_E05_010_clean.fcs` |
