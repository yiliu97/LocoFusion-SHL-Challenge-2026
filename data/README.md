# Dataset directory

Place the SHL Challenge 2026 data here. Download it from the official challenge
page: http://www.shl-dataset.org/challenge-2026/

Expected layout:

```
data/
  train/
    Bag/    Acc_x.txt Acc_y.txt Acc_z.txt
            Gyr_x.txt Gyr_y.txt Gyr_z.txt
            Mag_x.txt Mag_y.txt Mag_z.txt
            Label.txt
    Hips/   (same files)
    Torso/  (same files)
  validation/
    Bag/  Hips/  Torso/   (same files as train)
  test/
    Acc_x.txt ... Mag_z.txt        (9 channel files, no Label.txt)
```

Notes:

- `train` is User 1; `validation` and `test` are the two held-out users.
- Each channel file has one frame per line and 500 samples per line
  (5 seconds at 100 Hz). `train` / `validation` files are whitespace-separated;
  `test` files are comma-separated.
- `Label.txt` holds class labels 1..8; the loader converts them to 0..7.
- The challenge dataset also ships a `Hand` position under `train` and
  `validation`. This pipeline uses only `Bag`, `Hips`, and `Torso`, because the
  `test` split contains only those three positions. A `Hand` directory, if
  present, is simply ignored.
- The data files are large and are not tracked by git (see `.gitignore`).
