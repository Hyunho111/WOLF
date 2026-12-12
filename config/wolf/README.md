# WOLF presets

Choose a preset by sequence and method. For example, `cu_u21_wolf` runs
Complex Urban 21 with Metric3D small. From the repository root, list the
available combinations:

```bash
python3 docker/run_wolf.py --list-presets
```

The launcher writes `okvis2.yaml` in the run's output directory by combining
four files:

| File | What to edit |
| --- | --- |
| [common.json](common.json) | Shared camera, IMU, frontend and estimator settings |
| [calibrations.json](calibrations.json) | Camera intrinsics and sensor transforms |
| [profiles.json](profiles.json) | Vehicle geometry, wheel input, spline spacing, methods and models |
| [sequences.json](sequences.json) | Calibration, profiles and available variants for each sequence |

To add a sequence, add an entry to `sequences.json` and select its calibration
and profiles. Changes to a shared profile affect every sequence that uses it.

The suffix selects the model: `wolf` (Metric3D small), `ml` (large), `mg`
(giant2) or `da3l` (DA3 metric large). The `flat`, `planar` and `rosem`
(ROSE) comparisons run without a model. For a model preset, pass the source
directory with `--model-root` and the TensorRT engine directory with
`--engine-dir`. The native launcher also takes `--model-python`.

See [Docker setup and execution](../../DOCKER.md) for a complete run and
[data preparation](../../DATA_PREPARATION.md) for sequence inputs.
