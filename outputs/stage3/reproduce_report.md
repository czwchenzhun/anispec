# Reproduction report

Result: **all passed** (2 steps, 0 failed)

| Step | Command | Exit code | Seconds | Log |
|---|---|---|---|---|
| bundled DEM inventory | `data/build_native_from_tiles.py --verify` | 0 | 1.1s | `outputs/stage3/reproduce_logs/01_bundled_DEM_inventory.txt` |
| independent table recomputation | `scripts/verify_results.py` | 0 | 4.8s | `outputs/stage3/reproduce_logs/02_independent_table_recomputation.txt` |
