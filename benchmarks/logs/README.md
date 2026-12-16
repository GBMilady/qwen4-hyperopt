# Verbatim Primary Benchmark Logs (`A100-40GB`, `A100-80GB`, & `M3 Pro`)

Raw, unmodified `.log` and `.stream.txt` outputs archived from `NVIDIA A100-SXM4-40GB`, `NVIDIA A100-SXM4-80GB`, and `Apple M3 Pro` runs backing `Patches 0027–0063` in [`README.md`](../../README.md) and [`docs/experiments/EXPERIMENTS.md`](../../docs/experiments/EXPERIMENTS.md). (Apple M3 Pro `E001–E009` primary JSON snapshots live in [`benchmarks/`](../).)

### Evaluation Regime Tags
- **`Continuous`** — Single uninterrupted sequential prefill with zero `llama_memory_clear` resets (full recurrent GDN + KV state across the entire sequence).
- **`32K-Stitched Unique`** — `100%` unique real source files prefilled in independent `32K` chunks at their authentic global YaRN RoPE positions (`llama_memory_clear` between chunks; unique high-entropy KV/indexer payload, non-continuous GDN recurrence across chunk boundaries).
- **`4K-Tiled Stress`** — `4K` seed KV/indexer rows tiled to target depth with `pwrite`-spliced context-free needles at global YaRN positions (benchmarks the `2M–33.55M` retrieval, Lightning Indexer, `mmap`, and slab engine — not `33.55M` continuous sequential GDN conditioning).

---

## `a100-80gb/` (`NVIDIA A100-SXM4-80GB`, `2.0 TB/s` HBM2e)

| File | Patch / Exp | Regime | Headline Receipt |
|---|---|---|---|
| [`p0060_0k_linear_n7.log`](a100-80gb/p0060_0k_linear_n7.log) | `0060` (`E045`) | Continuous (`0K`) | **`322.59` steady / `427.31 t/s` W2** (`W4 419.06`), `p50=12.65 ms`, `W5 p95=12.94 ms` |
| [`p0060_4k_linear_n7.log`](a100-80gb/p0060_4k_linear_n7.log) | `0060` (`E045`) | Continuous (`4K`) | `4K` linear `1×8` baseline, `p50=12.76 ms`, **`5/5` HIT** |
| [`p0060_4k_tree_2x8.log`](a100-80gb/p0060_4k_tree_2x8.log) | `0060` (`E045`) | Continuous (`4K`) | Dual-Seq Tree `2×8=16`, `p50=17.20 ms` (`W5 16.67 ms`), **`5/5` HIT** |
| [`p0058_0k_linear_n7.log`](a100-80gb/p0058_0k_linear_n7.log) | `0058` (`E043`) | Continuous (`0K`) | Bleed-Dry III `0K`, `p50=12.55 ms` |
| [`p0058_4k_linear_n7.log`](a100-80gb/p0058_4k_linear_n7.log) | `0058` (`E043`) | Continuous (`4K`) | Bleed-Dry III `4K` SMEM radix + Split-K, `p50=12.73 ms`, **`5/5` HIT** |
| [`p0058_33m_shared.log`](a100-80gb/p0058_33m_shared.log) | `0058` (`E043`) | 4K-Tiled Stress (`33.55M`) | `33.55M` Shared `p50=22.62 ms` (`W5 p95=29.41 ms`), **`5/5` HIT** |
| [`p0058_33m_lossless.log`](a100-80gb/p0058_33m_lossless.log) | `0058` (`E043`) | 4K-Tiled Stress (`33.55M`) | `33.55M` Lossless `p50=36.75 ms` (`p95=47.32 ms`), **`5/5` HIT** |
| [`p0055_33m_shared_fusetopk_exp12.log`](a100-80gb/p0055_33m_shared_fusetopk_exp12.log) | `0055` (`E040`) | 4K-Tiled Stress (`33.55M`) | Composed fused `LI+TOP_K+EXPAND=12` Shared: **`130.73` (`208.32` W2) t/s**, **`5/5` HIT** |
| [`p0055_33m_lossless_fusetopk_exp12.log`](a100-80gb/p0055_33m_lossless_fusetopk_exp12.log) | `0055` (`E040`) | 4K-Tiled Stress (`33.55M`) | Composed fused `LI+TOP_K+EXPAND=12` Lossless: **`88.76` steady (`110.29` W2) t/s**, **`5/5` HIT** |
| [`p0055_33m_twohop_lossless_fused_exp12.log`](a100-80gb/p0055_33m_twohop_lossless_fused_exp12.log) (+ [`.stream.txt`](a100-80gb/p0055_33m_twohop_lossless_fused_exp12.stream.txt)) | `0055` (`E043`) | 4K-Tiled Stress (`33.55M`) | Fable `31.1M`-gap Two-Hop **`CLEAN PASS` @ `82.85 t/s` (`p50=38.02 ms`)** (`ROOK-2214-DELTA`, `HERON-0455-KILO`, `Dr. Imura`, `0` decoys/phantoms) |
| [`p0054_8m_unique_shared.log`](a100-80gb/p0054_8m_unique_shared.log) / [`lossless.log`](a100-80gb/p0054_8m_unique_lossless.log) | `0054` (`E040`) | 32K-Stitched Unique (`8.36M`) | `8.36M` unique real code: **`236.82` (`283.84` pk) Shared (`p50=19.29 ms`)** · **`169.46` (`236.43` pk) Lossless (`p50=25.04 ms`)** |
| [`p0045_8m_unique_prefill.log`](a100-80gb/p0045_8m_unique_prefill.log) | `0045` (`E035`) | 32K-Stitched Unique (`8.36M`) | `255` unique real-code chunks prefilled at **`4,851–5,469 t/s`** |
| [`p0045_8m_unique_beacons_shared.log`](a100-80gb/p0045_8m_unique_beacons_shared.log) / [`lossless.log`](a100-80gb/p0045_8m_unique_beacons_lossless.log) | `0045` (`E035`) | 32K-Stitched Unique (`8.36M`) | Verbatim beacon recall across `8.36M` unique real C++/CUDA files |
| [`p0046_8m_unique_twohop_snr_floor_k2048.log`](a100-80gb/p0046_8m_unique_twohop_snr_floor_k2048.log) (+ [`.stream.txt`](a100-80gb/p0046_8m_unique_twohop_snr_floor_k2048.stream.txt)) | `0046` (`E037`) | 32K-Stitched Unique (`8.36M`) | **Negative result receipt:** zero-lexical-overlap Two-Hop fails inside `8.36M` unique code even at `4×` `TOP_K=2048` + `STRATIFIED+EXPAND` |
| [`p0038_33m_twohop_A_vanilla.stream.txt`](a100-80gb/p0038_33m_twohop_A_vanilla.stream.txt), [`B_expand12`](a100-80gb/p0038_33m_twohop_B_expand12.stream.txt), [`C_expand16`](a100-80gb/p0038_33m_twohop_C_expand16.stream.txt) | `0038` (`E028`) | 4K-Tiled Stress (`33.55M`) | **Confabulation Ladder receipts:** vanilla `-ALPHA` fabrication (`A`), `EXPAND=12` clean pass (`B`), `EXPAND=16` `Dr. Sato` attribution bleed (`C`) |
| [`p0037_28m_mmap_expand12_n7.log`](a100-80gb/p0037_28m_mmap_expand12_n7.log) | `0037` (`E026`) | 4K-Tiled Stress (`28.31M`) | First RO `mmap` `28.31M` (`27×` native), **`5/5` HIT** |
| [`p0036v3b_25m_expand12_shared.log`](a100-80gb/p0036v3b_25m_expand12_shared.log) | `0036v3b` (`E025`) | 4K-Tiled Stress (`25.17M`) | `EXPAND=12` beats vanilla on speed (`70.78` / `90.34` pk) & slab (`89.0%`) |
| [`p0035_2m_native_hbm_n7.log`](a100-80gb/p0035_2m_native_hbm_n7.log), [`12m`](a100-80gb/p0035_12m_shared.log), [`16m`](a100-80gb/p0035_16m_shared.log), [`20m`](a100-80gb/p0035_20m_shared.log), [`25m`](a100-80gb/p0035_25m_shared.log) | `0035` (`E025`) | 4K-Tiled Stress (`2M–25.17M`) | Full `2.10M → 25.17M` A100-80GB scaling sweep |

## `a100-40gb/` (`NVIDIA A100-SXM4-40GB`, `1,555 GB/s` HBM2e)

| File | Patch / Exp | Regime | Headline Receipt |
|---|---|---|---|
| [`p0028_0k_ar.txt`](a100-40gb/p0028_0k_ar.txt) / [`p0028_0k_dflash2_n7.txt`](a100-40gb/p0028_0k_dflash2_n7.txt) | `0028` (`E017`) | Continuous (`0K`) | `113.31 t/s` AR (`2.92×` Bit-Plane LM head) & `DFlash2 n_max=7` |
| [`p0027_1m_continuous_hbm.txt`](a100-40gb/p0027_1m_continuous_hbm.txt) | `0027` (`E016`) | **Continuous (`1,048,576`)** | Single-pass `1M` full-HBM2e prefill (**`2,161.2 t/s`**) + decode (**`127.5 t/s`**), `EXACT HIT` |
| [`p0032_965k_continuous_real_codebase.log`](a100-40gb/p0032_965k_continuous_real_codebase.log) (+ [`.stream.txt`](a100-40gb/p0032_965k_continuous_real_codebase.stream.txt)) | `0032` (`E021–E022`) | **Continuous (`965,328`)** | Uninterrupted single-pass real unique codebase prefill (`0` flushes, `256K` slab) + **`6/6` (100%) needle & all-5 jump HIT** at `139–168 t/s` |
| [`p0034_2m_shared_n7.log`](a100-40gb/p0034_2m_shared_n7.log), [`4m`](a100-40gb/p0034_4m_shared_n5.log), [`6m`](a100-40gb/p0034_6m_shared_n5.log) | `0034` (`E024`) | 4K-Tiled Stress (`2M–6.29M`) | `A100-40GB` `2M / 4.19M / 6.29M` gauntlet |

## `m3pro/` (`Apple M3 Pro 36 GB`, `150 GB/s`, `Patch 0063`)

| File | Patch / Tool | Regime | Headline Receipt |
|---|---|---|---|
| [`p0063_4m_A_seedrope_lossless.log`](m3pro/p0063_4m_A_seedrope_lossless.log) | `0063` (`tile_state_rope --no-rope`) | 4K-Tiled Frozen Seed-RoPE (`4.19M`) | Control Lossless: `29.69 t/s` steady (`p50=102.8 ms`), `41.4%` accept, `88.4%` slab (`4/5` HIT, `W1` `EXACT HIT`) |
| [`p0063_4m_B_trueyarn_lossless.log`](m3pro/p0063_4m_B_trueyarn_lossless.log) | `0063` (`tile_state_rope --rope-scale 4`) | **4K-Tiled Exact `4×` YaRN + `H_256` (`4.19M`)** | True-YaRN Lossless: `22.25 t/s` (`W3 29.05 t/s`), **`51.0%` accept (`+9.6 pp`)**, `71.0%` slab, **`5/5 (100%)` `EXACT HIT`!** |
| [`p0063_4m_A_seedrope_shared.log`](m3pro/p0063_4m_A_seedrope_shared.log) | `0063` (`tile_state_rope --no-rope`) | 4K-Tiled Frozen Seed-RoPE (`4.19M`) | Control Shared: `34.80 t/s` steady (`p50=85.6 ms`), `43.1%` accept, `86.2%` slab (`5/5` HIT) |
| [`p0063_4m_B_trueyarn_shared.log`](m3pro/p0063_4m_B_trueyarn_shared.log) | `0063` (`tile_state_rope --rope-scale 4`) | **4K-Tiled Exact `4×` YaRN + `H_256` (`4.19M`)** | True-YaRN Shared: **`39.82 t/s` steady (`+14.4%` faster! `W4 50.45 t/s`)**, **`62.1%` accept (`+19.0 pp`, `W4 85.9%`)**, `63.4%` slab, `W1` `EXACT HIT` (`3/5` HIT) |
