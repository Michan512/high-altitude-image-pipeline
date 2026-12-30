# High-Altitude Image Pipeline

Fault-tolerant image storage for a solar telescope camera on a high-altitude
balloon, built for the Monash High Altitude Balloon (MHAB) team. It compresses
12-bit RAW frames losslessly on a Raspberry Pi CM5, protects them with
Reed-Solomon error correction, and recovers them on the ground after radiation
or storage damage.

Camera: Player One Apollo 428M Max, 3216 x 2208, 12-bit ADC, stored as RAW16.
File format: v3.

    in flight:    capture + checksum -> predict -> bit-shuffle -> LZ4 -> RS encode -> SSD
    post flight:  SSD -> RS repair -> LZ4 -> undo -> check / repair RAM flips -> PGM or FITS

All repair happens on the ground. In flight the CM5 only adds the repair data.

| File | Purpose |
|---|---|
| `mhab_rs_format.h` | On-disk layout, constants, CRC32. Start here. |
| `mhab_rs_codec.h` | Reed-Solomon RS(255,223), encode and repair |
| `mhab_frame.h` | One frame <-> one file, in memory |
| `mhab_inflight.cpp` | Flight program |
| `mhab_postflight.cpp` | Ground decoder |
| `mhab-inflight.service` | systemd unit: restart after 5 s, "alive" signal, reboot rule |
| `mhab_test.cpp` | In-memory tests |
| `run_functional.sh` | Builds everything and runs the end-to-end tests |
| `rs_damage_test.py` | Damages real files, writes before/after pictures |
| `mhab_ramsim.cpp` | Flight program with RAM damage injected before encoding (not for flight) |
| `sim_damage.py` | Applies storage damage in place and verifies recovered PGMs |
| `monitor.py` | Samples CPU, RAM, temperature, throttling and PMIC power |
| `run_inflight_sim.sh` | Runs monitored `mhab_ramsim` and damages `sim_run/archive` |
| `run_postflight.sh` | Runs monitored `mhab_postflight` and verifies simulation runs |

## Use

    ./run_functional.sh                 # on the CM5: build + all tests (needs frames in gray16bit_linear/)
    python3 rs_damage_test.py           # after that: damage pictures in rs_damage/compare/

    ./mhab_inflight --archive /mnt/ssd/mhab_archive --fallback /home/mhab/mhab_fallback
    ./mhab_postflight <archive_dir> --out exported --format fits

`mhab_postflight` also writes `manifest.csv`: the status of every frame and which
rows, if any, were lost. Decode the fallback directory separately.

`mhab_inflight` replays image files. To use the real camera, replace
`grab_frame_pixels()`. The checksum must stay directly after the grab.

## Behaviour from the HASP proposal

- Bursts of 11 frames at 27 fps every 6 s (`--burst-frames`, `--burst-fps`, `--burst-interval`).
- Below 20 % free SSD space the burst interval doubles, below 10 % it doubles
  again; above the CPU temperature limit it doubles too. At 98 % full imaging stops.
- If the SSD fails, one frame per burst goes to `--fallback` (the SD card). The
  SSD is retried every burst.
- Faults and recoveries are logged in `fault_log.csv`.
- After a restart, numbering continues. An existing frame is never overwritten.

## What can be repaired

| Damage | Result |
|---|---|
| Up to 16 wrong bytes in every 255-byte codeword | exact |
| Any one lost 4 KiB sector, including the header | exact |
| About 60 KB of garbage in a row | exact |
| About 120 KB in a row that is unreadable, zeroed or cut off | exact |
| One flipped RAM bit per ~1 MiB of pixels, between capture and encoding | exact |
| More RAM damage than that | detected, rows marked `suspect` |
| More disk damage than that | rows in that ~1 MiB stripe lost and listed, rest exact |

## Damage simulation

    ./run_inflight_sim.sh [frames]             # default 55 (covers all 54 combinations)
    [FORMAT=pgm|fits] ./run_postflight.sh [archive] [out]

- `run_inflight_sim.sh` builds `mhab_ramsim`, **wipes and recreates `sim_run/`**,
  captures frames with deterministic RAM faults (monitored), and applies
  in-place storage damage across 9 scenarios.
- `run_postflight.sh` builds `mhab_postflight` if needed, decodes the archive
  (monitored, default `sim_run/archive` -> `sim_run/recovered`), and runs
  `sim_damage.py verify` when `ram_damage.csv` and `storage_damage.csv` exist
  and `FORMAT=pgm`.
- Outputs in `sim_run/`: `archive/`, `recovered/`, `ram_damage.csv`,
  `storage_damage.csv`, `report.csv`, `inflight.log`, `postflight.log`, and
  `monitor/` (`*_samples.csv`, `*_summary.txt`).
- To monitor any other command:

      python3 monitor.py --label name --out dir -- command args...

  Power is the sum of Pi 5 PMIC rails (`vcgencmd pmic_read_adc`), so it reads
  lower than a USB-C meter (no 5 V USB devices or regulator losses) and does
  not include disk writeback after the process exits.

## License

The code in this repository is under the MIT License, see [LICENSE](LICENSE).

`mhab_postflight` and `mhab_test` are built against
[ezpwd-reed-solomon](https://github.com/pjkundert/ezpwd-reed-solomon), which is
not included here and is licensed under GPLv3 (or commercially). If you
distribute those two compiled programs, the GPLv3 terms apply to them. The
flight program does not use ezpwd.
