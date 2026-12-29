# ZWO ASI2600MM Pro, serial number 212a0a192a050900

This report describes what was measured on a second ZWO ASI2600MM Pro (monochrome, cooled CMOS camera) with
pyobs-asi in December 2026, and compares it with the first unit,
[1d22d2002b020900](../1d22d2002b020900/README.md). The methods are the same and are described in the report of the
first unit; this report only gives the results and what differs. Notes that apply to every unit of the model (SDK,
driver, recommended settings) are in the [model notes](../README.md).

Each statement is marked as **measured** (own data, linked below), **inferred** (a conclusion from the data that was not
checked separately) or **from the SDK** (a value the camera reports about itself).

## Summary

The two units are nearly identical. All differences are within a few percent, except the exposure offset at short
exposures (measured).

- **Gain** within 1.2% of the first unit at all nine gains, 0.258 e-/ADU at gain 100.
- **Read noise** 3.5 e- at gain 0, 1.5 e- at gain 100. The high conversion gain mode switches on between gain 95 and
  100.
- **Dark current** 0.0013 e-/s at 0 °C and 0.0003 e-/s at -10 °C (300 s darks), halving every 4.7 °C. Within 10% of
  the first unit.
- **Salt-and-pepper noise:** 0.7% (warm) and 1.0% (cold) of the pixels, like the first unit.
- **Readout:** 0.556 s per full frame, the same as the first unit.
- **Short exposures:** the camera collects about 50 µs more light than set, against 92 µs on the first unit.

## Setup

As for the first unit: Linux host, camera on a USB 3.0 port of the mainboard (5 Gb/s), official SDK 1.41 from `sdk/`,
pyobs-core 2.28.3, `usbfs_memory_mb` = 200. 16 bit, binning 1, high speed mode off, offset 50 unless stated otherwise.
All measurements were made with `tools/characterize.py` on 1 December 2026. The sensor was at 24.5 to 27 °C with the
cooler off. Camera properties as reported by the SDK: [meta.json](meta.json), the same as for the first unit.

## Gain, read noise and full well (measured)

Photon transfer as for the first unit, with a dimmed DC lamp so that even at gain 300 the shortest exposure is 4.5 ms.
Data: [flat.csv](flat.csv), [bias.csv](bias.csv).

| Gain | e-/ADU | Fit error | Unit 1 | Read noise [e-] | Unit 1 | Full scale [e-] |
|---|---|---|---|---|---|---|
| 0 | 0.787 | 0.2% | 0.783 | 3.5 | 3.5 | 51168 |
| 25 | 0.589 | 0.2% | 0.584 | | 3.4 | 38218 |
| 50 | 0.437 | 0.5% | 0.441 | 3.3 | 3.3 | 28448 |
| 75 | 0.327 | 0.2% | 0.330 | 3.2 | 3.2 | 21297 |
| 100 | 0.258 | 0.2% | 0.255 | 1.5 | 1.4 | 16771 |
| 150 | 0.144 | 0.2% | 0.142 | 1.4 | 1.4 | 9370 |
| 200 | 0.081 | 0.1% | 0.081 | 1.4 | 1.3 | 5278 |
| 250 | 0.045 | 0.4% | 0.045 | | 1.3 | 2951 |
| 300 | 0.025 | 0.5% | 0.026 | 1.3 | 1.3 | 1654 |

![Photon transfer and linearity](images/flat.png)

- Gains 0 to 75 follow the law of the first unit, `0.783 * 10^(-gain/200)` e-/ADU, within 1%. Gains 100 to 300 are
  3% to 4% above it. The first unit shows the same step (see the [model notes](../README.md#both-units)).
- No bias frames were taken at gains 25 and 250, so there is no read noise for them. Their full scale uses the bias
  from the fit intercept.
- The read noise in ADU is 1% to 3% higher than on the first unit at every gain (5.72 instead of 5.66 ADU at gain
  100). In electrons it is about 2% higher (1.48 instead of 1.44 e- at gain 100).
- **Linearity was not measured.** The dimmed lamp drifted by up to 3% between the points of a series, so the
  nonlinearity column in [flat.csv](flat.csv) shows the lamp, not the sensor. Each pair of frames was taken back to
  back and corrected for drift, so the gain is not affected. For linearity from 1 to 20 ms see the next section.
- A first run with a brighter lamp ([flat_bright.csv](flat_bright.csv)) is not used: at high gains its exposures went
  down to 90 µs, where the exposure time comes in steps, and the fit errors were 1% to 8%.

## High conversion gain switch (measured)

Bias frames at gains 75 to 100 in steps of 5, offset 50. Data: [bias.csv](bias.csv).

| Gain | 75 | 80 | 85 | 90 | 95 | 100 |
|---|---|---|---|---|---|---|
| Read noise [ADU] | 9.76 | 10.30 | 10.85 | 11.43 | 12.08 | 5.72 |
| Bias [ADU] | 496.6 | 496.4 | 496.2 | 496.0 | 495.9 | 500.3 |

The high conversion gain mode switches on between gain 95 and 100, most likely at 100. Gains 96 to 99 were not
tested. The bias level jumps by 4.4 ADU at the switch.

## Offset, bias level and clipping (measured)

Bias frames at gains 0 to 700 and offsets 0 to 240, sensor at about 25 °C. Data: [bias.csv](bias.csv).

![Bias level, read noise and clipping vs gain](images/bias.png)

The same as for the first unit: offset 0 clips 50% to 70% of the pixels at every gain, the lowest clean offset is 10
up to gain 200, 50 up to gain 300 and 240 up to gain 400. The bias levels agree with the first unit to 1 ADU up to
gain 300.

## Short exposures (measured)

Gain 100, sensor at 26 °C, with a 25 ms reference exposure between the points to correct lamp drift (the brighter
lamp). Data: [short.csv](short.csv).

![Level vs exposure time](images/short.png)

- From 5 ms to 20 ms (64% of full scale) the level is within 0.25% of a straight line, at 1 and 2 ms within 1%.
- The line crosses the bias at -49 µs: every exposure collects about 50 µs more light than set. The first unit had
  92 µs. Whether this is a difference between the units or between the two setups is not known, there is one run
  for each.
- 32 µs and 50 µs give the same level, about as much as 96 µs on the line. This is the same as on the first unit.
- 100 µs gives as much light as 175 µs, 200 µs as much as 252 µs. Combined with the flats at gain 300 (90 and 122 µs
  gave the same level, and 165 and 224 µs) the exposure time seems to come in steps of roughly 70 µs below about
  0.3 ms (inferred).

## Dark current vs temperature (measured)

Cooler targets from 15 °C down to -10 °C in steps of 5 °C, gain 100, offset 50, cap on, as for the first unit. Dark
current converted with 0.258 e-/ADU. Data: [temperature.csv](temperature.csv), temperature log:
[templog.csv](templog.csv).

![Noise and dark current vs temperature](images/temperature.png)

| Target | 15 °C | 10 °C | 5 °C | 0 °C | -5 °C | -10 °C |
|---|---|---|---|---|---|---|
| Dark current, 300 s [e-/s] | 0.0129 | 0.0060 | 0.0029 | 0.0013 | 0.00065 | 0.00031 |
| Unit 1 [e-/s] | 0.012 | | | 0.0012 | | 0.00028 |

- The dark current halves every 4.7 °C (300 s darks) of cooling. The first unit: 4.6 °C.
- The 60 s darks agree with the 300 s darks down to 5 °C and are lower below that, up to a factor of 3 at -10 °C.
  The first unit showed the same. At -10 °C the difference is 0.05 ADU after 60 s, less than the bias level changes
  with temperature, so the 60 s darks cannot measure such low dark currents (inferred, see the
  [model notes](../README.md#both-units)).
- The read noise does not change with temperature (5.73 to 5.75 ADU). The bias level rises by 0.07 ADU from 15 °C to
  -10 °C.
- Pixels more than 20 times the bias noise above the median after 300 s: 0.49% at 15 °C, 0.10% at -10 °C.

## Salt-and-pepper noise (measured)

60 full-frame bias frames at 26.5 °C (cooler off) and at -5.6 °C, gain 100, offset 50. Data: [pixels.csv](pixels.csv).

| | 26.5 °C | -5.6 °C | Unit 1 |
|---|---|---|---|
| Median pixel noise | 4.28 ADU | 4.07 ADU | 4.0 to 4.3 ADU |
| Noisy pixels (more than 5x the median) | 0.72% | 0.98% | 0.7% / 1.0% |
| Of these on two clean levels (sample) | 9% | 12% | about 10% |
| Mean more than 20 ADU off the median | 1115 | 2474 | 1000 to 2700 |

As on the first unit, cooling does not help.

## Readout and binning (measured)

Data: [readout.csv](readout.csv). The same as for the first unit within 0.002 s: 0.556 s per full frame at every
binning, 0.424 s (16 bit) and 0.360 s (8 bit) with high speed mode, which raises the read noise from 5.71 to 9.68 ADU.

## Cooling (measured)

- From 24.5 °C to -5 °C in 16 min with the 2 °C/min ramp of the script. Power at the setpoints (sensor at 24.5 to
  26.5 °C with the cooler off): 47% to 66% at -5 °C, 63% to 68% at -10 °C.
- With the script's 5 °C steps the sensor went at most 0.6 °C past the setpoint.
- Near the 15 °C setpoint (cooler at 4% to 13% power) the fan switched on and off audibly. It was not checked
  whether it stops doing so at higher power.

## Cooling during a restart (measured)

Can the camera stay cold while the module restarts, without the warm-up? No. Measured on 4 December 2026 with SDK 1.41,
sensor at 22 to 26 °C with the cooler off. The camera was cooled to -5 °C and closed, opened again after 4 to 30 s, and
the cooler was switched on again at once. Data: [restart.csv](restart.csv).

| Test | Before | Highest | Back at -5 °C after |
|---|---|---|---|
| F: closed with `ASICloseCamera`, 5 s | -5.8 °C | 3.0 °C | 207 s |
| E: process exits without closing, 5 s | -5.0 °C | 2.8 °C | 205 s |
| G: process exits without closing, 30 s | -5.8 °C | 2.8 °C | not waited for |
| H: like E, 4 s, setpoint -40 °C for the first 90 s | -4.9 °C | 2.8 °C | 195 s |
| I: the same again | -4.8 °C | 2.7 °C | 197 s |

- `ASICloseCamera` switches the cooler off. If the process exits without it, the cooler keeps running, but the sensor
  drifts (13.4 to 12.7 °C in 30 s at a setpoint of 14 °C). So the SDK regulates, not the camera, and the cooler stays
  at its last power (inferred).
- Opening the camera switched the cooler off every time. The SDK then starts again at 0% power and needs about 140 s to
  get back to the 50% that -5 °C takes. With a setpoint of -40 °C (H and I) it takes about 90 s, but the power only
  rises faster after the first 30 s or so, too late to make the jump smaller.
- The sensor warms up at up to about 20 °C/min at first, against the 2 °C/min that pyobs-asi allows. The jump should
  grow with the distance to ambient (inferred): at 14 °C it was only 1 to 3 °C (tests A to D).
- `pyobsd restart` with the warm-up works (pyobs-asi 2.4.0, pyobs-core 2.37.2).

## Not done

- The long dark at -10 °C and a hot pixel list.
- Linearity over the full range (needs a lamp that is stable over minutes).
- Read noise at gains 25 and 250.
- A map of the noisy pixels.
- The exact exposure steps below 0.3 ms.

## Data files

All in this folder. The `.jsonl` files are the raw records written by `tools/characterize.py`; the `.csv` files with
the same name hold the same data as tables, with a `utc` column added.

| File | Content |
|---|---|
| [bias.csv](bias.csv) | bias level, noise and clipping for each gain and offset, including gains 75 to 100 in steps of 5 |
| [flat.csv](flat.csv) | photon transfer: signal, variance and nonlinearity per exposure (dimmed lamp) |
| [flat_bright.csv](flat_bright.csv) | first photon transfer run with a too bright lamp, not used |
| [short.csv](short.csv) | level vs exposure time from 32 µs to 20 ms |
| [temperature.csv](temperature.csv) | dark current, read noise and hot pixels per temperature |
| [templog.csv](templog.csv) | sensor temperature and cooler power of all runs |
| [restart.csv](restart.csv) | sensor temperature and cooler power when the camera is closed and opened again (not written by `tools/characterize.py`) |
| [pixels.csv](pixels.csv) | per-pixel noise statistics, salt-and-pepper noise |
| [readout.csv](readout.csv) | frame and download times, noise per mode and binning |
| [meta.json](meta.json) | camera properties and controls as reported by the SDK |
