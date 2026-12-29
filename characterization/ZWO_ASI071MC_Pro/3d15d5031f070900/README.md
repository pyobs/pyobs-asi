# ZWO ASI071MC Pro, serial number 3d15d5031f070900

This report describes what was measured on one ZWO ASI071MC Pro (color, cooled CMOS camera) with pyobs-asi on
28 December 2026: bias level, offset, noise, noisy pixels and readout time. It is mounted on a piggyback telescope on
the 50 cm telescope in Göttingen (`sz01`, module `asi071mc`). Notes that apply to every unit of the model (SDK,
driver, recommended settings) are in the [model notes](../README.md).

Each statement is marked as **measured** (own data, linked below), **inferred** (a conclusion from the data that was not
checked separately), **from the SDK** or **from the product page**.

**This report is preliminary.** The camera could not be cooled, because its temperature reading is wrong, and there was
no light source. The gain was not measured. Values in electrons use `0.705 * 10^(-gain/200)` e-/ADU, derived from the
SDK value and the full well of the product page (see the [model notes](../README.md#software-notes)).

## Summary

- **Temperature reading is broken:** 110.9 °C in every reading, with the cooler off (measured). Not cooled for that
  reason.
- **Read noise** of the median pixel is about 3.4 e- at gain 0, 2.7 e- at gain 100 and 2.3 e- at gain 240 (measured in
  ADU, converted with the derived gain). The product page says 2.3 e- at gain 240.
- **Offset 8, the default, is too low** above gain 0. Offset 50 is fine up to the highest gain (measured).
- **Noisy pixels:** 0.04% to 0.1% of the pixels have more than 5 times the median noise (measured).
- **Readout:** 0.46 s per full frame at 16 bit (measured).
- **Light reaches the sensor** in the closed, dark dome: 0.26 e-/s in green pixels (measured). The long darks are not
  usable for the gain or the dark current.

## Setup

- Camera in place at the telescope, dome dark, no cap. The `asi071mc` module was off.
- Host iag50cam, USB 3.0 (5 Gbit/s), SDK 1.41 from ASIStudio, zwoasi 0.2.0, `tools/characterize.py` of pyobs-asi
  `develop` after 2.4.0, `usbfs_memory_mb` = 200.
- 16 bit, binning 1, high speed mode off, cooler off, offset 50 unless stated otherwise. The sensor temperature is not
  known. The other camera on the telescope read 7 °C.
- Camera properties as reported by the SDK: [meta.json](meta.json).

## Temperature reading (measured)

The SDK returned 110.9 °C in all readings of the day, before and after opening the camera again, with the cooler off and
0% power. Data: [templog.csv](templog.csv). It cannot be real, because the noise is as low as on the product page and
the camera stood in an unheated dome.

- The cause is not known. A missing 12 V supply is one possibility, a broken sensor another. The product page does not
  say if the sensor needs the supply.
- **Do not switch on the cooler until this is solved.** The camera would regulate on a wrong temperature and could run
  at full power all the time (inferred). A cooling run was started by mistake and stopped after about 20 s. The cooler
  was off afterwards.

## Bias level and offset (measured)

Bias pairs at 32 µs, gains 0 to 600 and offsets 0 to 80. Data: [bias.csv](bias.csv).

![Bias level, read noise and clipping vs gain](images/bias.png)

Noise in ADU against offset. If the offset is high enough, the noise does not depend on it:

| Gain | Offset 0 | 8 | 20 | 50 | 80 | Bias level at offset 50 [ADU] |
|---|---|---|---|---|---|---|
| 0 | 4.28 | 5.64 | 5.66 | 5.66 | 5.66 | 209 |
| 50 | 4.76 | 8.90 | 9.00 | 9.02 | 9.02 | 202 |
| 100 | 8.25 | 14.16 | 14.63 | 14.74 | 14.75 | 201 |
| 150 | 15.7 | 22.6 | 24.4 | 24.8 | 24.8 | 204 |
| 200 | 30.9 | 37.6 | 41.3 | 42.2 | 42.4 | 217 |
| 240 | 50.8 | 57.2 | 62.8 | 65.0 | 65.4 | 235 |
| 300 | 92.7 | 102.5 | 110.2 | 113.3 | 114.0 | 430 |
| 400 | 330 | 366 | 394 | 404 | 407 | 1532 |
| 500 | 1042 | 1155 | 1242 | 1277 | 1285 | 4832 |
| 600 | 3314 | 3670 | 3954 | 4064 | 4088 | 15380 |

- At offset 8 the noise is 4% too low at gain 100 and 12% at gain 240, because the lower end of the distribution is cut
  off. This also raises the mean of faint signals. At offset 50 it is within 1% at all gains.
- The column `clipped_frac` in the data is 0 everywhere, also at offset 0. The frames seem to be cut off a bit above 0
  (inferred), so this column does not show the problem on this camera.
- One offset unit is 4 ADU up to gain 240. Above that the bias level and the step per offset unit grow with the gain. At
  gain 600 and offset 80 the bias is 22,900 ADU, a third of the range.

## Noise and noisy pixels (measured)

60 full bias frames at 32 µs per gain. Data: [pixels.csv](pixels.csv).

| Gain | Median pixel [ADU] | Median pixel [e-] | RMS of all pixels [ADU] | RMS [e-] | Noisy pixels (> 5x) |
|---|---|---|---|---|---|
| 0 | 4.83 | 3.4 | 5.69 | 4.0 | 0.041% |
| 100 | 11.98 | 2.7 | 14.79 | 3.3 | 0.099% |
| 240 | 51.98 | 2.3 | 64.92 | 2.9 | 0.082% |

- The value of the product page (2.3 e-) is the one of the median pixel. The noise of a whole frame is about 25% higher,
  because of the noisier pixels.
- `DET-RON` is 2.3 in the config of the module. That fits gain 240 only. The config sets no gain, so the module runs at
  gain 0, with 3.4 e- (median) to 4.0 e- (RMS).
- At gain 0 the noise is only a bit larger than the step of 4 ADU of the 14 bit converter.
- At gain 240, 72 of the 86 noisy pixels in a random sample of 100,000 sit on two levels. At gain 0 (2 of 42) and
  gain 100 (6 of 93) the coarse steps may hide this (inferred).

## Readout (measured)

Full frame at 32 µs, gain 100, high speed mode off, median of five frames. Data: [readout.csv](readout.csv).

| Binning | Frame size | 16 bit | 8 bit |
|---|---|---|---|
| 1 | 4944 x 3284 | 0.464 s | 0.419 s |
| 2 | 2472 x 1642 | 0.526 s | 0.483 s |
| 3 | 1648 x 1094 | 0.512 s | 0.473 s |
| 4 | 1232 x 820 | 0.504 s | 0.461 s |

Binning does not make it faster. High speed mode changes the times by at most 0.04 s and not the noise. The product page
gives 10 frames per second at 14 bit, which is probably video mode (inferred). This measurement used single exposures.

## Long darks: light on the sensor (measured)

Pairs of 30, 100 and 300 s without a cap, meant for the gain from the dark current. Data: [gain.csv](gain.csv).

Median signal in the central 512 x 512 pixels of the 300 s frame at gain 240:

| Pixel | Red | Green | Green | Blue |
|---|---|---|---|---|
| Signal [ADU] | 360 | 1764 | 1776 | 1460 |
| Signal [e-/s] | 0.05 | 0.26 | 0.26 | 0.22 |

- **The signal depends on the color of the pixel, so most of it is light and not dark current.** It is even across the
  cutout. Where it comes from is not known (sky through the closed dome, or lamps and LEDs inside).
- It changed: in the 300 s pairs at gains 0 and 240 the two frames differ strongly.
- The dark current is at most the 0.05 e-/s of the red pixels, at an unknown temperature.
- **Do not use [gain.csv](gain.csv) and [gain.png](images/gain.png) for the gain.** The fits are wrong because of the
  changing light. They are kept because they document the light.

## Not done and open questions

To do:

- **Check the 12 V supply and the temperature reading.** Everything with cooling depends on it: dark current and hot
  pixels against temperature, noisy pixels when cold, and cooler power.
- **Darks with a cap** on the piggyback telescope.
- **Gain, linearity, full well and short exposures** (`flat` and `short` steps) with a light source. This is a color
  camera and the script takes the statistics over all pixels of the mosaic. The script has to be checked for that first,
  above all for the linearity and the saturation.
- **Preset for this model** in pyobs-asi once the gain is measured, so that `DET-GAIN` is right.

Open questions:

- Why does the bias level rise so steeply above gain 200?
- Does the gain law hold above gain 240? From 240 to 300 the noise grows by 1.7 instead of the 2.0 expected, from 300 to
  400 by 3.6 instead of 3.2.

## Data files

All in this folder. The `.jsonl` files are the raw records written by `tools/characterize.py`; the `.csv` files with the
same name hold the same data as tables, with a `utc` column added.

| File | Content |
|---|---|
| [bias.csv](bias.csv) | bias level and noise per gain and offset |
| [pixels.csv](pixels.csv) | statistics of the temporal noise of every pixel at three gains |
| [readout.csv](readout.csv) | time per frame per binning, bit depth and speed mode |
| [gain.csv](gain.csv) | long darks with light on the sensor, not usable for the gain |
| [templog.csv](templog.csv) | the wrong temperature readings |
| [meta.json](meta.json) | camera properties and controls as reported by the SDK |
