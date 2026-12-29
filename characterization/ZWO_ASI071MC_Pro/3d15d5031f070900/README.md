# ZWO ASI071MC Pro, serial number 3d15d5031f070900

This report describes what was measured on one ZWO ASI071MC Pro (color, cooled CMOS camera) with pyobs-asi on
28 and 29 December 2026: bias level, offset, noise, noisy pixels, readout time, gain, linearity and exposure time. It
is mounted on a piggyback telescope on
the 50 cm telescope in Göttingen (`sz01`, module `asi071mc`). Notes that apply to every unit of the model (SDK,
driver, recommended settings) are in the [model notes](../README.md).

Each statement is marked as **measured** (own data, linked below), **inferred** (a conclusion from the data that was not
checked separately), **from the SDK** or **from the product page**.

**This report is preliminary.** The camera could not be cooled, because its temperature reading is wrong.

**Values from 28 December mix the colors.** The SDK had multiplied the red pixels by 1.2 and the blue ones by 1.98 (see
[white balance](#white-balance-measured)). This affects the noise in the sections on offset, noisy pixels and long darks.
Their values in electrons use a derived gain of `0.705 * 10^(-gain/200)` e-/ADU. The [measured
gain](#gain-and-linearity-measured) is 2% to 4% lower up to gain 240.

## Summary

- **Temperature reading is broken:** 110.9 °C in every reading, with the cooler off (measured). Not cooled for that
  reason.
- **Gain** is 0.690 e-/ADU at gain 0, 0.216 at gain 100 and 0.043 at gain 240 (measured).
- **Read noise** is 3.2 e- at gain 0, 2.5 e- at gain 100 and 2.1 e- at gain 240 (measured, RMS). The product page says
  2.3 e- at gain 240.
- **White balance changes the raw data.** With the defaults of the SDK and of pyobs-asi, red and blue pixels are
  multiplied by a factor. Only 50 is neutral (measured).
- **Exposures longer than 1 s last 0.52 to 0.61 s too long,** by a fixed rule (measured).
- **Offset 8, the default, is too low** above gain 0. Offset 50 is fine up to the highest gain (measured).
- **Noisy pixels:** 0.04% to 0.1% of the pixels have more than 5 times the median noise (measured).
- **Readout:** 0.46 s per full frame at 16 bit (measured).
- **Light reaches the sensor** in the closed, dark dome: 0.26 e-/s in green pixels (measured). The long darks are not
  usable for the gain or the dark current.

## Setup

- Camera in place at the telescope, no cap. Dome dark on 28 December, lights on in the closed
  dome on 29 December. The `asi071mc` module was off.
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

## White balance (measured)

Light frames of 0.5 s and bias frames at gain 0, central 1024 x 1024 pixels. Data: [whitebalance.csv](whitebalance.csv).

| White balance red / blue | Level red | green | blue | Bias noise red | green | blue |
|---|---|---|---|---|---|---|
| 60 / 99 (SDK default) | 3851 | 2641 | 1457 | 5.28 | 4.64 | 7.85 |
| 50 / 50 | 3246 | 2644 | 845 | 4.64 | 4.63 | 4.58 |

- **The setting multiplies the 16 bit raw values by setting / 50**: 1.2 for red and 1.98 for blue, signal and noise alike.
- With 50 / 50 all colors have the same gain and the same noise.
- pyobs-asi sets 75 / 99 by default. That is 1.5 for red (measured with a separate frame) and 1.98 for blue. One
  `DET-GAIN` then cannot be right for all pixels, and red pixels reach the end of the range at two thirds of the light.
- No detail is lost otherwise. All values are still multiples of 4, so the factor is applied to the 14 bit data.

## Gain and linearity (measured)

Pairs of light frames at white balance 50 / 50 and offset 50, for each color on its own, central 1024 x 1024 pixels.
Data: [light.csv](light.csv).

| Gain | e-/ADU | Read noise [ADU] | Read noise [e-] | Full scale [e-] |
|---|---|---|---|---|
| 0 | 0.690 | 4.6 | 3.2 | 45,100 |
| 50 | 0.386 | 7.1 | 2.8 | 25,300 |
| 100 | 0.216 | 11.5 | 2.5 | 14,100 |
| 150 | 0.121 | 18.8 | 2.3 | 7,900 |
| 200 | 0.068 | 32 | 2.2 | 4,400 |
| 240 | 0.043 | 50 | 2.1 | 2,800 |
| 300 | 0.024 | 87 | 2.1 | 1,600 |

![Gain and exposure time](images/light.png)

- The colors agree within 1% to 3%. The table gives their mean.
- **The gain is the limit for low signal.** As on other cameras the noise grows more slowly for bright pixels, so the
  apparent gain rises with the signal, at gain 0 to 0.80 at 57,000 ADU.
- **The gain law** `10^(-gain/200)` holds within 2% up to gain 240. At gain 300 it gives 0.022 instead of 0.024.
- **Full scale** is the end of the 16 bit range. No saturation below that was seen. The product page says 46 ke-.
- **Linearity:** within about 1% for exposures of 0.1 to 1 s at gains 0 to 100. At gains 200 to 300 weak signals in
  exposures below about 0.05 s are 1.5% to 4% too high. The cause is not known.
- Reference frames in a first series shortly before showed a light level steady within 0.3% per gain. This series had
  no reference frames.

## Exposure time (measured)

Green pixels at gain 0, short exposures at gain 240. Data: [exposure_scan.csv](exposure_scan.csv),
[exposure.csv](exposure.csv), [short.csv](short.csv).

| Requested | Extra time |
|---|---|
| 0.2 to 0.999 s | 0 (reference, within 0.002 s) |
| 1.0 s | 0.02 s |
| 1.001 s | 0.52 s |
| 1.02 s | 0.60 s |
| 1.1 / 1.2 / 1.3 s | 0.52 s |
| 1.15 / 1.25 s | 0.58 s |
| 2 s | 0.53 s |
| 4 s | 0.55 s |

- **Above 1 s the camera collects light for 0.52 to 0.61 s longer than requested.** The real time is the requested one,
  rounded up to the next 0.1 s, plus 0.52 s. This fits all 48 frames from 1 to 4 s within 0.03 s. Four frames of 1.5 s
  agree within 0.001 s.
- It does not depend on the frame size, the USB bandwidth setting, high speed mode or the SDK version (1.39 and 1.41), and
  it is the same in video mode.
- The time until the frame is ready grows by the same amount. At 10 to 30 s it is still 0.78 to 0.82 s longer than the
  exposure, against 0.77 s at 1.5 to 4 s, so the extra time stays about the same (inferred).
- Steps of 0.1 s point to a software timer in the SDK or the camera that takes over above 1 s (inferred). Whether the
  extra time is added at the start or at the end is not known.
- With pyobs-asi up to 2.4.0 `EXPTIME` in the header is too short by about 26% at 2 s, and by 5% at 10 s and 0.9% at 60 s (inferred).
- The [ASI2600MM Pro](../../ZWO_ASI2600MM_Pro/README.md) does not do this: its light series up to 3.8 s shows less than
  0.07 s.
- Very short exposures give too little light compared to 10 ms: 44% of it at 0.2 ms, 82% at 0.5 ms, 91% at 1 ms and
  96% at 2 ms. From 5 ms on it is within 5%.

## Response to light and dirt (measured)

20 full frames at two light levels at gain 0.

- Pixels differ by 0.3% (RMS) in their response. Only 21 pixels differ by more than 20% from their neighbors.
- **Dirt:** a thin line, probably a hair or a scratch, runs from about x = 500, y = 1950 to x = 2600, y = 2280. There are
  several dark specks, the largest at x = 4680, y = 3030 and x = 100, y = 2930 (raw frame, without the flip of the module).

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
- **White balance 50 / 50** in `tools/characterize.py`. Then repeat the bias and pixel steps.
- **`flat` step of the script** for color cameras. It takes the statistics over all colors, so the light series here was
  taken with a separate small script.
- **Preset for this model** in pyobs-asi, so that `DET-GAIN` is right.
- **Exposure time above 1 s:** find out if the extra time is at the start or at the end.

Open questions:

- Why does the bias level rise so steeply above gain 200?
- Why are weak signals at high gain a few percent too high?

## Data files

All in this folder. The `.jsonl` files are the raw records written by `tools/characterize.py` or by the
script for the light series; the `.csv` files with the
same name hold the same data as tables, with a `utc` column added.

| File | Content |
|---|---|
| [bias.csv](bias.csv) | bias level and noise per gain and offset |
| [pixels.csv](pixels.csv) | statistics of the temporal noise of every pixel at three gains |
| [light.csv](light.csv) | signal and variance of light frames per gain, exposure time and color |
| [exposure.csv](exposure.csv) | level and duration for exposures of 0.2 to 7 s |
| [exposure_scan.csv](exposure_scan.csv) | level, duration and extra time for 0.95 to 30 s, with different settings and two SDK versions |
| [short.csv](short.csv) | level for exposures of 32 µs to 0.3 s at gain 240 and white balance 60 / 99 |
| [whitebalance.csv](whitebalance.csv) | level and noise per color for two white balance settings |
| [readout.csv](readout.csv) | time per frame per binning, bit depth and speed mode |
| [gain.csv](gain.csv) | long darks with light on the sensor, not usable for the gain |
| [templog.csv](templog.csv) | the wrong temperature readings |
| [meta.json](meta.json) | camera properties and controls as reported by the SDK |
