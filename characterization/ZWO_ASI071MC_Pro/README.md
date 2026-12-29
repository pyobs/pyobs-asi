# ZWO ASI071MC Pro

Notes on the ZWO ASI071MC Pro (color, cooled CMOS camera) that apply to every unit of this model when driven by
pyobs-asi: SDK and driver behaviour and recommended settings. The recommendations are based on uncooled measurements
without a light source on one unit, so they are preliminary. The measurements are per unit:

| Serial number | Measured | Report |
|---|---|---|
| 3d15d5031f070900 | December 2026 (uncooled, no light source) | [3d15d5031f070900/README.md](3d15d5031f070900/README.md) |

The serial number is the one ZWO's software shows (`ASIGetSerialNumber` in the SDK).

## Camera properties

From the [product page](https://www.zwoastro.com/product/zwo-asi071mc-p/) (read on 28 December 2026) and as reported by
the SDK (full list in [meta.json](3d15d5031f070900/meta.json)):

| Property | Value |
|---|---|
| Sensor | Sony IMX071, color (product page), 4944 x 3284 pixels of 4.78 µm (both) |
| A/D converter | 14 bit (both). In 16 bit frames all values are multiples of 4 |
| Full well | 46 ke- (product page) |
| Read noise | 2.3 e- at 24 dB, which is gain 240 (product page) |
| Cooling | two stages, 35 to 40 °C below an ambient of 30 °C, less when it is colder (product page) |
| Power for the cooler | 11 to 14 V, 12 V at 3 A recommended (product page) |
| Shutter | none (SDK) |
| Binning | 1, 2, 3, 4 (SDK) |
| Exposure | 32 µs to 2000 s (SDK) |
| Gain | 0 to 600, default 0 (SDK) |
| Offset | 0 to 80, default 8 (SDK) |
| Cooler target | -40 to 30 °C (SDK) |

The product page gives no numbers for dark current, QE and e-/ADU.

## Recommended use

- **Set gain and offset in the module config.** There is no preset for this camera in pyobs-asi, so without them the
  module uses the SDK defaults, gain 0 and offset 8.
- **Set the white balance to 50 / 50.** Any other value multiplies the red and blue raw data (see
  [white balance](3d15d5031f070900/README.md#white-balance-measured)). pyobs-asi sets 75 / 99. From the
  next release after 2.4.0 it can be changed with `white_balance: [50, 50]` in the config.
- **Mind the exposure time above 1 s.** The camera exposes 0.52 to 0.61 s longer than requested (see
  [exposure time](3d15d5031f070900/README.md#exposure-time-measured)).
- **Use offset 50 for any gain above 0.** Offset 8 cuts off the lower end of the noise (see
  [offset](3d15d5031f070900/README.md#bias-level-and-offset-measured)).
- **Stay at or below gain 240.** Above gain 200 the bias level rises steeply, and at gain 600 it takes up to a third of
  the range.
- **Do not trust `DET-GAIN`** in frames of this model taken with pyobs-asi 2.4.0 or older (see below).
- **Cap the telescope for darks.** The camera has no shutter.

## Software notes

- **`ElecPerADU` depends on the gain, and refers to 14 bit values (measured, inferred).** The SDK reported 0.0892 when
  the camera had been left at gain 300 and 0.1779 after gain 240, a factor of 2.0 as expected for 60 gain units
  (6 dB). In 16 bit frames one 14 bit step is 4 ADU, so the value has to be divided by 4: 0.0445 e-/ADU at gain 240 and,
  with the gain law, 0.705 e-/ADU at gain 0. That gives a full scale of 46.2 ke- at gain 0, the full well of the product
  page. The measured gain is 0.690 e-/ADU at gain 0 and 0.043 at gain 240, 2% to 4% lower.
- **`DET-GAIN` is probably wrong up to pyobs-asi 2.4.0 (from the code, not tested on a frame).** For cameras without a
  preset pyobs-asi wrote `ElecPerADU` as it was read, without scaling it to the gain and without the factor of 4. From
  the next release the keyword is left out for them. It can be set with `fits_headers` in the config. The calibration
  in pyobs-core needs it.
- **`tools/characterize.py`** has defaults for the ASI2600. For this camera give `--gains` up to 600 and `--offsets` up
  to
  80.
- The kernel logs a `reset SuperSpeed USB device` when the camera is opened and during use, as on the
  [ASI2600MM Pro](../ZWO_ASI2600MM_Pro/README.md#both-units).

## Open problems

The only unit measured so far reports a wrong sensor temperature, so nothing is known about cooling and dark current.
See the [unit report](3d15d5031f070900/README.md#not-done-and-open-questions).
