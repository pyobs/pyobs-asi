import asyncio
import logging
import threading
import time
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import zwoasi as asi  # type: ignore
from numpy.typing import NDArray
from pyobs.events import ModeChangedEvent
from pyobs.images import Image
from pyobs.interfaces import (
    Binning,
    BinningCapabilities,
    BinningState,
    GainState,
    IBinning,
    ICooling,
    IGain,
    IImageFormat,
    ImageFormatCapabilities,
    ImageFormatState,
    IMode,
    ITemperatures,
    IWindow,
    ModeCapabilities,
    ModeState,
    SensorReading,
    TemperaturesState,
    WindowCapabilities,
    WindowState,
)
from pyobs.mixins import CoolingRampMixin
from pyobs.modules.camera.basecamera import BaseCamera
from pyobs.utils import exceptions as exc
from pyobs.utils.enums import ExposureStatus, ImageFormat
from pyobs.utils.frameheader import FrameSettings, make_frame_header

from .blocking import BlockingSdkMixin
from .presets import GAIN_GROUP, PRESETS, CameraPreset, detector_gain, real_exposure_time

log = logging.getLogger(__name__)

FORMATS = {
    ImageFormat.INT8: asi.ASI_IMG_RAW8,
    ImageFormat.INT16: asi.ASI_IMG_RAW16,
    ImageFormat.RGB24: asi.ASI_IMG_RGB24,
}

# reading out a frame after exposure can take longer than the other SDK calls above, depending on
# sensor resolution/image format.
_READOUT_TIMEOUT = 30.0

# the SDK reports a temperature of exactly 0.0 until its first temperature update arrives after open(), so the module
# waits this long for a non-zero value. After that 0.0 is accepted, because the sensor can really be at 0 degC.
_TEMPERATURE_READY_TIMEOUT = 5.0
_TEMPERATURE_READY_POLL = 0.1

# the exposure-wait loop's own timeout needs to cover the actual exposure time plus some margin
# for overhead -- exposure_time alone would be too tight.
_EXPOSURE_WAIT_MARGIN = 30.0


def binned_roi(window: tuple[int, int, int, int], binning: int) -> tuple[int, int, int, int]:
    """Converts a window in unbinned pixels to the ROI the SDK wants.

    The SDK takes start and size in binned pixels, with a width that is a multiple of 8 and a height that is a
    multiple of 2, so the window is shrunk to fit.

    Args:
        window: Left, top, width and height in unbinned pixels.
        binning: Binning factor.

    Returns:
        Start x, start y, width and height in binned pixels.
    """
    left, top, width, height = (int(v) for v in window)
    return left // binning, top // binning, max(8, width // binning // 8 * 8), max(2, height // binning // 2 * 2)


def unbinned_window(roi: tuple[int, int, int, int], binning: int) -> tuple[int, int, int, int]:
    """Converts an ROI in binned pixels, as the SDK reports it, to a window in unbinned pixels."""
    return roi[0] * binning, roi[1] * binning, roi[2] * binning, roi[3] * binning


class AsiCamera(BlockingSdkMixin, BaseCamera, IWindow, IBinning, IImageFormat, IGain, IMode, ITemperatures):
    """A pyobs module for ASI cameras.

    For cameras with a preset (see presets.py) the gain and offset are set by the group ``Gain`` of IMode, e.g. the
    modes ``Low noise`` and ``High capacity`` of the ASI2600MM Pro.
    """

    __module__ = "pyobs_asi"

    def __init__(
        self,
        camera: str,
        sdk: str = "/usr/local/lib/libASICamera2.so",
        gain: float | None = None,
        offset: float | None = None,
        white_balance: tuple[int, int] = (75, 99),
        **kwargs: Any,
    ):
        """Initializes a new AsiCamera.

        Args:
            camera: Name of camera to use.
            sdk: Path to .so file from ASI SDK.
            gain: Gain at start-up and after a reset. Default: the default mode of the camera preset, or the default
                gain of the camera if there is no preset.
            offset: Offset at start-up and after a reset, same defaults as the gain.
            white_balance: White balance for red and blue. Color cameras multiply the raw values of these pixels by the
                setting / 50 (measured on the ASI071MC Pro), so use [50, 50] for unchanged raw data.
        """
        BaseCamera.__init__(self, **kwargs)

        self._camera_name = camera
        self._sdk_path = sdk
        self._camera: asi.Camera | None = None
        self._camera_info: dict[str, Any] = {}
        self._white_balance_red, self._white_balance_blue = white_balance

        self._window = (0, 0, 0, 0)
        self._binning = 1
        self._image_format = ImageFormat.INT16

        # gain and offset: given value, else default mode of the preset, else (after open) the SDK default
        self._preset: CameraPreset | None = PRESETS.get(camera)
        mode = self._preset.modes[self._preset.default_mode] if self._preset is not None else None
        self._use_sdk_defaults = gain is None and offset is None and mode is None
        self._default_gain: float = gain if gain is not None else (mode.gain if mode is not None else 1.0)
        self._default_offset: float = offset if offset is not None else (mode.offset if mode is not None else 50.0)
        self._gain: float = self._default_gain
        self._gain_offset: float = self._default_offset

        # The ASI SDK is not thread-safe: the 5s temperature poll and in-progress exposure
        # threads would otherwise hit the same camera handle concurrently.
        self._sdk_lock = threading.Lock()

        self.add_background_task(self._temperature_thread, True)

    async def open(self) -> None:
        """Open module."""

        def _open() -> tuple[dict[str, Any], int, tuple[int, int, int, int], dict[str, Any]]:
            asi.init(self._sdk_path)

            num_cameras = asi.get_num_cameras()
            if num_cameras == 0:
                raise ValueError("No cameras found")

            # index() raises ValueError, if camera could not be found
            cameras_found = asi.list_cameras()
            camera_id = cameras_found.index(self._camera_name)

            self._camera = asi.Camera(camera_id)
            camera_info = self._camera.get_camera_property()

            # Set some sensible defaults. They will need adjusting depending upon
            # the sensitivity, lens and lighting conditions used.
            self._camera.disable_dark_subtract()
            self._camera.set_control_value(asi.ASI_WB_B, self._white_balance_blue)
            self._camera.set_control_value(asi.ASI_WB_R, self._white_balance_red)
            self._camera.set_control_value(asi.ASI_GAMMA, 50)
            self._camera.set_control_value(asi.ASI_FLIP, 0)
            self._camera.set_image_type(asi.ASI_IMG_RAW16)

            # enabling image mode
            self._camera.stop_video_capture()
            self._camera.stop_exposure()

            # get initial window and binning
            binning = self._camera.get_bin()
            # the SDK reports the ROI in binned pixels, the window is in unbinned pixels
            roi = self._camera.get_roi()
            return (
                camera_info,
                binning,
                unbinned_window((roi[0], roi[1], roi[2], roi[3]), binning),
                self._camera.get_controls(),
            )

        self._camera_info, self._binning, self._window, controls = await self._run_blocking_or_raise(
            _open, lock=self._sdk_lock
        )

        # cameras without a preset: use the defaults of the camera itself
        if self._use_sdk_defaults and "Gain" in controls and "Offset" in controls:
            self._default_gain = self._gain = float(controls["Gain"]["DefaultValue"])
            self._default_offset = self._gain_offset = float(controls["Offset"]["DefaultValue"])

        await self._wait_for_temperature()

        log.info("Camera info:")
        for key, val in self._camera_info.items():
            log.info("  - %s: %s", key, val)

        await BaseCamera.open(self)

        # publish capabilities
        await self.comm.set_capabilities(
            IWindow,
            WindowCapabilities(
                full_frame_x=0,
                full_frame_y=0,
                full_frame_width=self._camera_info["MaxWidth"],
                full_frame_height=self._camera_info["MaxHeight"],
            ),
        )
        if "SupportedBins" in self._camera_info:
            await self.comm.set_capabilities(
                IBinning,
                BinningCapabilities(binnings=[Binning(x=b, y=b) for b in self._camera_info["SupportedBins"]]),
            )
        await self.comm.set_capabilities(IImageFormat, ImageFormatCapabilities(image_formats=list(FORMATS.keys())))
        await self.comm.set_capabilities(IMode, ModeCapabilities(modes=self._mode_options()))
        await self.comm.register_event(ModeChangedEvent)

        # publish initial states
        await self.comm.set_state(IWindow, WindowState(*self._window))
        await self.comm.set_state(IBinning, BinningState(x=self._binning, y=self._binning))
        await self._publish_gain()
        await self.comm.set_state(IImageFormat, ImageFormatState(image_format=self._image_format))

    async def _wait_for_temperature(self) -> None:
        """Wait until the SDK reports a temperature, it is 0.0 right after open() until the first update.

        Anything that reads the sensor temperature early, like a cooling ramp that starts at it, would otherwise
        start from 0 degC. If the temperature is still 0.0 after the timeout, it is taken as it is.
        """
        deadline = time.monotonic() + _TEMPERATURE_READY_TIMEOUT
        while await self._get_temperature() == 0.0 and time.monotonic() < deadline:
            await asyncio.sleep(_TEMPERATURE_READY_POLL)

    def _mode_options(self) -> dict[str, list[str]]:
        """Mode groups and their modes, empty for cameras without a preset."""
        return {GAIN_GROUP: list(self._preset.modes)} if self._preset is not None else {}

    def _current_modes(self) -> dict[str, str]:
        """Current mode per group, a group is missing if gain and offset do not match any of its modes."""
        if self._preset is not None:
            for name, mode in self._preset.modes.items():
                if (mode.gain, mode.offset) == (self._gain, self._gain_offset):
                    return {GAIN_GROUP: name}
        return {}

    async def _publish_gain(self) -> None:
        await self.comm.set_state(IGain, GainState(gain=self._gain, offset=self._gain_offset))
        await self.comm.set_state(IMode, ModeState(modes=self._current_modes()))

    async def reset(self, **kwargs: Any) -> None:
        """Reset gain, offset and image format to their defaults."""
        await BaseCamera.reset(self, **kwargs)
        await self.set_gain(self._default_gain)
        await self.set_offset(self._default_offset)
        await self.set_image_format(ImageFormat.INT16)

    async def _temperature_thread(self) -> None:
        """Periodically publishes temperature (and cooling) readings."""
        while True:
            if self._camera is not None:
                await self._publish_temperatures()
            await asyncio.sleep(5)

    async def _publish_temperatures(self) -> None:
        await self.comm.set_state(
            ITemperatures,
            TemperaturesState(readings=[SensorReading(name="CCD", value=await self._get_temperature())]),
        )

    async def set_window(self, left: int, top: int, width: int, height: int, **kwargs: Any) -> None:
        """Set the camera window.

        Args:
            left: X offset of window.
            top: Y offset of window.
            width: Width of window.
            height: Height of window.

        Raises:
            ValueError: If binning could not be set.
        """
        self._window = (left, top, width, height)
        log.info("Setting window to %dx%d at %d,%d...", width, height, left, top)
        await self.comm.set_state(IWindow, WindowState(x=left, y=top, width=width, height=height))

    async def set_binning(self, x: int, y: int, **kwargs: Any) -> None:
        """Set the camera binning.

        Args:
            x: X binning.
            y: Y binning.

        Raises:
            ValueError: If binning could not be set.
        """
        self._binning = x
        log.info("Setting binning to %dx%d...", x, x)
        await self.comm.set_state(IBinning, BinningState(x=x, y=y))

    async def _expose(self, exposure_time: float, open_shutter: bool, abort_event: asyncio.Event) -> Image:
        """Actually do the exposure, should be implemented by derived classes.

        Args:
            exposure_time: The requested exposure time in s.
            open_shutter: Whether or not to open the shutter.
            abort_event: Event that gets triggered when exposure should be aborted.

        Returns:
            The actual image.

        Raises:
            GrabImageError: If exposure was not successful.
        """
        if self._camera is None:
            raise ValueError("No camera initialised.")
        camera = self._camera

        image_format = FORMATS[self._image_format]

        # the window is in unbinned pixels, the SDK wants the ROI in binned pixels
        roi = binned_roi(self._window, self._binning)
        window = unbinned_window(roi, self._binning)
        log.info(
            "Set window to %dx%d at %d,%d (ROI %dx%d at %d,%d with %dx%d binning).",
            window[2],
            window[3],
            window[0],
            window[1],
            roi[2],
            roi[3],
            roi[0],
            roi[1],
            self._binning,
            self._binning,
        )

        log.info(
            "Starting exposure with %s shutter for %s seconds and %s gain...",
            "open" if open_shutter else "closed",
            exposure_time,
            self._gain,
        )

        def _start() -> datetime:
            camera.set_roi(*roi, self._binning, image_format)
            # set status and exposure time in us
            camera.set_control_value(asi.ASI_EXPOSURE, int(exposure_time * 1e6))
            # set gain and offset
            camera.set_control_value(asi.ASI_GAIN, int(self._gain))
            camera.set_control_value(asi.ASI_OFFSET, int(self._gain_offset))
            date_obs = datetime.now(UTC)
            camera.start_exposure()
            return date_obs

        date_obs = await self._run_blocking_or_raise(_start, lock=self._sdk_lock)
        await asyncio.sleep(0.01)

        # wait for image -- runs the whole poll loop as a single blocking call (see _run_blocking),
        # rather than polling get_exposure_status() every 10ms directly on the event loop. The SDK
        # lock is taken per get_exposure_status() call here, so the temperature poll can interleave.
        def _wait() -> Any:
            while True:
                with self._sdk_lock:
                    exposure_status = camera.get_exposure_status()
                if exposure_status != asi.ASI_EXP_WORKING or abort_event.is_set():
                    return exposure_status
                time.sleep(0.01)

        exposure_timeout = exposure_time + _EXPOSURE_WAIT_MARGIN
        status = await self._run_blocking_or_raise(_wait, timeout=exposure_timeout)

        if abort_event.is_set():
            await self._run_blocking_or_raise(camera.stop_exposure, lock=self._sdk_lock)
            await self._change_exposure_status(ExposureStatus.IDLE)
            raise InterruptedError("Aborted exposure.")
        if status != asi.ASI_EXP_SUCCESS:
            raise exc.GrabImageError(f"Could not capture image: {status}")

        log.info("Exposure finished, reading out...")
        await self._change_exposure_status(ExposureStatus.READOUT)

        def _readout() -> tuple[Any, Any]:
            buffer = camera.get_data_after_exposure()
            whbi = camera.get_roi_format()
            return buffer, whbi

        buffer, whbi = await self._run_blocking_or_raise(_readout, timeout=_READOUT_TIMEOUT, lock=self._sdk_lock)

        # decide on image format
        shape = [whbi[1], whbi[0]]
        data: NDArray[Any]
        if image_format == asi.ASI_IMG_RAW8:
            data = np.frombuffer(buffer, dtype=np.uint8)
        elif image_format == asi.ASI_IMG_RAW16:
            data = np.frombuffer(buffer, dtype=np.uint16)
        elif image_format == asi.ASI_IMG_RGB24:
            shape.append(3)
            data = np.frombuffer(buffer, dtype=np.uint8)
        else:
            raise exc.GrabImageError("Unknown image format.")

        data = data.reshape(shape)

        # special treatment for RGB images
        if image_format == asi.ASI_IMG_RGB24:
            # convert BGR to RGB
            data = data[:, :, ::-1]

            # now we need to separate the R, G, and B images
            # this is easiest done by shifting the RGB axis from last to first position
            # i.e. we go from RGBRGBRGBRGBRGB to RRRRRGGGGGBBBBB
            data = np.moveaxis(data, 2, 0)

        real_time = real_exposure_time(self._camera_name, exposure_time)
        image = Image(cast(NDArray[Any], data))
        image.header.update(
            make_frame_header(
                FrameSettings(
                    date_obs=date_obs,
                    exposure_time=real_time,
                    instrument=self._camera_name,
                    binning=(self._binning, self._binning),
                    window=window,
                    pixel_size=self._camera_info["PixelSize"] / 1000.0,
                    gain=self._gain,
                    e_per_adu=detector_gain(self._preset, self._gain),
                    offset=self._gain_offset,
                    temperature=await self._get_temperature(),
                    data=data,
                )
            )
        )

        if real_time != exposure_time:
            image.header["EXPREQ"] = (exposure_time, "Requested exposure time [s]")

        if image_format in [asi.ASI_IMG_RAW8, asi.ASI_IMG_RAW16]:
            image.header["BAYERPAT"] = image.header["COLORTYP"] = ("GBRG", "Bayer pattern for colors")

        self.set_biassec_trimsec(image.header, *window)

        log.info("Readout finished.")
        return image

    async def set_image_format(self, fmt: ImageFormat, **kwargs: Any) -> None:
        """Set the camera image format.

        Args:
            fmt: New image format.

        Raises:
            ValueError: If format could not be set.
        """
        if fmt not in FORMATS:
            raise ValueError("Unsupported image format.")
        self._image_format = fmt
        await self.comm.set_state(IImageFormat, ImageFormatState(image_format=fmt))

    async def _get_temperature(self) -> float:
        """Gets the temperature from the camera.

        Reading is divided by 10, since ASI_TEMPERATURE returns temp * 10
        """
        camera = self._camera

        def _get() -> float:
            return camera.get_control_value(asi.ASI_TEMPERATURE)[0] / 10  # type: ignore[union-attr]

        return await self._run_blocking_or_raise(_get, lock=self._sdk_lock)

    async def set_gain(self, gain: float, device: int = 0, **kwargs: Any) -> None:
        """Set the camera gain.

        Args:
            gain: New camera gain.
            device: Only 0 exists, the camera has one gain.

        Raises:
            ValueError: If gain could not be set.
            ValueError: If the device is not 0.
        """
        if device != 0:
            raise ValueError(f"Unknown gain device {device}, the camera has only device 0.")
        self._gain = gain
        await self._publish_gain()

    async def set_offset(self, offset: float, device: int = 0, **kwargs: Any) -> None:
        """Set the camera offset.

        Args:
            offset: New camera offset.
            device: Only 0 exists, the camera has one gain.

        Raises:
            ValueError: If offset could not be set.
            ValueError: If the device is not 0.
        """
        if device != 0:
            raise ValueError(f"Unknown gain device {device}, the camera has only device 0.")
        self._gain_offset = offset
        await self._publish_gain()

    async def set_mode(self, mode: str, group: str = "", **kwargs: Any) -> None:
        """Set the gain and offset from a mode.

        Args:
            mode: Name of the mode, e.g. "Low noise" or "High capacity".
            group: Name of the mode group, only "Gain" exists. Empty means the first group.

        Raises:
            InvalidArgumentError: If the group or the mode is unknown, or the camera has no modes.
        """
        options = self._mode_options()
        group = group or next(iter(options), "")
        if group not in options:
            raise exc.InvalidArgumentError(f"Invalid group: {group!r}")
        if self._preset is None or mode not in self._preset.modes:
            raise exc.InvalidArgumentError(f"Invalid mode for group {group}: {mode!r}")
        self._gain = self._preset.modes[mode].gain
        self._gain_offset = self._preset.modes[mode].offset
        await self._publish_gain()
        await self.comm.send_event(ModeChangedEvent(group, mode))


class AsiCoolCamera(CoolingRampMixin, AsiCamera, ICooling):
    """A pyobs module for ASI cameras with cooling.

    The cooling setpoint is ramped by CoolingRampMixin, see its cooling_* options (cooling_rate_warm,
    cooling_rate_cool, cooling_ramp_step, ...).
    """

    # ASI_TARGET_TEMP is an integer
    _cooling_setpoint_resolution = 1.0

    def __init__(
        self,
        setpoint: int = -20,
        cooling_warmup_on_close: bool = True,
        cooling_close_timeout: float | None = None,
        cooling_off_temperature: float = 15.0,
        cooling_rate_warm: float | None = 2.0,
        **kwargs: Any,
    ):
        """Initializes a new AsiCoolCamera.

        Closing the camera handle switches the cooler off at once, so unlike the generic mixin, this module warms
        the sensor up on close by default.

        Args:
            setpoint: Cooling temperature setpoint that full_reset() cools to.
            cooling_warmup_on_close: Warm up and switch the cooler off before closing the camera.
            cooling_close_timeout: Maximum time in seconds that warm-up on close may take. When it runs out, the
                camera is closed anyway and the cooler switches off abruptly. None (default): the time needed from
                the current setpoint at cooling_rate_warm, plus a margin (from -20 degC about 17.5 min at the
                default rate).
            cooling_off_temperature: Temperature in degC that the setpoint is ramped to before the cooler is switched
                off. The sensor then warms up to ambient on its own, so this should not be far below it.
            cooling_rate_warm: Maximum rate in degC/min when raising the setpoint or switching the cooler off.
        """
        CoolingRampMixin.__init__(
            self,
            cooling_warmup_on_close=cooling_warmup_on_close,
            cooling_close_timeout=cooling_close_timeout,
            cooling_off_temperature=cooling_off_temperature,
            cooling_rate_warm=cooling_rate_warm,
            **kwargs,
        )
        self._temp_setpoint = setpoint

    async def open(self) -> None:
        """Open module."""
        await AsiCamera.open(self)

        if not self._camera_info["IsCoolerCam"]:
            raise ValueError("Camera has no support for cooling.")

    async def full_reset(self, **kwargs: Any) -> None:
        """Reset the device completely, including cooling."""
        await self.reset(**kwargs)
        await self.set_cooling(True, self._temp_setpoint)

    async def _publish_temperatures(self) -> None:
        await super()._publish_temperatures()
        await self._publish_cooling()

    async def _publish_cooling(self) -> None:
        enabled, setpoint, power = await self._get_cooling_status()
        await self.comm.set_state(ICooling, self._cooling_state(int(power), enabled, setpoint))

    async def add_custom_fits_headers(self, image: Image) -> None:
        """Add cooling headers on top of AsiCamera's."""
        await super().add_custom_fits_headers(image)
        _, setpoint, power = await self._get_cooling_status()
        image.header.update(make_frame_header(FrameSettings(cooler_power=int(power), setpoint=setpoint)))

    async def _get_cooling_status(self) -> tuple[bool, float, float]:
        if self._camera is None:
            raise ValueError("No camera initialised.")
        camera = self._camera

        def _get() -> tuple[bool, float, float]:
            enabled = camera.get_control_value(asi.ASI_COOLER_ON)[0]
            setpoint = camera.get_control_value(asi.ASI_TARGET_TEMP)[0]
            power = camera.get_control_value(asi.ASI_COOLER_POWER_PERC)[0]
            return bool(enabled), float(setpoint), float(power)

        return await self._run_blocking_or_raise(_get, lock=self._sdk_lock)

    async def _set_cooling_hardware(self, enabled: bool, setpoint: float | None) -> None:
        if self._camera is None:
            raise ValueError("No camera initialised.")
        camera = self._camera

        def _set() -> None:
            if enabled and setpoint is not None:
                camera.set_control_value(asi.ASI_TARGET_TEMP, int(setpoint))
                camera.set_control_value(asi.ASI_COOLER_ON, 1)
            else:
                log.info("Switching cooler off.")
                camera.set_control_value(asi.ASI_COOLER_ON, 0)

        await self._run_blocking_or_raise(_set, lock=self._sdk_lock)
        await self._publish_cooling()

    async def _get_cooling_hardware(self) -> tuple[bool, float | None, int | None]:
        enabled, setpoint, power = await self._get_cooling_status()
        return enabled, setpoint, int(power)

    async def _get_sensor_temperature(self) -> float | None:
        return await self._get_temperature()


__all__ = ["AsiCamera", "AsiCoolCamera"]
