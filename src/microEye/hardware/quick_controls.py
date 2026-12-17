import logging
from math import isfinite
from pathlib import Path

import pyqtgraph as pg

from microEye.hardware.cams.camera_list import CameraList
from microEye.hardware.cams.camera_options import CamParams
from microEye.hardware.cams.micam import DummyParams
from microEye.hardware.lasers.io_matchbox import io_combiner
from microEye.hardware.lasers.io_single_laser import io_single_laser
from microEye.hardware.lasers.laser_relay import LaserRelay
from microEye.hardware.pycromanager.core import DEFAULT_BRIDGE_PORT, PycroCore
from microEye.hardware.quick_config import (
    DEVICE_SECTIONS,
    LASER_WAVELENGTHS_NM,
    LaserSettings,
    QuickConfig,
    load_quick_config,
    validate_laser_ports,
)
from microEye.hardware.stages.pycromanager.core import PycroStageXY
from microEye.hardware.stages.stage import Axis
from microEye.qt import QtCore, QtSerialPort, QtWidgets, Signal, getOpenFileName
from microEye.utils.display import DisplayManager
from microEye.utils.start_gui import StartGUI
from microEye.utils.thread_worker import QThreadWorker

logger = logging.getLogger(__name__)

EXPOSURE_TO_MS = {'s': 1000, 'ms': 1, 'us': 0.001, 'µs': 0.001, 'ns': 0.000001}
DEFAULT_PREVIEW_FPS = 20


def serial_port_picker(port=''):
    picker = QtWidgets.QComboBox()
    picker.setEditable(True)
    picker.addItems(
        [info.portName() for info in QtSerialPort.QSerialPortInfo.availablePorts()]
    )
    picker.setCurrentText(port)
    return picker


def baud_rate_picker(value):
    picker = QtWidgets.QSpinBox()
    picker.setRange(1, 4_000_000)
    picker.setValue(value)
    return picker


def dialog_buttons(dialog):
    buttons = QtWidgets.QDialogButtonBox.StandardButton
    box = QtWidgets.QDialogButtonBox(buttons.Ok | buttons.Cancel)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


class CameraControls(QtWidgets.QGroupBox):
    disconnected = Signal()
    bridge_scan_finished = Signal()

    def __init__(self, saved_cameras, bridge_ports):
        super().__init__('Camera')
        self.bridge_worker = None
        self.camera_list = CameraList(self)
        self.camera_list.hide()
        self.camera = None
        self.disconnecting = False
        self.live_job = None
        self.last_frame = None
        self.selection = QtWidgets.QComboBox()
        self.selection.activated.connect(self.remember_camera)
        self.connection = QtWidgets.QPushButton('Connect', clicked=self.toggle_camera)
        self.refresh = QtWidgets.QPushButton('Refresh', clicked=self.refresh_cameras)
        self.snap = QtWidgets.QPushButton('Snap', clicked=self.snap_image)
        self.live = QtWidgets.QPushButton('Start Preview', clicked=self.toggle_preview)
        self.settings = QtWidgets.QPushButton(
            'Camera Settings', clicked=self.show_camera
        )
        self.exposure = QtWidgets.QDoubleSpinBox()
        self.exposure.setDecimals(6)
        self.exposure.setSuffix(' ms')
        self.exposure.setKeyboardTracking(False)
        self.exposure.valueChanged.connect(self.set_exposure)
        self.fps_label = QtWidgets.QLabel('Camera FPS')
        self.fps = QtWidgets.QDoubleSpinBox()
        self.fps.setDecimals(2)
        self.fps.setSuffix(' fps')
        self.fps.setKeyboardTracking(False)
        self.fps.valueChanged.connect(self.set_fps)
        self.preview_fps = DEFAULT_PREVIEW_FPS
        self.exposure_param = None
        self.fps_param = None
        self.fps_enable_param = None
        self.status = QtWidgets.QLabel('Connect a camera to preview')
        self.preview = pg.GraphicsLayoutWidget()
        self.preview.setBackground('#101418')
        self.preview.setMinimumSize(360, 275)
        self.view = self.preview.addViewBox(lockAspect=True, invertY=True)
        self.view.setDefaultPadding(0)
        self.view.enableAutoRange()
        self.image = pg.ImageItem(axisOrder='row-major')
        self.view.addItem(self.image)

        layout = QtWidgets.QGridLayout(self)
        layout.addWidget(self.selection, 0, 0, 1, 3)
        layout.addWidget(self.refresh, 0, 3)
        layout.addWidget(QtWidgets.QLabel('Exposure'), 1, 0)
        layout.addWidget(self.exposure, 1, 1)
        layout.addWidget(self.fps_label, 1, 2)
        layout.addWidget(self.fps, 1, 3)
        layout.addWidget(self.preview, 2, 0, 1, 4)
        layout.addWidget(self.connection, 3, 0)
        layout.addWidget(self.live, 3, 1)
        layout.addWidget(self.snap, 3, 2)
        layout.addWidget(self.settings, 3, 3)
        layout.addWidget(self.status, 4, 0, 1, 4)
        layout.setRowStretch(2, 1)
        self.apply_config(saved_cameras, bridge_ports)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_buttons)
        self.timer.start(250)
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.timeout.connect(self.update_preview)
        self.preview_timer.start(round(1000 / DEFAULT_PREVIEW_FPS))

    def apply_config(self, saved_cameras, bridge_ports):
        self.saved_cameras = sorted(saved_cameras, key=lambda cam: cam.get('IR', False))
        self.preferred_camera = None
        bridge_ports = bridge_ports or (DEFAULT_BRIDGE_PORT,)
        self.default_bridge_port = bridge_ports[0]
        camera_ports = [
            self.camera_key(cam)[1] for cam in self.saved_cameras
            if cam.get('Driver') == 'PycroCore'
        ]
        self.bridge_ports = tuple(dict.fromkeys([*camera_ports, *bridge_ports]))
        self.saved_by_key = {}
        for cam in self.saved_cameras:
            self.saved_by_key.setdefault(self.camera_key(cam), cam)
        self.preview_fps = DEFAULT_PREVIEW_FPS
        self.status.setText('Connect a camera to preview')
        self.populate_cameras()
        if camera_ports:
            self.scan_bridges()
        self.update_buttons()

    def camera_key(self, camera):
        if camera is None:
            return None
        driver = camera.get('Driver')
        if driver == 'miDummy':
            return (driver,)
        if driver == 'PycroCore':
            port = int(camera.get('Port') or self.default_bridge_port)
            return driver, port, camera.get('Camera ID')
        serial = camera.get('Serial')
        if serial and str(serial).upper() not in ('NA', 'N/A'):
            return driver, str(serial)
        return driver, camera.get('Camera ID'), camera.get('Device ID')

    def remember_camera(self, index):
        self.preferred_camera = self.camera_key(self.selection.itemData(index))

    def populate_cameras(self):
        self.selection.clear()
        choices = {}
        for info in sorted(
            self.camera_list.cam_list, key=lambda cam: cam['Driver'] != 'miDummy'
        ):
            if not info['InUse']:
                key = self.camera_key(info)
                name = 'Dummy camera' if info['Driver'] == 'miDummy' else (
                    f"{info['Model']} ({info['Driver']}, {info['Camera ID']})"
                )
                if info['Driver'] == 'PycroCore':
                    name = f"{info['Camera ID']} (Micro-Manager TCP {info['Port']})"
                if self.saved_by_key.get(key, {}).get('IR'):
                    name += ' [IR]'
                choices[key] = self.selection.count()
                self.selection.addItem(name, info)
        # A file describes the saved hardware, not what is safe to open now.
        # Keep missing cameras visible, but only pass discovery records to drivers.
        for key, cam in self.saved_by_key.items():
            if key not in choices:
                label = cam.get('Camera ID') or cam.get('Model') or cam.get('Serial')
                self.selection.addItem(
                    f"{label or cam['Driver']} ({cam['Driver']}) - unavailable"
                )
                item = self.selection.model().item(self.selection.count() - 1)
                item.setEnabled(False)
        preferred = [self.preferred_camera, *self.saved_by_key]
        first_match = next((choices[key] for key in preferred if key in choices), 0)
        self.selection.setCurrentIndex(first_match if choices else -1)

    def refresh_cameras(self):
        if self.camera is not None or not self.isEnabled():
            return
        self.camera_list.refresh_list()
        self.populate_cameras()
        self.scan_bridges()
        self.update_buttons()

    def scan_bridges(self):
        if self.bridge_ports and self.bridge_worker is None:
            self.status.setText('Checking saved Micro-Manager ports…')
            self.bridge_worker = QThreadWorker(
                self.connect_camera_bridges, nokwargs=True
            )
            self.bridge_worker.signals.result.connect(self.camera_bridges_ready)
            QtCore.QThreadPool.globalInstance().start(self.bridge_worker)

    def connect_camera_bridges(self):
        unavailable = []
        for port in self.bridge_ports:
            try:
                PycroCore.instance(port)
            except Exception as error:
                logger.warning('Camera bridge on TCP %s unavailable: %s', port, error)
                unavailable.append(str(port))
        return unavailable

    def camera_bridges_ready(self, unavailable):
        self.bridge_worker = None
        if self.camera is None and self.isEnabled():
            self.camera_list.refresh_list()
            self.populate_cameras()
            if unavailable:
                ports = ', '.join(unavailable)
                self.status.setText(f'Micro-Manager unavailable on TCP {ports}')
            else:
                self.status.setText('Select a camera to preview')
            self.update_buttons()
        self.bridge_scan_finished.emit()

    def camera_busy(self):
        return self.camera is not None and (
            self.camera.cam.acquisition
            or any(
                worker is not None and not worker.done
                for worker in (
                    self.camera.c_worker, self.camera.d_worker, self.camera.s_worker
                )
            )
        )

    def bind_camera_timing(self):
        self.exposure_param = self.fps_param = self.fps_enable_param = None
        if self.camera is not None:
            options = self.camera.camera_options
            self.exposure_param = options.get_param(CamParams.EXPOSURE)
            params = self.camera.PARAMS
            fps_key = getattr(params, 'FRAMERATE', None) or getattr(
                params, 'ACQUISITION_FRAMERATE', None
            )
            enable_key = getattr(params, 'FRAMERATE_ENABLED', None) or getattr(
                params, 'ACQUISITION_FRAMERATE_ENABLE', None
            )
            if fps_key is not None:
                self.fps_param = options.get_param(fps_key)
            if enable_key is not None:
                self.fps_enable_param = options.get_param(enable_key)

        preview_only = self.camera is not None and self.fps_param is None
        self.fps_label.setText('Preview FPS' if preview_only else 'Camera FPS')
        self.fps.setToolTip(
            'Limits how often the preview refreshes.' if preview_only else
            'Sets the camera frame rate when the driver allows it.'
        )
        dummy = self.camera is not None and self.camera.PARAMS is DummyParams
        self.fps.setSpecialValueText('Auto' if dummy else '')
        rate = self.preview_fps if preview_only else DEFAULT_PREVIEW_FPS
        self.preview_timer.setInterval(round(1000 / rate))
        self.update_timing_controls(force=True)

    @property
    def exposure_to_ms(self):
        unit = str(self.exposure_param.opts.get('suffix', '')).strip().lower()
        return EXPOSURE_TO_MS.get(unit, 1 / self.camera.FACTOR)

    @staticmethod
    def parameter_editable(param):
        return (
            param is not None and param.opts.get('enabled', True)
            and not param.opts.get('readonly', False)
        )

    @staticmethod
    def show_parameter(field, param, scale=1):
        lower, upper = param.opts.get('limits') or (0, 1e9)
        lower = lower if lower is not None and isfinite(lower) else 0
        upper = upper if upper is not None and isfinite(upper) else 1e9
        with QtCore.QSignalBlocker(field):
            field.setRange(lower * scale, upper * scale)
            field.setSingleStep((param.opts.get('step') or 1) * scale)
            field.setValue(param.value() * scale)

    def update_timing_controls(self, force=False):
        connected = self.camera is not None and not self.disconnecting
        self.exposure.setEnabled(
            connected and self.parameter_editable(self.exposure_param)
        )
        can_enable_fps = self.parameter_editable(self.fps_enable_param) and (
            not self.fps_enable_param.value()
        )
        self.fps.setEnabled(connected and (
            self.fps_param is None or self.parameter_editable(self.fps_param)
            or (can_enable_fps and not self.fps_param.opts.get('readonly', False))
        ))
        if not connected:
            return
        if self.exposure_param is not None and (force or not self.exposure.hasFocus()):
            self.show_parameter(self.exposure, self.exposure_param, self.exposure_to_ms)
        if force or not self.fps.hasFocus():
            if self.fps_param is not None:
                self.show_parameter(self.fps, self.fps_param)
            else:
                with QtCore.QSignalBlocker(self.fps):
                    self.fps.setRange(1, 120)
                    self.fps.setSingleStep(1)
                    self.fps.setValue(self.preview_fps)

    def set_exposure(self, value):
        if self.exposure.isEnabled() and self.exposure_param is not None:
            self.exposure_param.setValue(value / self.exposure_to_ms)
            self.update_timing_controls(force=True)

    def set_fps(self, value):
        if not self.fps.isEnabled():
            return
        if self.fps_param is None:
            self.preview_fps = value
            self.preview_timer.setInterval(round(1000 / value))
            return
        if (
            self.parameter_editable(self.fps_enable_param)
            and not self.fps_enable_param.value()
        ):
            self.fps_enable_param.setValue(True)
        if self.parameter_editable(self.fps_param):
            self.fps_param.setValue(value)
        self.update_timing_controls(force=True)

    def update_buttons(self):
        connected = self.camera is not None
        busy = self.camera_busy()
        if self.disconnecting and not busy:
            self.disconnect_camera()
            return
        if self.live_job is not None and not busy:
            self.live_job = None
            self.status.setText('Connected')

        self.selection.setEnabled(not connected)
        self.refresh.setEnabled(not connected and self.bridge_worker is None)
        self.connection.setText('Disconnect' if connected else 'Connect')
        self.connection.setEnabled(
            not self.disconnecting and (connected or self.selection.currentIndex() >= 0)
        )
        self.snap.setEnabled(connected and not busy)
        self.settings.setEnabled(connected and not self.disconnecting)
        self.live.setText('Stop Preview' if self.live_job else 'Start Preview')
        self.live.setEnabled(
            connected and not self.disconnecting
            and (not busy or self.live_job is not None)
        )
        self.update_timing_controls()
        if connected:
            self.camera.updateInfo()

    def toggle_camera(self):
        if self.camera is not None:
            self.disconnect_camera()
            return

        info = self.selection.currentData()
        if info is None:
            return
        try:
            self.camera = self.camera_list.add_camera(info)
        except Exception as error:
            logger.exception('Could not connect camera')
            self.status.setText(f'Camera connection failed. {error}')
            return
        if self.camera is not None:
            self.camera.setWindowTitle(self.camera.title())
            self.camera.inline_preview = True
            self.bind_camera_timing()
            saved = self.saved_by_key.get(self.camera_key(info), {})
            for key, field in (('exposure_ms', self.exposure), ('fps', self.fps)):
                if key in saved and field.isEnabled():
                    field.setValue(saved[key])
            self.status.setText('Connected')
            self.toggle_preview()
        self.update_buttons()

    def toggle_preview(self):
        if self.live_job is not None:
            self.camera.stop()
            self.live_job = None
            self.status.setText('Connected')
        elif not self.camera_busy():
            try:
                self.camera.start_live_preview()
                if self.camera_busy():
                    self.live_job = self.camera.acq_job
                    self.status.setText('Live preview')
                else:
                    self.status.setText('Camera did not start preview')
            except Exception as error:
                logger.exception('Could not start camera preview')
                self.status.setText(f'Preview failed. {error}')
        self.update_buttons()

    def update_preview(self):
        if self.camera is None or self.camera.acq_job is None:
            return
        # The display worker publishes a new frame object for each image.
        frame = self.camera.acq_job.frame
        if frame is not None and frame is not self.last_frame:
            self.image.setImage(frame.image, autoLevels=True, autoDownsample=True)
            self.last_frame = frame

    def show_camera(self):
        self.camera.show()
        self.camera.raise_()
        self.camera.activateWindow()

    def snap_image(self):
        self.camera.capture_image()
        self.update_buttons()

    def disconnect_camera(self):
        if self.camera is None:
            return True
        self.camera.hide()
        self.camera.stop()
        if self.camera_busy():
            self.disconnecting = True
            self.status.setText('Waiting for camera to stop…')
            self.connection.setEnabled(False)
            self.snap.setEnabled(False)
            self.settings.setEnabled(False)
            self.live.setEnabled(False)
            self.update_timing_controls()
            return False
        self.camera_list.remove_camera(self.selection.currentData())
        self.camera = None
        self.live_job = None
        self.last_frame = None
        self.image.clear()
        self.disconnecting = False
        self.bind_camera_timing()
        DisplayManager.close_all_displays()
        self.status.setText('Disconnected')
        self.update_buttons()
        self.disconnected.emit()
        return True


class XYStageControls(QtWidgets.QGroupBox):
    idle = Signal()

    def __init__(self, config, default_bridge_port, parent=None):
        super().__init__('XY Piezo', parent)
        bridge = config.get('pycromanager', {})
        self.limits = {
            axis.value: config.get(axis.value, {}) for axis in (Axis.X, Axis.Y)
        }
        self.stage = None
        self.position = None
        self.worker = None

        self.bridge_port = QtWidgets.QSpinBox()
        self.bridge_port.setRange(1, 65535)
        self.bridge_port.setValue(int(bridge.get('port') or default_bridge_port))
        self.stage_label = QtWidgets.QLineEdit(bridge.get('label') or '')
        self.stage_label.setPlaceholderText('Current Micro-Manager XY stage')
        self.connection = QtWidgets.QPushButton('Connect', clicked=self.toggle_stage)
        self.read = QtWidgets.QPushButton('Read Position', clicked=self.read_position)
        self.step = QtWidgets.QDoubleSpinBox()
        self.step.setDecimals(3)
        self.step.setRange(0.001, 10000)
        self.step.setValue(1)
        self.step.setSuffix(' µm')

        self.x_position = QtWidgets.QLabel('—')
        self.y_position = QtWidgets.QLabel('—')
        self.status = QtWidgets.QLabel('Disconnected')
        self.status.setWordWrap(True)
        self.jog_buttons = []
        jog_layout = QtWidgets.QGridLayout()
        for axis, direction, row, column in (
            (Axis.Y, 1, 0, 1),
            (Axis.X, -1, 1, 0),
            (Axis.X, 1, 1, 2),
            (Axis.Y, -1, 2, 1),
        ):
            sign = '+' if direction > 0 else '−'
            button = QtWidgets.QPushButton(f'{sign}{axis.value}')
            button.clicked.connect(
                lambda checked=False, axis=axis, direction=direction:
                self.jog(axis, direction)
            )
            jog_layout.addWidget(button, row, column)
            self.jog_buttons.append(button)

        layout = QtWidgets.QFormLayout(self)
        layout.addRow('Micro-Manager TCP port', self.bridge_port)
        layout.addRow('XY stage label', self.stage_label)
        layout.addRow(self.connection, self.read)
        layout.addRow('X position', self.x_position)
        layout.addRow('Y position', self.y_position)
        layout.addRow('Jog step', self.step)
        layout.addRow(jog_layout)
        layout.addRow(self.status)
        self.update_buttons()

    def update_buttons(self):
        connected = self.stage is not None
        pending = self.worker is not None
        self.connection.setText('Disconnect' if connected else 'Connect')
        self.connection.setEnabled(not pending)
        self.bridge_port.setEnabled(not connected and not pending)
        self.stage_label.setEnabled(not connected and not pending)
        self.read.setEnabled(connected and not pending)
        ready = connected and not pending and self.position is not None
        for button in self.jog_buttons:
            button.setEnabled(ready)

    def toggle_stage(self):
        if self.stage is not None:
            self.disconnect_stage()
        else:
            port = self.bridge_port.value()
            label = self.stage_label.text().strip() or None
            self.run_task(f'Connecting on TCP {port}…', self.connect_stage, label, port)

    def connect_stage(self, label, port):
        stage = PycroStageXY(label=label, port=port)
        stage.load_config(self.limits)
        return self.read_stage(stage)

    @staticmethod
    def read_stage(stage):
        if stage.is_busy():
            raise RuntimeError('The XY stage is still moving.')
        return stage, (stage.x, stage.y)

    def read_position(self):
        self.run_task('Reading XY position…', self.read_stage, self.stage)

    def jog(self, axis, direction):
        if self.stage is not None and self.position is not None:
            self.run_task(
                'Moving XY stage…', self.move_stage, self.stage, axis,
                direction * self.step.value(),
            )

    def move_stage(self, stage, axis, distance):
        _, (x, y) = self.read_stage(stage)
        target = (x if axis == Axis.X else y) + distance
        if not stage.get_min(axis) <= target <= stage.get_max(axis):
            raise ValueError(
                f'{axis.value} target {target:g} µm is outside the stage limits.'
            )
        if axis == Axis.X:
            stage.x = target
        else:
            stage.y = target
        stage.wait()
        return self.read_stage(stage)

    def run_task(self, status, operation, *args):
        self.status.setText(status)
        self.worker = QThreadWorker(operation, *args, nokwargs=True)
        self.worker.signals.result.connect(self.position_received)
        self.worker.signals.error.connect(self.operation_failed)
        self.worker.signals.finished.connect(self.operation_finished)
        self.update_buttons()
        QtCore.QThreadPool.globalInstance().start(self.worker)

    def position_received(self, result):
        self.stage, (x, y) = result
        self.position = (x, y)
        self.x_position.setText(f'{x:g} µm')
        self.y_position.setText(f'{y:g} µm')
        self.status.setText(f'Connected to {self.stage.label}')

    def operation_failed(self, error):
        self.position = None
        self.x_position.setText('—')
        self.y_position.setText('—')
        message = str(error[1])
        if self.stage is not None:
            message += ' Use Read Position to retry.'
        self.status.setText(message)

    def operation_finished(self):
        self.worker = None
        self.update_buttons()
        self.idle.emit()

    def disconnect_stage(self):
        self.stage = None
        self.position = None
        self.x_position.setText('—')
        self.y_position.setText('—')
        self.status.setText('Disconnected')
        self.update_buttons()


class LaserRow:
    def __init__(self, wavelength, settings):
        self.wavelength = wavelength
        self.name = f'{wavelength} nm'
        self.settings = settings
        self.label = QtWidgets.QLabel(self.name)
        self.laser_button = QtWidgets.QPushButton('Laser On')
        self.shutter_button = QtWidgets.QPushButton('Shutter On')
        self.status = QtWidgets.QLabel()
        self.reset()

    def reset(self):
        self.device = None
        self.enabled = False
        self.shutter = None

    @property
    def can_enable(self):
        if self.device is None:
            return False
        settings = self.settings
        if settings.combiner:
            return 0 < settings.setpoint <= self.device.Max[settings.channel - 1]
        return settings.use_existing_power or (
            0 < settings.setpoint <= self.device.Max_Power
        )

    def update_buttons(self, relay_open):
        connected = self.device is not None and self.device.isOpen()
        ready = connected and relay_open
        self.laser_button.setText('Laser On' if self.enabled is False else 'Laser Off')
        self.shutter_button.setText(
            'Shutter On' if not connected or self.shutter is False else 'Shutter Off'
        )
        self.laser_button.setAccessibleName(f'{self.name}: {self.laser_button.text()}')
        self.shutter_button.setAccessibleName(
            f'{self.name}: {self.shutter_button.text()}'
        )
        self.laser_button.setEnabled(
            connected and (self.enabled is not False or (ready and self.can_enable))
        )
        self.shutter_button.setEnabled(
            ready and (self.shutter is not False or self.enabled is True)
        )
        if not connected:
            status = 'Disconnected' if self.settings.port else 'Unconfigured'
            if (
                self.settings.port and self.settings.combiner
                and not self.settings.channel
            ):
                status = 'Select a line'
        elif self.enabled is False and not self.can_enable:
            status = 'Setpoint required'
        else:
            laser_state = {True: 'On', False: 'Off', None: 'Laser state unknown'}
            shutter_state = {
                True: 'Open sent', False: 'Close sent', None: 'Shutter unknown'
            }
            status = f'{laser_state[self.enabled]} / {shutter_state[self.shutter]}'
        self.status.setText(status)


class LaserControls(QtWidgets.QGroupBox):
    def __init__(self, config: QuickConfig):
        super().__init__('Lasers')
        self.relay = LaserRelay()
        self.devices = {}

        self.settings = QtWidgets.QPushButton('Laser Settings', clicked=self.configure)
        self.connection = QtWidgets.QPushButton(
            'Connect', clicked=self.toggle_connection
        )
        self.status = QtWidgets.QLabel('Disconnected')
        self.status.setWordWrap(True)

        layout = QtWidgets.QGridLayout(self)
        layout.addWidget(self.settings, 0, 0, 1, 2)
        layout.addWidget(self.connection, 0, 2, 1, 2)
        self.rows = []
        for number, wavelength in enumerate(LASER_WAVELENGTHS_NM, 1):
            row = LaserRow(wavelength, LaserSettings())
            row.laser_button.clicked.connect(
                lambda checked=False, row=row: self.toggle_laser(row)
            )
            row.shutter_button.clicked.connect(
                lambda checked=False, row=row: self.toggle_shutter(row)
            )
            layout.addWidget(row.label, number, 0)
            layout.addWidget(row.laser_button, number, 1)
            layout.addWidget(row.shutter_button, number, 2)
            layout.addWidget(row.status, number, 3)
            self.rows.append(row)
        layout.addWidget(self.status, len(self.rows) + 1, 0, 1, 4)
        self.apply_config(config)

    def apply_config(self, config: QuickConfig):
        self.relay_port = config.relay.port
        self.relay_baud = config.relay.baud
        self.relay.setALEX(config.relay.alex)
        self.relay.setHold(config.relay.hold)
        for row in self.rows:
            row.reset()
            row.settings = config.lasers.get(row.wavelength, LaserSettings())
        self.status.setText('Disconnected')
        self.update_buttons()

    def configure(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Laser and RelayBox Settings')
        layout = QtWidgets.QVBoxLayout(dialog)
        relay = QtWidgets.QFormLayout()
        relay_port = serial_port_picker(self.relay_port)
        relay_baud = baud_rate_picker(self.relay_baud)
        alex = QtWidgets.QCheckBox('Alternate F1 and F2')
        alex.setChecked(self.relay.isALEX())
        hold = QtWidgets.QSpinBox()
        hold.setRange(0, 1000)
        hold.setSuffix(' ms')
        hold.setValue(self.relay.hold())
        for widget in (relay_port, relay_baud, alex, hold):
            widget.setEnabled(not self.devices)
        relay.addRow('RelayBox port', relay_port)
        relay.addRow('RelayBox baud rate', relay_baud)
        relay.addRow('ALEX', alex)
        relay.addRow('Trigger hold', hold)
        layout.addLayout(relay)

        grid = QtWidgets.QGridLayout()
        for index, heading in enumerate(
            ('Laser', 'Device', 'Serial port', 'Baud rate', 'Combiner line', 'Setpoint')
        ):
            grid.addWidget(QtWidgets.QLabel(heading), 0, index)
        editors = []
        for index, row in enumerate(self.rows, 1):
            settings = row.settings
            model = QtWidgets.QComboBox()
            model.addItems(['Single MatchBox', 'MatchBox Combiner'])
            model.setCurrentIndex(int(settings.combiner))
            port = serial_port_picker(settings.port)
            baud = baud_rate_picker(settings.baud)
            line = QtWidgets.QComboBox()
            line.addItems(['Select', '1', '2', '3', '4'])
            line.setCurrentIndex(settings.channel)
            power = QtWidgets.QDoubleSpinBox()
            power.setDecimals(0 if settings.combiner else 2)
            power.setRange(0 if settings.combiner else -1, 100_000)
            power.setSpecialValueText('' if settings.combiner else 'Device power')
            power.setSuffix(' mA' if settings.combiner else ' mW')
            power.setValue(-1 if settings.use_existing_power else settings.setpoint)

            for widget in (model, port, baud):
                widget.setEnabled(not self.devices)
            line.setEnabled(settings.combiner and not self.devices)
            power.setEnabled(row.enabled is False)
            if row.device is not None:
                maximum = (
                    row.device.Max[settings.channel - 1] if settings.combiner
                    else row.device.Max_Power
                )
                power.setMaximum(maximum)

            def update_editor(combiner, line=line, power=power):
                line.setEnabled(bool(combiner))
                power.setDecimals(0 if combiner else 2)
                power.setSuffix(' mA' if combiner else ' mW')
                power.setSpecialValueText('' if combiner else 'Device power')
                power.setMinimum(0 if combiner else -1)

            model.currentIndexChanged.connect(update_editor)

            for column, widget in enumerate(
                (QtWidgets.QLabel(row.name), model, port, baud, line, power)
            ):
                grid.addWidget(widget, index, column)
            editors.append((model, port, baud, line, power))

        layout.addLayout(grid)
        note = QtWidgets.QLabel(
            'Use the same port for lines on one combiner. '
            'Choose Device power to keep the power setting on a single MatchBox.'
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(dialog_buttons(dialog))
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.relay_port = relay_port.currentText().strip()
            self.relay_baud = relay_baud.value()
            self.relay.setALEX(alex.isChecked())
            self.relay.setHold(hold.value())
            for row, (model, port, baud, line, power) in zip(self.rows, editors):
                row.settings = LaserSettings(
                    port.currentText().strip(), baud.value(),
                    bool(model.currentIndex()), line.currentIndex(),
                    max(0, power.value()), power.value() < 0,
                )
            self.update_buttons()
        dialog.deleteLater()

    def update_buttons(self):
        self.connection.setText('Disconnect' if self.devices else 'Connect')
        relay_open = self.relay.isOpen()
        for row in self.rows:
            row.update_buttons(relay_open)

    def toggle_connection(self):
        if self.devices:
            self.disconnect_devices()
            return

        rows = [row for row in self.rows if row.settings.port]
        if not self.relay_port or not rows:
            self.status.setText('Choose the RelayBox port and at least one laser port.')
            return

        try:
            self.connect_devices(rows)
        except Exception as error:
            logger.exception('Could not connect laser controls')
            self.disconnect_devices()
            self.status.setText(str(error))
        self.update_buttons()

    def connect_devices(self, rows):
        validate_laser_ports(
            {row.wavelength: row.settings for row in rows},
            self.relay_port, require_channels=True,
        )

        self.relay.setBaudRate(self.relay_baud)
        self.relay.setPortName(self.relay_port)
        self.relay.open()
        if not self.relay.isOpen():
            raise ConnectionError(f'Could not open RelayBox port {self.relay_port}.')
        if not self.write_shutters(rows=rows):
            raise OSError('Could not send shutter close commands to the RelayBox.')

        for row in rows:
            settings = row.settings
            port = settings.port.casefold()
            if port not in self.devices:
                driver = io_combiner if settings.combiner else io_single_laser
                device = self.devices[port] = driver(baudrate=settings.baud)
                device.setPortName(settings.port)
                if not device.OpenCOM():
                    raise ConnectionError(f'Could not open laser port {settings.port}.')
            device = self.devices[port]
            if settings.combiner:
                index = settings.channel - 1
                wavelength = (
                    device.Wavelengths[index] if index < len(device.Wavelengths) else 0
                )
            else:
                value = device.Model.split('L', 1)[0].strip()
                wavelength = int(value) if value.isdecimal() else 0
            if wavelength <= 0:
                raise ConnectionError(f'{row.name} did not report a wavelength.')
            if wavelength != row.wavelength:
                raise ValueError(
                    f'The {row.name} row is assigned to a {wavelength} nm laser. '
                    'Check its port or combiner line in Laser Settings.'
                )
            row.device = device
            if not self.command_laser(row, False):
                raise OSError(f'Could not confirm {row.name} laser disable.')

        self.status.setText('Connected')

    def write_shutters(self, target=None, opened=False, *, rows=None):
        if rows is None:
            rows = [row for row in self.rows if row.device is not None]
        if not rows:
            return True
        states = [
            opened if row is target else (target is not None and row.shutter is True)
            for row in rows
        ]
        config = ''.join(
            f"L{row.wavelength}{'ON' if state else 'OFF'}"
            for row, state in zip(rows, states)
        )
        sent = self.relay.sendConfig(self.relay.getCommand(config))
        for row, state in zip(rows, states):
            row.shutter = state if sent else None
        return sent

    def command_laser(self, row, enabled):
        device, settings = row.device, row.settings
        try:
            if settings.combiner:
                channel = settings.channel
                if enabled:
                    return device.SetCurrent(channel, int(settings.setpoint)) and (
                        device.SetEnabled(channel)
                    )
                return device.SetDisabled(channel)
            if enabled and not settings.use_existing_power:
                if not device.SetPower(settings.setpoint):
                    return False
            command = device.ON_EN if enabled else device.ON_DIS
            return '<ACK>' in (device.SendCommand(command) or '')
        except Exception:
            logger.exception('Laser command failed')
            return False

    def toggle_laser(self, row):
        if row.device is None or not row.device.isOpen():
            self.status.setText(f'{row.name} laser disconnected.')
            self.update_buttons()
            return
        enabled = row.enabled is False
        closed = self.write_shutters(row, False)
        if enabled and (not closed or not row.can_enable):
            self.status.setText(
                f'{row.name} enable canceled. Check the shutter and setpoint.'
            )
        else:
            accepted = self.command_laser(row, enabled)
            row.enabled = enabled if accepted else None
            if not accepted:
                self.status.setText(f'{row.name} command unconfirmed.')
            elif not closed:
                self.status.setText(f'{row.name} disabled. Shutter close failed.')
            else:
                self.status.setText('Connected')
        self.update_buttons()

    def toggle_shutter(self, row):
        if row.device is None or not row.device.isOpen():
            self.status.setText(f'{row.name} laser disconnected.')
            self.update_buttons()
            return
        opened = row.shutter is False
        if opened and row.enabled is not True:
            return
        if self.write_shutters(row, opened):
            action = 'open' if opened else 'close'
            self.status.setText(f'{row.name} shutter {action} command sent.')
        else:
            self.status.setText('Shutter command failed. Shutter states unknown.')
        self.update_buttons()

    def disconnect_devices(self):
        confirmed = self.write_shutters()
        for row in self.rows:
            if row.device is not None and row.enabled is not False:
                confirmed = self.command_laser(row, False) and confirmed
            row.reset()
        for device in self.devices.values():
            try:
                device.CloseCOM()
            except Exception:
                logger.exception('Could not disconnect laser')
                confirmed = False
        self.relay.close()
        self.devices.clear()
        self.status.setText(
            'Disconnected' if confirmed else 'Shutdown command unconfirmed.'
        )
        self.update_buttons()
        return confirmed


class QuickControls(QtWidgets.QMainWindow):
    def __init__(self, config_path='config.json'):
        super().__init__()
        self.setWindowTitle('microEye Quick Controls')
        self._closing = False
        self.config_path = Path(config_path).absolute()
        self.config_status = QtWidgets.QLabel()
        self.config_status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.config_status.setWordWrap(True)
        self.load_button = QtWidgets.QPushButton(
            'Load Config...', clicked=self.choose_config
        )
        self.load_button.setToolTip(
            'Load cameras, lasers and RelayBox settings while disconnected.'
        )
        self.details_button = QtWidgets.QPushButton(
            'Config Details', clicked=self.show_config
        )
        self.details_button.setEnabled(False)
        self.config = QuickConfig()
        xy_config = {}
        try:
            config = load_quick_config(self.config_path)
            xy_config = config.stage_config(PycroStageXY.NAME)
        except FileNotFoundError:
            self.config_status.setText(
                f'{self.config_path.name} not found. Using defaults.'
            )
        except (OSError, ValueError) as error:
            logger.warning('Could not load %s: %s', self.config_path, error)
            self.config_status.setText(f'Using defaults. {error}')
        else:
            self.record_config(self.config_path, config)

        self.camera = CameraControls(self.config.cameras, self.config.bridge_ports)
        self.camera.disconnected.connect(self.finish_close)
        self.camera.bridge_scan_finished.connect(self.finish_close)
        self.piezo = XYStageControls(
            xy_config, self.camera.default_bridge_port, parent=self
        )
        self.piezo.idle.connect(self.finish_close)
        self.laser = LaserControls(self.config)
        panel = QtWidgets.QWidget()
        main = QtWidgets.QVBoxLayout(panel)
        toolbar = QtWidgets.QHBoxLayout()
        toolbar.addWidget(self.load_button)
        toolbar.addWidget(self.details_button)
        toolbar.addWidget(self.config_status, 1)
        main.addLayout(toolbar)
        layout = QtWidgets.QHBoxLayout()
        main.addLayout(layout, 1)
        layout.addWidget(self.camera, 1)
        controls = QtWidgets.QVBoxLayout()
        controls.addWidget(self.piezo)
        controls.addWidget(self.laser)
        controls.addStretch()
        layout.addLayout(controls)
        self.setCentralWidget(panel)
        self.resize(1040, max(500, self.sizeHint().height()))
        self.show()

    def record_config(self, path, config):
        self.config_path = Path(path).absolute()
        self.config = config
        rows = sum(
            bool(config.lasers[wl].port)
            for wl in LASER_WAVELENGTHS_NM if wl in config.lasers
        )
        count = len(config.cameras)
        cameras = '1 saved camera' if count == 1 else f'{count} saved cameras'
        self.config_status.setText(
            f'Loaded {self.config_path.name}  ·  {cameras}  ·  '
            f'{rows}/{len(LASER_WAVELENGTHS_NM)} laser rows assigned'
        )
        self.config_status.setToolTip(str(self.config_path))
        self.details_button.setEnabled(True)

    def choose_config(self):
        path, _ = getOpenFileName(
            self, 'Load device configuration', str(self.config_path.parent),
            'JSON configuration (*.json);;All files (*)',
        )
        if path:
            try:
                self.load_config(path)
            except (OSError, ValueError, RuntimeError) as error:
                QtWidgets.QMessageBox.warning(self, 'Could not load config', str(error))

    def load_config(self, path):
        '''Replace camera, laser and relay settings without disturbing the XY stage.'''
        if (
            self.camera.camera is not None or self.laser.devices
            or self.laser.relay.isOpen()
        ):
            raise RuntimeError('Disconnect the camera and lasers to load a config.')
        if self.camera.bridge_worker is not None:
            raise RuntimeError('Wait for the camera scan to finish and try again.')
        config = load_quick_config(path)
        self.camera.camera_list.refresh_list()
        self.camera.apply_config(config.cameras, config.bridge_ports)
        self.laser.apply_config(config)
        self.record_config(path, config)

    def show_config(self):
        '''Show the saved values, including offline cameras and inactive presets.'''
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('Saved device settings')
        layout = QtWidgets.QVBoxLayout(dialog)
        path = QtWidgets.QLabel(str(self.config_path))
        path.setWordWrap(True)
        path.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(path)
        tree = QtWidgets.QTreeWidget()
        tree.setHeaderLabels(['Setting', 'Saved value'])

        def add(parent, key, value):
            item = QtWidgets.QTreeWidgetItem(parent, [str(key)])
            if isinstance(value, dict):
                for field, child in value.items():
                    add(item, field, child)
            elif isinstance(value, list):
                item.setText(1, str(len(value)))
                for index, child in enumerate(value, 1):
                    add(item, index, child)
            else:
                item.setText(1, str(value))

        source = self.config.source
        for key in DEVICE_SECTIONS:
            if key in source:
                add(tree, key, source[key])
        tree.expandToDepth(1)
        tree.resizeColumnToContents(0)
        layout.addWidget(tree)
        close = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        dialog.resize(560, 520)
        dialog.exec()
        dialog.deleteLater()

    def closeEvent(self, event):
        if not self._closing:
            self._closing = True
            DisplayManager.CLOSING = True
            self.centralWidget().setEnabled(False)
            if not self.laser.disconnect_devices():
                QtWidgets.QMessageBox.warning(
                    self, 'Laser and shutter',
                    'A shutdown command could not be confirmed.'
                )
        camera_closed = self.camera.disconnect_camera()
        if not camera_closed or self.camera.bridge_worker or self.piezo.worker:
            event.ignore()
            return
        self.piezo.disconnect_stage()
        for bridge in PycroCore._instances.copy().values():
            bridge.close()
        DisplayManager.close_all_displays()
        super().closeEvent(event)

    def finish_close(self):
        if self._closing and self.isVisible():
            QtCore.QTimer.singleShot(0, self.close)

    @staticmethod
    def StartGUI():
        return StartGUI(QuickControls)
