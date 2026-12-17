'''Read the device settings used by Quick Controls without opening hardware.'''

import json
from dataclasses import dataclass, field
from pathlib import Path

LASER_WAVELENGTHS_NM = (488, 520, 638)
DEVICE_SECTIONS = (
    'Cameras', 'LaserRelay', 'Lasers', 'QuickControls', 'laser_presets', 'Pycromanager',
)


@dataclass
class LaserSettings:
    port: str = ''
    baud: int = 115200
    combiner: bool = False
    channel: int = 0
    setpoint: float = 0
    use_existing_power: bool = False


@dataclass
class RelaySettings:
    port: str = ''
    baud: int = 115200
    alex: bool = False
    hold: int = 0


@dataclass
class QuickConfig:
    cameras: list[dict] = field(default_factory=list)
    bridge_ports: tuple[int, ...] = ()
    lasers: dict[int, LaserSettings] = field(default_factory=dict)
    relay: RelaySettings = field(default_factory=RelaySettings)
    source: dict = field(default_factory=dict)

    def stage_config(self, class_name):
        '''Get the startup stage independently of subsequent device reloads.'''
        stages = _object(self.source.get('Stages', {}), 'Stages')
        for stage in stages.values():
            if isinstance(stage, dict) and stage.get('class_name') == class_name:
                config = _object(stage.get('config', {}), class_name)
                bridge = _object(config.get('pycromanager', {}), 'Stage bridge')
                if bridge.get('port') is not None:
                    _integer(bridge['port'], 'Stage bridge port', 1, 65535)
                label = bridge.get('label')
                if label is not None and not isinstance(label, str):
                    raise ValueError('Stage label must be a string.')
                return config
        return {}


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be a JSON object.')
    return value


def _list(value, name):
    if not isinstance(value, list):
        raise ValueError(f'{name} must be a list.')
    return value


def _integer(value, name, minimum, maximum):
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer from {minimum} to {maximum}.')
    return value


def _boolean(device, key, name):
    value = device.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f'{name}.{key} must be true or false.')
    return value


def _serial_settings(device, name):
    port = device.get('port', '')
    if not isinstance(port, str):
        raise ValueError(f'{name}.port must be a serial port name.')
    baud = _integer(device.get('baudrate', 115200), f'{name}.baudrate', 1, 4_000_000)
    return port.strip(), baud


def _laser(device, name):
    port, baud = _serial_settings(device, name)
    model = device.get('class', 'SingleMatchBox')
    combiner = model in ('CombinerLaserWidget', 'IO MatchBox Laser Combiner')
    if not combiner and model not in ('SingleMatchBox', 'IO MatchBox Single Laser'):
        raise ValueError(f'Unsupported laser class in {name}: {model}')
    channel = _integer(device.get('channel', 0), f'{name}.channel', 0, 4)
    setpoint = device.get('setpoint', 0)
    if type(setpoint) not in (int, float) or not 0 <= setpoint <= 100_000:
        raise ValueError(f'{name}.setpoint must be between 0 and 100000.')
    if combiner and int(setpoint) != setpoint:
        raise ValueError(f'{name}.setpoint must be a whole number of mA.')
    existing = _boolean(device, 'use_existing_power', name)
    if combiner and existing:
        raise ValueError(f'{name}.use_existing_power requires a single MatchBox.')
    return LaserSettings(port, baud, combiner, channel, setpoint, existing)


def _lasers(config):
    # miEye saves devices in panel order. A wavelength, when present, takes
    # precedence over that order. Never guess a missing combiner line.
    lasers = {}
    unassigned = []
    for index, device in enumerate(_list(config.get('Lasers', []), 'Lasers')):
        name = f'Lasers[{index}]'
        settings = _laser(_object(device, name), name)
        if 'wavelength' not in device:
            unassigned.append(settings)
            continue
        wavelength = _integer(device['wavelength'], f'{name}.wavelength', 1, 9999)
        if wavelength in lasers:
            raise ValueError(f'Multiple lasers assigned to {wavelength} nm.')
        lasers[wavelength] = settings
    remaining = [wl for wl in LASER_WAVELENGTHS_NM if wl not in lasers]
    lasers.update(zip(remaining, unassigned))

    quick = _object(config.get('QuickControls', {}), 'QuickControls')
    overrides = _object(quick.get('Lasers', {}), 'QuickControls.Lasers')
    for key, device in overrides.items():
        name = f'QuickControls.Lasers.{key}'
        wavelength = _integer(key, 'Laser wavelength', 1, 9999)
        lasers[wavelength] = _laser(_object(device, name), name)
    return lasers


def validate_laser_ports(lasers, relay_port, *, require_channels=False):
    '''Check shared serial ports both at import and after edits in Laser Settings.'''
    ports = {}
    channels = set()
    for wavelength, settings in lasers.items():
        if not settings.port:
            continue
        port = settings.port.casefold()
        if port == relay_port.casefold():
            raise ValueError('The RelayBox and laser devices need different ports.')
        shared = (settings.combiner, settings.baud)
        if ports.setdefault(port, shared) != shared:
            raise ValueError('Use the same device type and baud rate on a shared port.')
        channel = settings.channel if settings.combiner else 0
        if settings.combiner and not 1 <= channel <= 4:
            if require_channels:
                raise ValueError(f'Select a combiner line for {wavelength} nm.')
            continue
        if (port, channel) in channels:
            raise ValueError('Each row needs a different device or combiner line.')
        channels.add((port, channel))


def _camera(device, index):
    name = f'Cameras[{index}]'
    camera = _object(device, name).copy()
    if not isinstance(camera.get('Driver'), str) or not camera['Driver'].strip():
        raise ValueError(f'{name}.Driver must be a camera driver name.')
    for key in ('Camera ID', 'Device ID', 'Serial'):
        if isinstance(camera.get(key), (dict, list)):
            raise ValueError(f'{name}.{key} must be a camera identifier.')
    _boolean(camera, 'IR', name)
    if camera['Driver'] == 'PycroCore' and 'Port' in camera:
        camera['Port'] = _integer(camera['Port'], f'{name}.Port', 1, 65535)
    for key in ('exposure_ms', 'fps'):
        if key in camera:
            value = camera[key]
            if type(value) not in (int, float) or not 0 <= value <= 1e9:
                raise ValueError(f'{name}.{key} must be between 0 and 1e9.')
    return camera


def load_quick_config(path) -> QuickConfig:
    '''Validate an entire file before replacing any settings in the dialog.'''
    config = _object(json.loads(Path(path).read_text(encoding='utf-8-sig')), 'Config')
    if 'Stages' not in config and not any(key in config for key in DEVICE_SECTIONS):
        raise ValueError('This file contains no microEye device settings.')
    relay = _object(config.get('LaserRelay', {}), 'LaserRelay')
    port, baud = _serial_settings(relay, 'LaserRelay')
    lasers = _lasers(config)
    validate_laser_ports(lasers, port)
    bridges = _object(config.get('Pycromanager', {}), 'Pycromanager')
    ports = _list(bridges.get('core_instances', []), 'Pycromanager.core_instances')
    cameras = _list(config.get('Cameras', []), 'Cameras')
    return QuickConfig(
        cameras=[_camera(device, i) for i, device in enumerate(cameras)],
        bridge_ports=tuple(_integer(p, 'Micro-Manager port', 1, 65535) for p in ports),
        lasers=lasers,
        relay=RelaySettings(
            port, baud,
            alex=_boolean(relay, 'alex', 'LaserRelay'),
            hold=_integer(relay.get('hold', 0), 'LaserRelay.hold', 0, 1000),
        ),
        source=config,
    )
