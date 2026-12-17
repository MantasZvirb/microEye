import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from microEye.hardware.quick_config import (
    LaserSettings,
    load_quick_config,
    validate_laser_ports,
)


class ConfigFileTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'devices.json'

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding='utf-8-sig')
        return self.path


class QuickConfigTests(ConfigFileTest):
    def test_device_order_wavelength_and_quick_overrides(self):
        config = load_quick_config(self.write({
            'Lasers': [
                {'class': 'SingleMatchBox', 'port': 'COM9', 'wavelength': 638},
                {'class': 'SingleMatchBox', 'port': 'COM2', 'baudrate': 9600},
                {'class': 'CombinerLaserWidget', 'port': 'COM7'},
            ],
            'QuickControls': {'Lasers': {
                '520': {
                    'class': 'CombinerLaserWidget', 'port': 'COM7',
                    'channel': 3, 'setpoint': 40,
                },
                '638': {'port': 'COM8', 'use_existing_power': True},
            }},
        }))
        self.assertEqual(config.lasers[488], LaserSettings('COM2', 9600))
        self.assertEqual(config.lasers[520], LaserSettings('COM7', 115200, True, 3, 40))
        self.assertEqual(
            config.lasers[638], LaserSettings('COM8', use_existing_power=True)
        )

    def test_preserves_saved_metadata_and_does_not_infer_combiner_line(self):
        source = {
            'Lasers': [{'class': 'CombinerLaserWidget', 'port': 'COM3'}],
            'LaserRelay': {'port': 'COM6', 'alex': False},
            'Cameras': [{'Driver': 'PycroCore', 'Port': '5000', 'Camera ID': 'Cam'}],
            'Pycromanager': {'core_instances': ['5001', 5000]},
            'laser_presets': [{'name': 'Saved', 'lines': [{'state': 'ON'}]}],
        }
        config = load_quick_config(self.write(source))
        self.assertEqual(config.source, source)
        self.assertEqual(config.cameras[0]['Port'], 5000)
        self.assertEqual(config.bridge_ports, (5001, 5000))
        self.assertEqual(config.relay.hold, 0)
        self.assertEqual(config.lasers[488], LaserSettings('COM3', combiner=True))
        with self.assertRaisesRegex(ValueError, 'combiner line'):
            validate_laser_ports(
                config.lasers, config.relay.port, require_channels=True
            )

    def test_only_distinct_combiner_lines_can_share_a_port(self):
        device = {'port': 'COM4', 'class': 'CombinerLaserWidget', 'channel': 1}
        config = {'Lasers': [device, dict(device, channel=2)]}
        self.assertEqual(len(load_quick_config(self.write(config)).lasers), 2)
        for change in ({'channel': 1}, {'baudrate': 9600}, {'class': 'SingleMatchBox'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                other = dict(device, channel=2)
                other.update(change)
                load_quick_config(self.write({'Lasers': [device, other]}))
        config['LaserRelay'] = {'port': 'com4'}
        with self.assertRaisesRegex(ValueError, 'different ports'):
            load_quick_config(self.write(config))

    def test_rejects_malformed_settings(self):
        for data in (
            [], {'unrelated': True}, {'Cameras': [None]},
            {'Cameras': [{'Driver': 'PycroCore', 'Port': 65536}]},
            {'Cameras': [{'Driver': 'miDummy', 'fps': -1}]},
            {'Pycromanager': {'core_instances': ['bad']}},
            {'LaserRelay': {'alex': 'false'}}, {'LaserRelay': {'hold': 1001}},
            {'Lasers': [{'baudrate': 0}]}, {'Lasers': [{'class': 'unknown'}]},
            {'Lasers': [{'channel': 5}]}, {'Lasers': [{'setpoint': float('nan')}]},
            {'QuickControls': {'Lasers': {'520': {'use_existing_power': 'false'}}}},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                load_quick_config(self.write(data))


class QuickControlsTests(ConfigFileTest):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from microEye.hardware import quick_controls

        cls.ui = quick_controls
        app = quick_controls.QtWidgets.QApplication
        cls.app = app.instance() or app([])

    def setUp(self):
        super().setUp()
        discovered = [
            {
                'Driver': 'miDummy', 'Camera ID': 'Cam 0',
                'Model': 'Dummy', 'InUse': False,
            },
            {
                'Driver': 'Basler', 'Camera ID': 'A', 'Model': 'Test',
                'Serial': '42', 'InUse': False, 'FullName': 'live',
            },
        ]

        def discover(camera_list):
            camera_list.cam_list = discovered

        discovery = patch.object(self.ui.CameraList, 'refresh_list', discover)
        discovery.start()
        self.addCleanup(discovery.stop)
        display = self.ui.DisplayManager
        self.addCleanup(setattr, display, 'CLOSING', display.CLOSING)
        self.window = self.ui.QuickControls(self.write({
            'LaserRelay': {'port': 'COM6'},
            'Cameras': [{'Driver': 'miDummy', 'IR': True}],
        }))
        self.addCleanup(self.window.close)

    def test_load_button_updates_all_devices_without_opening_them(self):
        window = self.window
        cam, laser = window.camera, window.laser
        window.piezo.bridge_port.setValue(5200)
        cam.remember_camera(0)
        data = {
            'Cameras': [
                {'Driver': 'miDummy', 'IR': True},
                {'Driver': 'Basler', 'Serial': '42', 'InUse': True, 'FullName': 'old'},
                {'Driver': 'Vimba', 'Serial': 'absent'},
            ],
            'LaserRelay': {'port': 'COM5', 'baudrate': 57600, 'alex': True, 'hold': 75},
            'Lasers': [{'port': 'COM4', 'wavelength': 520, 'setpoint': 1.5}],
            'Pycromanager': {'core_instances': [6000]},
        }
        chosen = (str(self.write(data)), '')
        picker = patch.object(self.ui, 'getOpenFileName', return_value=chosen)
        with picker, patch.object(laser.relay, 'sendConfig') as send:
            window.load_button.click()
            send.assert_not_called()
            self.assertFalse(laser.relay.isOpen())
            self.assertFalse(laser.devices)
            self.assertIsNone(cam.camera)
            self.assertEqual(cam.selection.currentData()['FullName'], 'live')
            self.assertFalse(cam.selection.model().item(2).isEnabled())
            self.assertEqual(cam.bridge_ports, (6000,))
            self.assertEqual(window.piezo.bridge_port.value(), 5200)
            self.assertEqual((laser.relay_port, laser.relay_baud), ('COM5', 57600))
            row = laser.rows[1]
            self.assertEqual(row.settings, LaserSettings('COM4', setpoint=1.5))
            self.assertFalse(row.laser_button.isEnabled())
            laser.write_shutters(rows=[row])
            send.assert_called_once_with('L520OFFALEXONHOLD75\r')

    def test_invalid_reload_and_busy_devices_preserve_current_config(self):
        window = self.window
        original = window.config
        self.path.write_text('{', encoding='utf-8')
        with self.assertRaises(ValueError):
            window.load_config(self.path)
        with self.assertRaises(ValueError):
            window.load_config(self.write({
                'LaserRelay': {'port': 'COM2'}, 'Lasers': [1],
            }))
        self.write({'LaserRelay': {'port': 'COM2'}})
        for target, attribute in (
            (window.camera, 'camera'), (window.camera, 'bridge_worker'),
            (window.laser, 'devices'),
        ):
            busy = patch.object(target, attribute, object())
            with busy, self.assertRaises(RuntimeError):
                window.load_config(self.path)
        self.assertIs(window.config, original)
        self.assertEqual(window.laser.relay_port, 'COM6')
        self.assertEqual(window.camera.selection.currentData()['Driver'], 'miDummy')

    def test_reload_updates_bridge_discovery_and_clears_previous_settings(self):
        cam = self.window.camera
        data = {
            'Pycromanager': {'core_instances': [5100, 5101]},
            'Cameras': [
                {'Driver': 'PycroCore', 'Camera ID': 'Acquisition', 'Port': 5102},
                {'Driver': 'PycroCore', 'Camera ID': 'IR', 'IR': True},
            ],
        }
        with patch.object(cam, 'scan_bridges') as scan:
            self.window.load_config(self.write(data))
            scan.assert_called_once_with()
            self.assertEqual(cam.bridge_ports, (5102, 5100, 5101))
            self.assertEqual(cam.selection.count(), 4)
            self.assertEqual(self.window.laser.relay_port, '')
            self.window.load_config(self.write({'Cameras': []}))
            self.assertEqual(cam.selection.count(), 2)
            self.assertEqual(cam.bridge_ports, (self.ui.DEFAULT_BRIDGE_PORT,))
            scan.assert_called_once_with()
