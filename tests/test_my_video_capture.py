import base64
import json
import unittest
from contextlib import ExitStack
from gc import collect
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, get_ident
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, call, patch
from weakref import ref

import imagingcontrol4 as ic4
import numpy as np

from my_video_capture import CameraConfigError, CameraConnectionError, CameraError, CameraStateError, MyVideoCapture
from my_video_capture._stream import _TriggerListener


class MyVideoCaptureTest(unittest.TestCase):
    def setUp(self):
        self.grabber = Mock(spec=ic4.Grabber)
        self.grabber.is_device_open = True
        self.grabber.is_device_valid = True
        self.grabber.is_streaming = True
        self.device = SimpleNamespace(unique_name="camera-a")
        self.grabber.device_info = self.device
        self.original_sink = Mock(spec=ic4.SnapSink)
        self.new_sink = Mock(spec=ic4.SnapSink)

        self.exposure = Mock(
            spec=ic4.PropFloat, minimum=20.0, maximum=10000.0, value=100.0,
            is_readonly=False, is_locked=False, increment_mode=ic4.PropertyIncrementMode.NONE,
        )
        self.gain = Mock(
            spec=ic4.PropFloat, minimum=0.0, maximum=24.0, value=1.0,
            is_readonly=False, is_locked=False, increment_mode=ic4.PropertyIncrementMode.NONE,
        )
        self.properties = self.grabber.device_property_map
        self.properties.get_value_str.return_value = "Continuous"
        camera_values = {ic4.PropId.EXPOSURE_TIME: self.exposure, ic4.PropId.GAIN: self.gain}
        self.properties.find_float.side_effect = camera_values.__getitem__
        self.nodes = dict(camera_values)
        self.nodes["Gamma"] = Mock(
            spec=ic4.PropFloat, minimum=0.009999999776482582, maximum=4.0,
            increment_mode=ic4.PropertyIncrementMode.INCREMENT, increment=0.01,
        )
        self.nodes["OffsetX"] = Mock(
            spec=ic4.PropInteger, minimum=0, maximum=256, increment_mode=ic4.PropertyIncrementMode.INCREMENT,
            increment=4,
        )
        self.nodes["TriggerMode"] = Mock(spec=ic4.PropEnumeration, entries=[
            SimpleNamespace(name="Off", display_name="Off", is_available=True),
            SimpleNamespace(name="On", display_name="On", is_available=True),
            SimpleNamespace(name="Unavailable", display_name="Unavailable", is_available=False),
        ])
        self.nodes["PixelFormat"] = Mock(spec=ic4.PropEnumeration, entries=[
            SimpleNamespace(name="Mono8", display_name="Mono 8", value=ic4.PixelFormat.Mono8.value, is_available=True),
        ])
        self._add_auto("ExposureAuto", "Continuous")
        self._add_auto("GainAuto", "Continuous")
        self.properties.find.side_effect = self._find_property

        patches = ExitStack()
        self.addCleanup(patches.close)
        self.properties.get_value_int.return_value = ic4.PixelFormat.Mono12p.value
        self.transforms = patches.enter_context(patch.object(
            ic4.PixelFormat, "enum_transforms", return_value=[ic4.PixelFormat.Mono8, ic4.PixelFormat.Mono16],
        ))
        self.get_version_info = patches.enter_context(patch.object(ic4.Library, "get_version_info"))
        self.devices = patches.enter_context(patch.object(ic4.DeviceEnum, "devices", return_value=[self.device]))
        patches.enter_context(patch.object(ic4, "Grabber", return_value=self.grabber))
        self.snap_sink = patches.enter_context(
            patch.object(ic4, "SnapSink", side_effect=[self.original_sink, self.new_sink])
        )

    def _add_auto(self, name, value):
        kind = ic4.PropBoolean if isinstance(value, bool) else ic4.PropEnumeration
        node = Mock(spec=kind, value=value, is_available=True, is_readonly=False, is_locked=False)
        if kind is ic4.PropEnumeration:
            node.entries = [SimpleNamespace(name=v, display_name=v, is_available=True) for v in ("Off", value)]
        node.name = name
        self.nodes[name] = node

    def _find_property(self, name):
        if name not in self.nodes:
            raise ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, name)
        return self.nodes[name]

    @patch("my_video_capture._stream._TriggerSink")
    def test_software_trigger_and_return_to_continuous_capture(self, trigger_sink):
        with MyVideoCapture() as cap:
            with self.assertRaises(CameraStateError):
                cap.fire_software_trigger()
            cap.set_software_trigger_enabled(True)
            self.properties.set_value.assert_has_calls([
                call("TriggerSource", "Software"), call("TriggerMode", "On"),
            ])
            cap.fire_software_trigger()
            self.properties.execute_command.assert_called_once_with("TriggerSoftware")
            snap = trigger_sink.return_value.snap_single
            snap.assert_not_called()
            frame = np.zeros((2, 3, 3), dtype=np.uint8)
            snap.return_value.numpy_copy.return_value = frame
            self.assertIs(cap.read(500)[1], frame)
            snap.return_value.release.assert_called_once()
            cap.set_software_trigger_enabled(False)
            self.properties.set_value.assert_called_with("TriggerMode", "Off")
            self.grabber.stream_setup.assert_called_with(self.new_sink)
            with self.assertRaises(CameraStateError):
                cap.fire_software_trigger()

    @patch("my_video_capture._stream._TriggerSink")
    def test_trigger_distinguishes_stopped_stream_from_disconnection(self, trigger_sink):
        with MyVideoCapture() as camera:
            camera.set_software_trigger_enabled(True)
            self.grabber.is_streaming = False
            with self.assertRaises(CameraStateError):
                camera.fire_software_trigger()
            self.grabber.is_device_valid = False
            with self.assertRaises(CameraConnectionError):
                camera.fire_software_trigger()
            self.properties.execute_command.assert_not_called()

    @patch("my_video_capture._stream._TriggerSink")
    def test_trigger_mode_property_restarts_once_with_the_matching_sink(self, trigger_sink):
        values = {"TriggerMode": "Off", "TriggerSource": "Software"}
        self.properties.get_value_str.side_effect = values.__getitem__
        self.properties.set_value.side_effect = values.__setitem__
        with MyVideoCapture() as camera:
            camera.set_property("TriggerMode", "On", restart_stream=True)
            self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
            camera.fire_software_trigger()
            self.properties.execute_command.assert_called_once_with("TriggerSoftware")
            frame = object()
            trigger_sink.return_value.snap_single.return_value.numpy_copy.return_value = frame
            self.assertEqual(camera.read(timeout_ms=100), (True, frame))

            camera.set_property("TriggerMode", "Off", restart_stream=True)
            self.grabber.stream_setup.assert_called_with(self.new_sink)
            with self.assertRaises(CameraStateError):
                camera.fire_software_trigger()
            self.assertEqual(self.grabber.stream_stop.call_count, 2)
            self.assertEqual(self.grabber.stream_setup.call_count, 3)

    @patch("my_video_capture._stream._TriggerSink")
    def test_trigger_source_property_restarts_only_when_the_sink_changes(self, trigger_sink):
        self.nodes["TriggerSource"] = Mock(spec=ic4.PropEnumeration, entries=[
            SimpleNamespace(name=value, display_name=value, is_available=True) for value in ("Line0", "Software")
        ])
        values = {"TriggerMode": "Off", "TriggerSource": "Software"}
        self.properties.get_value_str.side_effect = values.__getitem__
        self.properties.set_value.side_effect = values.__setitem__
        with MyVideoCapture() as camera:
            camera.set_property("TriggerSource", "Line0")
            camera.set_property("TriggerMode", "On")
            self.grabber.stream_stop.assert_not_called()
            with self.assertRaises(CameraStateError):
                camera.fire_software_trigger()

            camera.set_property("TriggerSource", "Software")
            self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
            camera.fire_software_trigger()
            camera.set_property("TriggerSource", "Software")
            self.grabber.stream_stop.assert_called_once_with()

            camera.set_property("TriggerSource", "Line0")
            self.grabber.stream_setup.assert_called_with(self.new_sink)
            with self.assertRaises(CameraStateError):
                camera.fire_software_trigger()

    @patch("my_video_capture._stream._TriggerSink")
    def test_trigger_mode_property_uses_camera_readback_without_source(self, trigger_sink):
        self.properties.get_value_str.side_effect = [
            "Off", "On", ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, "TriggerSource"), "Off",
        ]
        with MyVideoCapture() as camera:
            camera.set_property("TriggerMode", True)
            self.properties.find_command.assert_called_once_with("TriggerSoftware")
            self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
            camera.fire_software_trigger()
            camera.set_property("TriggerMode", False)
            self.grabber.stream_setup.assert_called_with(self.new_sink)
            with self.assertRaises(CameraStateError):
                camera.fire_software_trigger()

    @patch("my_video_capture._stream._TriggerSink")
    def test_trigger_without_source_survives_stream_restart(self, trigger_sink):
        with MyVideoCapture() as cap:
            self.properties.set_value.side_effect = [
                ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, "TriggerSource"), None,
            ]
            cap.set_software_trigger_enabled(True)
            cap.restart_stream()
            self.assertEqual(trigger_sink.call_count, 2)
            cap.fire_software_trigger()
            self.properties.execute_command.assert_called_once_with("TriggerSoftware")

    @patch("my_video_capture._stream._TriggerSink")
    def test_restore_trigger_source_from_capture_config(self, trigger_sink):
        self.device.serial = "001"
        self.device.model_name = "A"
        values = {"TriggerMode": "On", "TriggerSource": "Software"}
        self.properties.get_value_str.side_effect = values.__getitem__
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text(json.dumps({"devices": [{"name": "camera-a", "state": values}]}))
            with MyVideoCapture(path) as camera:
                camera.fire_software_trigger()
                self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
                values["TriggerSource"] = "Line0"
                path.write_text(json.dumps({"devices": [{"name": "camera-a", "state": values}]}))
                camera.load_config(config_file_path=path)
                self.grabber.stream_setup.assert_called_with(self.original_sink)
                with self.assertRaises(CameraStateError):
                    camera.fire_software_trigger()
        self.properties.execute_command.assert_called_once_with("TriggerSoftware")

    @patch("my_video_capture._stream._TriggerSink")
    def test_reload_trigger_without_source(self, trigger_sink):
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            path.write_text(json.dumps({"ic4_state": "YQ==", "flip": [False, False]}))
            self.properties.get_value_str.side_effect = [
                "On", ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, "TriggerSource"),
            ]
            camera.load_config(path)
            self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
            camera.fire_software_trigger()
            self.properties.execute_command.assert_called_once_with("TriggerSoftware")

    def test_trigger_listener_keeps_stop_notification_on_previous_stream(self):
        listener = _TriggerListener()
        sink = Mock(spec=ic4.QueueSink, is_cancel_requested=False)
        image_type = Mock(spec=ic4.ImageType)
        listener.sink_connected(sink, image_type, 2)
        previous = listener.frames
        listener.sink_disconnected(sink)
        listener.sink_connected(sink, image_type, 2)
        frame = Mock()
        sink.try_pop_output_buffer.side_effect = [frame, None]
        listener.frames_queued(sink)
        self.assertIs(listener.frames.get_nowait(), frame)
        self.assertIsNone(previous.get_nowait())

    def test_trigger_listener_drains_sdk_queue_and_releases_unread_buffers(self):
        listener = _TriggerListener()
        sink = Mock(spec=ic4.QueueSink, is_cancel_requested=False)
        first, second = Mock(), Mock()
        sink.try_pop_output_buffer.side_effect = [first, second, None]
        listener.frames_queued(sink)
        self.assertEqual(sink.try_pop_output_buffer.call_count, 3)
        self.assertIs(listener.frames.get_nowait(), first)
        listener.sink_disconnected(sink)
        first.release.assert_not_called()
        second.release.assert_called_once()
        self.assertIsNone(listener.frames.get_nowait())

    @patch("my_video_capture._stream._TriggerSink")
    def test_detect_trigger_without_config(self, trigger_sink):
        self.properties.get_value_str.side_effect = {"TriggerMode": "On", "TriggerSource": "Software"}.__getitem__
        with MyVideoCapture() as camera:
            self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
            camera.fire_software_trigger()
        self.properties.execute_command.assert_called_once()

    @patch("my_video_capture._stream._TriggerSink")
    def test_dialog_restarts_only_when_trigger_sink_changes(self, trigger_sink):
        values = {"TriggerMode": "Off", "TriggerSource": "Software"}
        self.properties.get_value_str.side_effect = values.__getitem__
        with patch.object(ic4, "Dialogs", create=True), patch.object(ic4, "PropertyDialogFlags", create=True):
            with MyVideoCapture() as camera:
                values["TriggerMode"] = "On"
                camera.show_property_dialog()
                self.grabber.stream_setup.assert_called_with(trigger_sink.return_value)
                camera.fire_software_trigger()
                camera.show_property_dialog()
                self.grabber.stream_stop.assert_called_once()
                values["TriggerMode"] = "Off"
                camera.show_property_dialog()
                self.grabber.stream_setup.assert_called_with(self.new_sink)
                with self.assertRaises(CameraStateError):
                    camera.fire_software_trigger()

    @patch.object(ic4.Library, "init")
    def test_library_init_errors_preserve_message_and_cause(self, init):
        self.get_version_info.side_effect = RuntimeError("Library.init was not called")
        for error in (RuntimeError("ic4_init_library failed"), FileNotFoundError("Unable to find ic4core.dll")):
            with self.subTest(error=type(error).__name__):
                init.side_effect = error
                with self.assertRaises(CameraError) as caught:
                    MyVideoCapture()
                self.assertEqual(str(caught.exception), str(error))
                self.assertIs(caught.exception.__cause__, error)
        self.devices.assert_not_called()

    @patch.object(ic4.Library, "init")
    def test_library_init_runs_only_for_the_first_camera(self, init):
        self.get_version_info.side_effect = [RuntimeError("Library.init was not called"), "IC4"]
        with MyVideoCapture():
            init.assert_called_once_with()
        with MyVideoCapture():
            init.assert_called_once_with()

    def test_open_first_camera(self):
        self.devices.return_value = [self.device, SimpleNamespace(unique_name="camera-b")]
        with MyVideoCapture():
            self.grabber.device_open.assert_called_once_with(self.device)

    def test_no_camera_connected(self):
        self.devices.return_value = []
        with self.assertRaises(CameraConnectionError):
            MyVideoCapture()
        self.grabber.device_open.assert_not_called()

    def test_available_property_names(self):
        self.properties.all = [
            SimpleNamespace(name="Gain", is_available=True, type=ic4.PropertyType.FLOAT),
            SimpleNamespace(name="Gamma", is_available=False, type=ic4.PropertyType.FLOAT),
            SimpleNamespace(name="Image", is_available=True, type=ic4.PropertyType.CATEGORY),
        ]
        with MyVideoCapture() as camera:
            self.assertEqual(camera.list_available_properties(), ["Gain"])

    def test_operations_distinguish_disconnected_and_released_cameras(self):
        def check_operations(expected):
            self.assertRaises(expected, camera.list_available_properties)
            self.assertRaises(expected, camera.get_property_info, "Gain")
            self.assertRaises(expected, camera.set_property, "Gain", 1)
            self.assertRaises(expected, camera.save_config, Path(folder) / "camera.json")
            self.assertRaises(expected, camera.list_available_output_formats)
            self.assertRaises(expected, camera.set_output_format, "Mono8")
            self.assertRaises(expected, camera.restart_stream)
            self.assertRaises(expected, camera.set_software_trigger_enabled, True)
            self.assertRaises(expected, camera.fire_software_trigger)
            self.assertRaises(expected, camera.set_flip, horizontal=True)
            self.assertEqual(camera.read(0), (False, None))

        with TemporaryDirectory() as folder, MyVideoCapture() as camera, patch.object(
            type(self.grabber), "device_property_map", new_callable=PropertyMock, create=True
        ) as props:
            self.grabber.is_device_valid = False
            check_operations(CameraConnectionError)
            camera.release()
            check_operations(CameraStateError)
            props.assert_not_called()
            self.grabber.stream_stop.assert_not_called()

    def test_property_list_rejects_release_while_dialog_is_open(self):
        self.properties.all = []

        def release_during_dialog(*args, **kwargs):
            camera.release()
            self.grabber.device_close.assert_not_called()
            with self.assertRaises(CameraStateError):
                camera.list_available_properties()

        with MyVideoCapture() as camera, patch.object(ic4, "Dialogs", create=True) as dialogs:
            dialogs.grabber_device_properties.side_effect = release_during_dialog
            with patch.object(ic4, "PropertyDialogFlags", create=True):
                camera.show_property_dialog()
            self.grabber.device_close.assert_called_once_with()
            with self.assertRaises(CameraStateError):
                camera.list_available_properties()

    def test_camera_error_catches_sdk_failures_and_preserves_the_cause(self):
        with MyVideoCapture() as camera:
            for code, expected in (
                (ic4.ErrorCode.DeviceNotFound, CameraConnectionError),
                (ic4.ErrorCode.DeviceInvalid, CameraConnectionError),
                (ic4.ErrorCode.InvalidOperation, CameraStateError),
                (ic4.ErrorCode.DeviceError, CameraError),
            ):
                error = ic4.IC4Exception(code, "enumeration failed")
                with self.subTest(code=code), patch.object(
                    type(self.properties), "all", new=PropertyMock(side_effect=error), create=True
                ):
                    with self.assertRaises(CameraError) as caught:
                        camera.list_available_properties()
                    self.assertIs(type(caught.exception), expected)
                    self.assertNotIsInstance(caught.exception, (ConnectionError, RuntimeError))
                    self.assertEqual(str(caught.exception), error.message)
                    self.assertIs(caught.exception.__cause__, error)

    def test_set_property_updates_reconnect_state_only_after_success(self):
        with MyVideoCapture(auto_reconnect=True) as cap:
            self.grabber.device_save_state.reset_mock()
            cap.set_property("TriggerMode", "Off")
            self.properties.set_value.assert_called_once_with("TriggerMode", "Off")
            self.grabber.device_save_state.assert_called_once_with()
            with self.assertRaises(TypeError):
                cap.set_property("Gamma", object())
            self.properties.set_value.assert_called_once_with("TriggerMode", "Off")
            self.grabber.device_save_state.assert_called_once_with()
            self.grabber.stream_stop.assert_not_called()

    def test_set_property_rejects_invalid_numbers_before_writing(self):
        self.nodes["Sharpness"] = Mock(
            spec=ic4.PropInteger, minimum=0, maximum=14, increment_mode=ic4.PropertyIncrementMode.INCREMENT, increment=1,
        )
        with MyVideoCapture() as camera:
            for name, value, error in (
                ("Gamma", -0.1, ValueError), ("Gamma", 4.1, ValueError),
                ("Gamma", float("nan"), ValueError), ("Gamma", float("inf"), ValueError),
                ("Gamma", 1.225, ValueError), ("Gamma", "1.0", TypeError), ("Gamma", True, TypeError),
                ("Sharpness", 15, ValueError), ("Sharpness", 6.5, ValueError),
                ("Sharpness", False, TypeError), ("Sharpness", "6", TypeError),
            ):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(error, name):
                    camera.set_property(name, value)
            self.properties.set_value.assert_not_called()
            camera.set_property("Gamma", 4)
            camera.set_property("Gamma", 1.2000000476837158)
            camera.set_property("Sharpness", 6.0)
            self.assertIs(type(self.properties.set_value.call_args.args[1]), int)

    def test_set_property_checks_numeric_value_set_and_integer_precision(self):
        lower = 2 ** 53
        self.nodes["Target"] = Mock(
            spec=ic4.PropInteger, minimum=lower, maximum=lower + 4,
            increment_mode=ic4.PropertyIncrementMode.VALUE_SET, valid_value_set=[lower, lower + 1, lower + 4],
        )
        with MyVideoCapture() as camera:
            with self.assertRaisesRegex(ValueError, "Target"):
                camera.set_property("Target", lower + 2)
            camera.set_property("Target", lower + 1)
            self.properties.set_value.assert_called_once_with("Target", lower + 1)

    def test_float_value_set_writes_nearest_candidate_within_single_precision(self):
        self.nodes["Target"] = Mock(
            spec=ic4.PropFloat, minimum=0.0, maximum=1.2,
            increment_mode=ic4.PropertyIncrementMode.VALUE_SET, valid_value_set=[0.0, 0.5, 1.2],
        )
        with MyVideoCapture() as camera:
            camera.set_property("Target", 1.2000000476837158)
            camera.set_property("Target", 0.49999999)
            for value in (0.00001, 0.501, 1.201, float("nan")):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    camera.set_property("Target", value)
            self.assertEqual(self.properties.set_value.call_args_list, [call("Target", 1.2), call("Target", 0.5)])

    def test_set_property_passes_boolean_enum_values_to_ic4(self):
        with MyVideoCapture() as camera:
            camera.set_property("TriggerMode", True)
            camera.set_property("TriggerMode", False)
            self.assertEqual(self.properties.set_value.call_args_list, [
                call("TriggerMode", True), call("TriggerMode", False),
            ])

    def test_set_property_validates_boolean_string_enum_and_command(self):
        self.nodes["ToneMappingEnable"] = Mock(spec=ic4.PropBoolean)
        self.nodes["DeviceUserID"] = Mock(spec=ic4.PropString, max_length=4)
        self.nodes["TriggerSoftware"] = Mock(spec=ic4.PropCommand)
        with MyVideoCapture() as camera:
            for name, value, error in (
                ("ToneMappingEnable", 1, TypeError), ("ToneMappingEnable", "False", TypeError),
                ("DeviceUserID", 1, TypeError), ("DeviceUserID", "abcde", ValueError),
                ("TriggerMode", 1, TypeError), ("TriggerMode", "Unavailable", ValueError),
                ("TriggerMode", "invalid", ValueError), ("TriggerSoftware", False, ValueError),
                ("TriggerSoftware", 1.0, TypeError),
            ):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(error, name):
                    camera.set_property(name, value)
            self.properties.set_value.assert_not_called()
            camera.set_property("ToneMappingEnable", True)
            camera.set_property("DeviceUserID", "test")
            camera.set_property("TriggerSoftware", True)
            self.assertEqual(self.properties.set_value.call_count, 3)

    def test_set_property_preserves_pixel_format_codes_and_display_names(self):
        with MyVideoCapture() as camera:
            camera.set_property("PixelFormat", "Mono 8")
            camera.set_property("PixelFormat", ic4.PixelFormat.Mono8)
            with self.assertRaisesRegex(ValueError, "PixelFormat"):
                camera.set_property("PixelFormat", ic4.PixelFormat.Mono16)
            self.assertEqual(self.properties.set_value.call_count, 2)

    def test_incompatible_pixel_format_is_rejected_before_writing(self):
        self.snap_sink.side_effect = [self.original_sink, Mock(), Mock(), Mock(), self.new_sink]
        frame = np.zeros((2, 3, 1), dtype=np.uint16)
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        with MyVideoCapture(auto_reconnect=True) as camera:
            camera.set_output_format("Mono16")
            self.transforms.return_value = [ic4.PixelFormat.Mono8]
            self.grabber.device_save_state.reset_mock()
            for value in ("Mono8", "Mono 8", ic4.PixelFormat.Mono8.value):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Mono16"):
                    camera.set_property("PixelFormat", value, restart_stream=True)
            self.properties.set_value.assert_not_called()
            self.grabber.device_save_state.assert_not_called()
            np.testing.assert_array_equal(camera.read(timeout_ms=100)[1], frame[:, :, 0])

    def test_pixel_format_is_saved_for_reconnect_after_successful_restart(self):
        current = bytearray(b"Mono8")
        self.grabber.device_save_state.side_effect = [bytearray(b"Mono12p"), current]
        self.snap_sink.side_effect = [self.original_sink, Mock(), self.new_sink]
        self.grabber.device_open_from_state.side_effect = lambda _state: setattr(self.grabber, "is_device_valid", True)
        with MyVideoCapture(auto_reconnect=True) as camera:
            camera.set_property("PixelFormat", "Mono8", restart_stream=True)
            self.grabber.is_device_valid = False
            (notify,) = self.grabber.event_add_device_lost.call_args.args
            notify(self.grabber)
            self.assertTrue(camera.read(timeout_ms=2000)[0])
            self.grabber.device_open_from_state.assert_called_once_with(current)

    def test_invalid_offset_leaves_auto_center_and_saved_state_untouched(self):
        self._add_auto("OffsetAutoCenter", "On")
        self.grabber.device_save_state.return_value = bytearray(b'{"properties":{}}')
        with MyVideoCapture(auto_reconnect=True) as camera:
            self.grabber.device_save_state.reset_mock()
            with self.assertRaisesRegex(ValueError, "OffsetX.*4"):
                camera.set_property("OffsetX", 5)
            self.properties.set_value.assert_not_called()
            self.grabber.device_save_state.assert_not_called()

    def test_set_property_rejects_non_numeric_exposure_and_gain(self):
        self.properties.set_value.side_effect = ic4.IC4Exception(ic4.ErrorCode.GenICamAccessDenied, "locked")
        with MyVideoCapture() as camera:
            for name, value in (("ExposureTime", "abc"), ("ExposureTime", "5000"), ("Gain", True)):
                with self.subTest(name=name), self.assertRaises(TypeError):
                    camera.set_property(name, value)
            self.assertEqual((self.exposure.value, self.gain.value), (100.0, 1.0))
            self.properties.set_value.assert_not_called()

    def test_set_property_can_restart_stream_for_other_properties(self):
        with MyVideoCapture() as camera:
            camera.set_property("Gamma", 1.2, restart_stream=True)
            self.properties.set_value.assert_called_once_with("Gamma", 1.2)
            self.grabber.stream_stop.assert_called_once_with()
            self.grabber.stream_setup.assert_called_with(self.new_sink)

    def test_set_property_skips_auto_modes_already_off(self):
        self.nodes["ExposureAuto"].value = "Off"
        self.nodes["GainAuto"].value = "Off"
        self._add_auto("IrisAuto", False)
        self.nodes["Iris"] = self.gain
        with MyVideoCapture() as camera:
            camera.set_property("ExposureTime", 5000)
            camera.set_property("Gain", 6)
            camera.set_property("Iris", 3)
            self.assertEqual((self.exposure.value, self.gain.value), (5000, 6))
            self.properties.set_value.assert_called_once_with("Iris", 3)

    def test_set_property_disables_only_the_corresponding_auto_mode(self):
        cases = (
            ("BalanceRatio", "BalanceWhiteAuto", "Continuous", "Off"),
            ("BalanceWhiteTemperature", "BalanceWhiteAuto", "Continuous", "Off"),
            ("OffsetX", "OffsetAutoCenter", "On", "Off"),
            ("OffsetY", "OffsetAutoCenter", "On", "Off"),
            ("Iris", "IrisAuto", True, False),
            ("Focus", "FocusAuto", True, False),
            ("ExposureAutoUpperLimit", "ExposureAutoUpperLimitAuto", True, False),
            ("ToneMappingIntensity", "ToneMappingAuto", True, False),
            ("ToneMappingGlobalBrightness", "ToneMappingAuto", True, False),
        )
        with MyVideoCapture() as camera:
            for name, auto, current, off in cases:
                with self.subTest(name=name):
                    self.nodes[name] = self.gain
                    self._add_auto(auto, current)
                    self.properties.set_value.reset_mock()
                    self.assertEqual(camera.get_property_info(name)["auto"], current)
                    self.properties.set_value.assert_not_called()
                    camera.set_property(name, 1)
                    self.assertEqual(self.properties.set_value.call_args_list, [call(auto, off), call(name, 1)])

    def test_set_property_preserves_exposure_and_gain_errors_as_cause(self):
        with MyVideoCapture() as camera:
            for name, auto, value, prop in (
                ("ExposureTime", "ExposureAuto", 5000, self.exposure), ("Gain", "GainAuto", 6, self.gain),
            ):
                with self.subTest(name=name):
                    error = ic4.IC4Exception(ic4.ErrorCode.GenICamAccessDenied, name)
                    self.properties.set_value.reset_mock()
                    with patch.object(type(prop), "value", new=PropertyMock(side_effect=error), create=True):
                        with self.assertRaises(CameraError) as caught:
                            camera.set_property(name, value)
                    self.assertIs(caught.exception.__cause__, error)
                    self.assertEqual(self.properties.set_value.call_args_list, [
                        call(auto, "Off"), call(auto, "Continuous"),
                    ])

    def test_set_property_restores_shared_auto_mode_on_write_failure(self):
        self._add_auto("OffsetAutoCenter", "On")
        error = ic4.IC4Exception(ic4.ErrorCode.GenICamAccessDenied, "locked")
        self.properties.set_value.side_effect = [None, error, None]
        with MyVideoCapture() as camera:
            with self.assertRaises(CameraError):
                camera.set_property("OffsetX", 12)
            self.assertEqual(self.properties.set_value.call_args_list, [
                call("OffsetAutoCenter", "Off"), call("OffsetX", 12), call("OffsetAutoCenter", "On"),
            ])

    def test_auto_restore_failure_preserves_original_write_error(self):
        self._add_auto("OffsetAutoCenter", "On")
        error = ic4.IC4Exception(ic4.ErrorCode.GenICamAccessDenied, "write failed")
        self.properties.set_value.side_effect = [None, error, ic4.IC4Exception(ic4.ErrorCode.DeviceError, "restore")]
        with MyVideoCapture() as camera, self.assertLogs(MyVideoCapture.__module__, level="ERROR"):
            with self.assertRaises(CameraError) as caught:
                camera.set_property("OffsetX", 12)
            self.assertIs(caught.exception.__cause__, error)

    def test_set_property_leaves_commands_and_direct_auto_settings_alone(self):
        self.nodes["FocusAuto"] = Mock(spec=ic4.PropCommand)
        self.nodes["Focus"] = self.gain
        with MyVideoCapture() as camera:
            self.assertIsNone(camera.get_property_info("Focus")["auto"])
            camera.set_property("Focus", 10)
            camera.set_property("ExposureAuto", "Continuous")
            self.assertEqual(self.properties.set_value.call_args_list, [
                call("Focus", 10), call("ExposureAuto", "Continuous"),
            ])

    def test_mono12p_default_output_expands_luminance_to_bgr(self):
        self.properties.get_value_str.return_value = "Mono12p"
        self.grabber.stream_setup.side_effect = [
            ic4.IC4Exception(ic4.ErrorCode.ConversionNotSupported, "Mono12p"), None,
        ]
        camera = MyVideoCapture()
        raw = np.arange(6, dtype=np.uint8).reshape(2, 3, 1)
        self.new_sink.snap_single.return_value.numpy_wrap.return_value = raw
        ok, frame = camera.read()
        self.assertTrue(ok)
        np.testing.assert_array_equal(frame, raw.repeat(3, axis=2))
        self.assertTrue(frame.flags.c_contiguous)

    def test_output_choices_follow_input_without_stopping_capture(self):
        camera = MyVideoCapture()
        self.assertEqual(camera.list_available_output_formats(), ("BGR8", "Mono16", "Mono8"))
        self.properties.get_value_int.return_value = ic4.PixelFormat.BayerRG8.value
        self.transforms.return_value = [ic4.PixelFormat.BGR8, ic4.PixelFormat.BGRa8]
        self.assertEqual(camera.list_available_output_formats(), ("BGR8", "BGRa8", "BayerRG8"))
        with self.assertRaises(ValueError):
            camera.set_output_format("Mono16")
        self.grabber.stream_stop.assert_not_called()
        camera.set_output_format("BGRa8")
        rgba = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        self.new_sink.snap_single.return_value.numpy_copy.return_value = rgba
        np.testing.assert_array_equal(camera.read()[1], rgba)

    def test_failed_output_switch_restores_previous_stream(self):
        camera = MyVideoCapture()
        restored = Mock()
        self.snap_sink.side_effect = [self.new_sink, restored]
        self.grabber.stream_setup.side_effect = [
            ic4.IC4Exception(ic4.ErrorCode.ConversionNotSupported, "Mono16"), None,
        ]
        with self.assertRaises(CameraError):
            camera.set_output_format("Mono16")
        expected = np.zeros((2, 3, 3), dtype=np.uint8)
        restored.snap_single.return_value.numpy_copy.return_value = expected
        self.assertIs(camera.read()[1], expected)

    def test_unknown_pixel_format_uses_name_or_active_output(self):
        camera = MyVideoCapture()
        self.properties.get_value_int.return_value = 0x7FFFFFFE
        self.properties.get_value_str.return_value = "Mono12p"
        self.assertIn("Mono16", camera.list_available_output_formats())
        self.properties.get_value_str.return_value = "VendorFormat"
        self.assertEqual(camera.list_available_output_formats(), ("BGR8",))

    def test_output_restore_failure_preserves_original_error(self):
        camera = MyVideoCapture()
        error = ic4.IC4Exception(ic4.ErrorCode.ConversionNotSupported, "Mono16")
        self.snap_sink.side_effect = [self.new_sink, Mock()]
        self.grabber.stream_setup.side_effect = [error, ic4.IC4Exception(ic4.ErrorCode.DeviceInvalid, "restore")]
        with self.assertLogs(MyVideoCapture.__module__, level="ERROR"), self.assertRaises(CameraError) as caught:
            camera.set_output_format("Mono16")
        self.assertIs(caught.exception.__cause__, error)

    def test_load_config_resets_software_flip_only_after_success(self):
        camera = MyVideoCapture()
        camera._software_flip_axes = (0,)
        self.snap_sink.side_effect = [self.new_sink, Mock()]
        error = ic4.IC4Exception(ic4.ErrorCode.DeviceInvalid, "load")
        self.grabber.device_open_from_state_file.side_effect = [error, None]
        with TemporaryDirectory() as folder:
            config = Path(folder) / "camera.json"
            config.write_text("{}", encoding="utf8")
            with self.assertRaises(CameraConnectionError):
                camera.load_config(config)
            self.assertEqual(camera._software_flip_axes, (0,))
            camera.load_config(config)
            self.assertEqual(camera._software_flip_axes, ())

    def test_capture_config_uses_matching_device_and_only_camera_properties(self):
        self.device.serial = "001"
        self.device.model_name = "Model A"
        self.devices.return_value = [SimpleNamespace(unique_name="camera-b"), self.device]
        state = {"ExposureAuto": "Off", "ExposureTime": 5000, "Gain": 6.0, "ReverseX": True}
        entry = {"name": "camera-a", "state": state, "filter": [{"name": "Invert"}]}
        source = json.dumps({"devices": [entry], "settings": {}})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text(source, encoding="utf8")
            with MyVideoCapture(path) as camera:
                camera._software_flip_axes = (0,)
                camera.load_config(path)
                self.assertEqual(camera._software_flip_axes, ())
            self.assertEqual(path.read_text(encoding="utf8"), source)
            self.assertEqual(list(path.parent.iterdir()), [path])
        calls = self.grabber.device_open_from_state.call_args_list
        self.assertEqual(len(calls), 2)
        for args, _ in calls:
            self.assertEqual(json.loads(args[0]), {
                "device": {"unique_name": "camera-a", "serial": "001", "model_name": "Model A"},
                "driver_properties": {},
                "properties": state,
            })
        self.grabber.device_open_from_state_file.assert_not_called()
        self.properties.set_value.assert_not_called()

    def test_capture_rejects_multiple_cameras_on_open(self):
        entries = [{"name": name, "state": {}} for name in ("camera-a", "camera-b")]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text(json.dumps({"devices": entries}), encoding="utf8")
            with self.assertRaises(CameraConfigError):
                MyVideoCapture(path)
        self.grabber.device_open_from_state.assert_not_called()

    def test_invalid_capture_config_keeps_stream_running(self):
        entry = {"name": "camera-a", "state": {}}
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            for devices in ([], [entry, entry], [{"name": "camera-a"}], [{"name": "missing"}]):
                path.write_text(json.dumps({"devices": devices}), encoding="utf8")
                with self.subTest(devices=devices), self.assertRaises(CameraConfigError):
                    camera.load_config(path)
            self.grabber.stream_stop.assert_not_called()
            self.grabber.device_close.assert_not_called()

    def test_missing_camera_in_capture_config_is_a_connection_error(self):
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            path.write_text('{"devices": [{"name": "missing", "state": {}}]}', encoding="utf8")
            with self.assertRaisesRegex(CameraConnectionError, "missing"):
                camera.load_config(path)
            self.grabber.device_close.assert_not_called()
            with self.assertRaisesRegex(CameraConnectionError, "missing"):
                MyVideoCapture(path)
            self.grabber.device_open_from_state.assert_not_called()

    def test_ambiguous_connected_devices_are_not_a_config_error(self):
        self.devices.return_value = [self.device, self.device]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text('{"devices": [{"name": "camera-a", "state": {}}]}', encoding="utf8")
            with self.assertRaises(CameraError) as caught:
                MyVideoCapture(path)
            self.assertNotIsInstance(caught.exception, CameraConfigError)
            self.grabber.device_open.assert_not_called()

    def test_missing_camera_in_saved_config_preserves_sdk_error(self):
        error = ic4.IC4Exception(ic4.ErrorCode.DeviceNotFound, "camera-b missing")
        self.grabber.device_open_from_state.side_effect = error
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text('{"ic4_state": "YQ==", "flip": [false, false]}', encoding="utf8")
            with self.assertRaises(CameraConnectionError) as caught:
                MyVideoCapture(path)
            self.assertIs(caught.exception.__cause__, error)

    def test_config_errors_at_both_entry_points(self):
        camera = MyVideoCapture()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for open_config in (MyVideoCapture, camera.load_config):
                with self.assertRaises(FileNotFoundError):
                    open_config(path)
                denied = PermissionError("access denied")
                with patch.object(Path, "read_bytes", side_effect=denied), self.assertRaises(CameraConfigError) as caught:
                    open_config(path)
                self.assertIs(caught.exception.__cause__, denied)
                self.assertIn(str(path), str(caught.exception))
                path.write_text("{", encoding="utf8")
                with self.assertRaises(CameraError) as caught:
                    open_config(path)
                self.assertIsInstance(caught.exception, CameraConfigError)
                self.assertIsInstance(caught.exception.__cause__, json.JSONDecodeError)
                path.write_text('{"serial":"camera-b"}', encoding="utf8")
                self.grabber.device_open_from_state_file.side_effect = ic4.IC4Exception(
                    ic4.ErrorCode.DeviceInvalid, "camera-b missing"
                )
                with self.assertRaises(CameraConnectionError) as caught:
                    open_config(path)
                self.assertEqual(str(caught.exception), "camera-b missing")
                self.assertIs(caught.exception.__cause__, self.grabber.device_open_from_state_file.side_effect)
                path.unlink()

    def test_invalid_saved_state_keeps_stream_running(self):
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            for encoded in (None, 42, "", "not-base64!"):
                path.write_text(json.dumps({"ic4_state": encoded, "flip": [False, False]}), encoding="utf8")
                with self.subTest(encoded=encoded), self.assertRaises(CameraConfigError):
                    camera.load_config(path)
            self.grabber.device_close.assert_not_called()
            self.grabber.device_open_from_state.assert_not_called()

    def test_sdk_config_read_errors_preserve_the_cause_without_opening_another_camera(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text("{}", encoding="utf8")
            for code, expected in (
                (ic4.ErrorCode.FilePathNotFound, FileNotFoundError),
                (ic4.ErrorCode.FileAccessDenied, CameraConfigError),
                (ic4.ErrorCode.FileFailedToReadData, CameraConfigError),
                (ic4.ErrorCode.ParseError, CameraConfigError),
            ):
                error = ic4.IC4Exception(code, "failed to read state")
                self.grabber.device_open_from_state_file.side_effect = error
                with self.subTest(code=code), self.assertRaises(expected) as caught:
                    MyVideoCapture(path)
                self.assertIs(caught.exception.__cause__, error)
                if expected is FileNotFoundError:
                    self.assertEqual(caught.exception.filename, str(path))
                else:
                    self.assertIn(str(path), str(caught.exception))
            self.devices.assert_not_called()
            self.grabber.device_open.assert_not_called()

    def test_sdk_parse_error_restores_previous_stream_on_reload(self):
        error = ic4.IC4Exception(ic4.ErrorCode.ParseError, "invalid state")
        previous = bytearray(b"previous")
        self.grabber.device_save_state.return_value = previous
        self.grabber.device_open_from_state.side_effect = [error, None]
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            path.write_text('{"ic4_state": "YQ==", "flip": [false, false]}', encoding="utf8")
            with self.assertRaises(CameraConfigError) as caught:
                camera.load_config(path)
            self.assertIs(caught.exception.__cause__, error)
            self.assertEqual(self.grabber.device_open_from_state.call_args_list, [call(bytearray(b"a")), call(previous)])
            self.assertTrue(camera.read(1)[0])
            self.new_sink.snap_single.assert_called_once_with(1)

    def test_config_application_and_stream_errors_are_not_read_errors(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            path.write_text("{}", encoding="utf8")
            for operation, code in (
                ("device_open_from_state_file", ic4.ErrorCode.Incomplete),
                ("device_open_from_state_file", ic4.ErrorCode.InvalidParamVal),
                ("stream_setup", ic4.ErrorCode.ParseError),
            ):
                error = ic4.IC4Exception(code, "failed to apply settings")
                with self.subTest(code=code), patch.object(self.grabber, operation, side_effect=error):
                    with self.assertRaises(CameraError) as caught:
                        MyVideoCapture(path)
                    self.assertIs(type(caught.exception), CameraError)
                    self.assertIs(caught.exception.__cause__, error)
            self.grabber.device_open.assert_not_called()

    def test_failed_rollback_after_parse_error_is_not_a_config_error(self):
        parse_error = ic4.IC4Exception(ic4.ErrorCode.ParseError, "invalid state")
        restore_error = ic4.IC4Exception(ic4.ErrorCode.Incomplete, "restore failed")
        self.grabber.device_open_from_state_file.side_effect = parse_error
        self.grabber.device_open_from_state.side_effect = restore_error
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            path.write_text("{}", encoding="utf8")
            with self.assertRaises(CameraError) as caught:
                camera.load_config(path)
            self.assertIs(type(caught.exception), CameraError)
            self.assertIs(caught.exception.__cause__, restore_error)
            self.assertIs(restore_error.__context__.__cause__, parse_error)

    def test_save_and_load_preserve_centering_and_manual_offsets(self):
        state = {
            "device": {"unique_name": "camera-a"}, "driver_properties": {"LinkCommandTimeout": 1000},
            "properties": {"Width": 3200, "Height": 2400},
        }
        self.grabber.device_save_state.return_value = bytearray(json.dumps(state), "utf-8")
        self.properties.get_value_bool.return_value = False
        self.nodes["OffsetX"] = Mock(spec=ic4.PropInteger, is_available=True, is_readonly=False, value=80)
        self.nodes["OffsetY"] = Mock(spec=ic4.PropInteger, is_available=True, is_readonly=False, value=40)
        self.snap_sink.side_effect = lambda **kwargs: Mock()
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            for mode, manual in (("On", {}), ("Off", {"OffsetX": 80, "OffsetY": 40})):
                with self.subTest(mode=mode):
                    self._add_auto("OffsetAutoCenter", mode)
                    camera.save_config(config_file_path=path)
                    config = json.loads(path.read_bytes())
                    self.assertEqual(set(config), {"ic4_state", "flip"})
                    expected = {**state, "properties": {**state["properties"], "OffsetAutoCenter": mode, **manual}}
                    saved = base64.b64decode(config["ic4_state"])
                    self.assertEqual(json.loads(saved), expected)
                    camera.load_config(path)
                    self.grabber.device_open_from_state.assert_called_with(bytearray(saved))
            self.properties.set_value.assert_not_called()

    def test_save_preserves_unmodified_ic4_state_without_auto_center(self):
        original = bytearray(b'{"properties":{"Width":3200,"OffsetX":16}}')
        self.grabber.device_save_state.return_value = original
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            camera.save_config(path)
            self.assertEqual(base64.b64decode(json.loads(path.read_bytes())["ic4_state"]), original)

    def test_reconnect_and_rollback_save_the_same_offsets(self):
        self._add_auto("OffsetAutoCenter", "Off")
        self.nodes["OffsetX"] = Mock(spec=ic4.PropInteger, is_available=True, is_readonly=False, value=0)
        self.nodes["OffsetY"] = Mock(spec=ic4.PropInteger, is_available=False)
        self.grabber.device_save_state.return_value = bytearray(b'{"properties":{}}')
        self.grabber.device_open_from_state_file.side_effect = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "load")
        with TemporaryDirectory() as folder, MyVideoCapture(auto_reconnect=True) as camera:
            path = Path(folder) / "invalid.json"
            path.write_text("{}", encoding="utf8")
            _, state = camera._reconnect_state
            self.assertEqual(json.loads(state)["properties"], {"OffsetAutoCenter": "Off", "OffsetX": 0})
            with self.assertRaises(CameraError):
                camera.load_config(path)
            self.grabber.device_open_from_state.assert_called_once_with(state)

    def test_failed_save_preserves_config_and_removes_partial_file(self):
        self.grabber.device_save_state.return_value = bytearray(b"state")
        with MyVideoCapture() as camera, TemporaryDirectory() as folder:
            path = Path(folder) / "camera.json"
            camera.save_config(path)
            original = path.read_bytes()

            def fail_write(config, stream, **kwargs):
                stream.write("{")
                raise OSError("write failed")

            with patch.object(json, "dump", side_effect=fail_write), self.assertRaises(OSError):
                camera.save_config(path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_flip_config_restores_software_axes(self):
        self.properties.get_value_bool.side_effect = ic4.IC4Exception(
            ic4.ErrorCode.GenICamFeatureNotFound, "reverse"
        )
        self.grabber.device_save_state.return_value = bytearray(b"device state")
        self.snap_sink.side_effect = lambda **kwargs: Mock()
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            for horizontal, vertical, axes in (
                (True, True, (0, 1)), (True, False, (1,)), (False, True, (0,)), (False, False, ()),
            ):
                with self.subTest(horizontal=horizontal, vertical=vertical):
                    camera.set_flip(horizontal=horizontal, vertical=vertical)
                    camera.save_config(path)
                    config = json.loads(path.read_bytes())
                    self.assertEqual(config["flip"], [horizontal, vertical])
                    with MyVideoCapture(path) as other:
                        self.assertEqual(other._software_flip_axes, axes)
                        other.set_flip(horizontal=not horizontal, vertical=not vertical)
                        other.load_config(path)
                        self.assertEqual(other._software_flip_axes, axes)

    def test_invalid_flip_config_keeps_stream_running(self):
        with TemporaryDirectory() as folder, MyVideoCapture() as camera:
            path = Path(folder) / "camera.json"
            for settings in ({"rotation": 180}, {"flip": True}, {"flip": [False]}, {"flip": [0, 1]}):
                path.write_text(json.dumps({"ic4_state": "YQ==", **settings}), encoding="utf8")
                with self.subTest(settings=settings), self.assertRaises(CameraConfigError):
                    camera.load_config(path)
            self.grabber.stream_stop.assert_not_called()
            self.grabber.device_close.assert_not_called()

    def test_nonblocking_dialog_start_failure_keeps_cause_and_clears_dialog_state(self):
        error = RuntimeError("thread start failed")
        with MyVideoCapture() as camera, patch("my_video_capture.my_video_capture.Thread") as thread:
            thread.return_value.start.side_effect = error
            with self.assertRaises(CameraError) as caught:
                camera.show_property_dialog(blocking=False)
            self.assertIs(caught.exception.__cause__, error)
            self.assertFalse(camera._dialog_open)

    def test_nonblocking_dialog_keeps_reading_and_remembers_changes(self):
        entered, dismissed, saved = Event(), Event(), Event()
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)
        self.grabber.device_save_state.side_effect = lambda: saved.set() or bytearray(b"adjusted")

        def show(*args, **kwargs):
            entered.set()
            dismissed.wait(2)

        with patch.object(ic4, "Dialogs", create=True) as dialogs, patch.object(ic4, "PropertyDialogFlags", create=True):
            dialogs.grabber_device_properties.side_effect = show
            try:
                camera.show_property_dialog(blocking=False)
                self.assertTrue(entered.wait(1))
                self.assertTrue(camera.read(1)[0])
                with self.assertRaises(CameraStateError):
                    camera.set_property("Gain", 1)
                with self.assertRaises(CameraStateError):
                    camera.show_property_dialog()
                with self.assertRaises(CameraStateError):
                    camera.load_config("camera.json")
            finally:
                dismissed.set()
            self.assertTrue(saved.wait(1))

    def test_get_property_info_reports_units(self):
        self.gain.unit = "dB"
        self.nodes["Gamma"].unit = ""
        with MyVideoCapture() as camera:
            self.assertEqual(camera.get_property_info("ExposureTime")["unit"], "µs")
            self.assertEqual(camera.get_property_info("Gain")["unit"], "dB")
            self.assertIsNone(camera.get_property_info("Gamma")["unit"])
            self.assertIsNone(camera.get_property_info("TriggerMode")["unit"])

    def test_get_property_info_normalizes_microseconds_without_rescaling(self):
        delay = Mock(spec=ic4.PropFloat, value=3.1, minimum=0, maximum=1000,
                     increment_mode=ic4.PropertyIncrementMode.INCREMENT, increment=0.1,
                     is_readonly=False, is_locked=False)
        self.nodes["TriggerDelay"] = delay
        with MyVideoCapture() as camera:
            for unit in ("us", "\u03bcs", "µs"):
                with self.subTest(unit=unit):
                    delay.unit = unit
                    info = camera.get_property_info("TriggerDelay")
                    self.assertEqual(info["unit"], "µs")
                    self.assertEqual((info["value"], info["minimum"], info["maximum"], info["increment"]),
                                     (3.1, 0, 1000, 0.1))

    def test_get_property_info_uses_legacy_exposure_and_integer_gain(self):
        missing = ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, "missing")
        mismatch = ic4.IC4Exception(ic4.ErrorCode.GenICamTypeMismatch, "integer")
        self.exposure.minimum = 0.001
        self.exposure.maximum = 0.2
        self.exposure.increment_mode = ic4.PropertyIncrementMode.INCREMENT
        self.exposure.increment = 0.0001
        self.exposure.value = 0.005
        self.exposure.is_locked = True
        self.properties.find_float.side_effect = [missing, self.exposure, mismatch]
        del self.nodes["ExposureAuto"], self.nodes["GainAuto"]
        self._add_auto("Exposure_Auto", True)
        self._add_auto("Gain_Auto", True)
        self.properties.find_integer.return_value = Mock(
            spec=ic4.PropInteger, value=2, minimum=0, maximum=4, increment=1, unit="dB",
            increment_mode=ic4.PropertyIncrementMode.INCREMENT, is_readonly=True, is_locked=False,
        )
        with MyVideoCapture() as camera:
            self.assertEqual(
                camera.get_property_info("ExposureTime"),
                dict(type="float", value=5000, unit="µs", minimum=1000, maximum=200000, increment=100,
                     auto=True, read_only=True, choices=None),
            )
            self.assertEqual(
                camera.get_property_info("Gain"),
                dict(type="int", value=2, unit="dB", minimum=0, maximum=4, increment=1,
                     auto=True, read_only=True, choices=None),
            )
            self.properties.set_value.assert_not_called()

    def test_get_property_info_distinguishes_missing_auto_from_other_properties(self):
        del self.nodes["GainAuto"]
        self.nodes["Gamma"] = Mock(
            spec=ic4.PropFloat, value=1.2, minimum=0.0, maximum=2.0,
            increment_mode=ic4.PropertyIncrementMode.NONE, is_readonly=False, is_locked=False,
        )
        with MyVideoCapture() as camera:
            gain = camera.get_property_info("Gain")
            self.assertIsNone(gain["auto"])
            self.assertIsNone(gain["increment"])
            self.assertEqual(gain["value"], 1.0)
            gamma = camera.get_property_info("Gamma")
            self.assertNotIn("auto", gamma)
            self.assertEqual(gamma["value"], 1.2)

    def test_unexpected_read_error_keeps_message_and_cause(self):
        error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "画像を取得できません。")
        self.original_sink.snap_single.side_effect = error
        with MyVideoCapture() as camera:
            with self.assertRaises(CameraError) as caught:
                camera.read(timeout_ms=50)
        self.assertEqual(str(caught.exception), "画像を取得できません。")
        self.assertIs(caught.exception.__cause__, error)

    def test_unknown_property_raises_camera_error(self):
        with MyVideoCapture() as camera, self.assertRaises(CameraError):
            camera.get_property_info("UnknownProperty")

    def test_image_size_failure_raises_camera_error(self):
        error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "画像サイズを取得できません。")
        with MyVideoCapture() as camera, patch.object(
            type(self.original_sink), "output_image_type", new=PropertyMock(side_effect=error), create=True
        ):
            for name in ("width", "height"):
                with self.subTest(name=name), self.assertRaises(CameraError):
                    getattr(camera, name)

    def test_timeout_does_not_indicate_camera_loss(self):
        camera = MyVideoCapture()
        self.original_sink.snap_single.side_effect = ic4.IC4Exception(ic4.ErrorCode.Timeout, "timeout")

        self.assertEqual(camera.read(timeout_ms=50), (False, None))
        self.assertTrue(camera.is_connected)

    def test_disconnect_ends_an_indefinite_read(self):
        def timeout_after_disconnect(_timeout):
            self.assertTrue(self.grabber.is_device_valid, "切断後に再度フレームを待機しました。")
            self.grabber.is_device_valid = False
            raise ic4.IC4Exception(ic4.ErrorCode.Timeout, "timeout")

        camera = MyVideoCapture()
        self.original_sink.snap_single.side_effect = timeout_after_disconnect

        self.assertEqual(camera.read(), (False, None))
        self.assertFalse(camera.is_connected)
        self.assertEqual(camera.read(), (False, None))
        self.original_sink.snap_single.assert_called_once()

    def test_disconnect_callback_can_release_camera_without_reading_frames(self):
        def on_disconnect():
            callback_threads.append(get_ident())
            camera.release()
            notified.set()

        notified = Event()
        callback_threads = []
        camera = MyVideoCapture(on_disconnect=on_disconnect)
        (callback,) = self.grabber.event_add_device_lost.call_args.args

        self.grabber.is_device_valid = False
        callback(self.grabber)

        self.assertTrue(notified.wait(timeout=2))
        self.assertEqual(len(callback_threads), 1)
        self.assertNotEqual(callback_threads[0], get_ident())
        self.original_sink.snap_single.assert_not_called()
        self.grabber.event_remove_device_lost.assert_called_once_with(self.grabber.event_add_device_lost.return_value)
        self.grabber.device_close.assert_called_once()

    def test_normal_release_unregisters_callback_and_reopening_registers_again(self):
        on_disconnect = Mock()
        initial_token, replacement_token = object(), object()
        self.grabber.event_add_device_lost.side_effect = [initial_token, replacement_token]
        camera = MyVideoCapture(on_disconnect=on_disconnect)

        camera.release()
        self.grabber.is_device_open = False
        self.grabber.is_device_valid = False
        with TemporaryDirectory() as directory:
            config = Path(directory) / "camera.json"
            config.write_text("{}", encoding="utf-8")
            camera.load_config(config)
        self.grabber.is_device_open = True
        self.grabber.is_device_valid = True
        self.properties.all = []
        self.assertEqual(camera.list_available_properties(), [])
        camera.release()

        self.assertEqual(self.grabber.event_add_device_lost.call_count, 2)
        self.assertEqual(self.grabber.event_remove_device_lost.call_args_list, [call(initial_token), call(replacement_token)])
        on_disconnect.assert_not_called()

    @patch("my_video_capture.my_video_capture.Thread")
    def test_reconnect_thread_start_failure_preserves_cause_and_allows_retry(self, thread):
        error = RuntimeError("thread start failed")
        thread.return_value.start.side_effect = [error, None, error, None]
        with self.assertRaises(CameraError) as caught:
            MyVideoCapture(auto_reconnect=True)
        self.assertIs(caught.exception.__cause__, error)
        self.grabber.event_remove_device_lost.assert_called_once_with(self.grabber.event_add_device_lost.return_value)

        with TemporaryDirectory() as folder, MyVideoCapture(auto_reconnect=True) as camera:
            camera.release()
            self.grabber.is_device_valid = False
            path = Path(folder) / "camera.json"
            path.write_text("{}", encoding="utf8")
            with self.assertRaises(CameraError) as caught:
                camera.load_config(path)
            self.assertIs(caught.exception.__cause__, error)
            with self.assertRaises(CameraStateError):
                camera.list_available_properties()
            camera.load_config(path)
            self.assertEqual(thread.return_value.start.call_count, 4)
        self.assertEqual(self.grabber.event_remove_device_lost.call_count, 4)

    def test_start_failure_unregisters_disconnect_callback(self):
        self.grabber.stream_setup.side_effect = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "start failed")
        self.grabber.device_close.side_effect = lambda: setattr(self.grabber, "is_device_open", False)

        with self.assertRaises(CameraError):
            MyVideoCapture(on_disconnect=Mock())

        self.grabber.event_remove_device_lost.assert_called_once_with(self.grabber.event_add_device_lost.return_value)
        self.grabber.device_close.assert_called_once()

    def test_exposure_time_uses_microseconds_on_the_running_stream(self):
        camera = MyVideoCapture()
        camera.set_property("ExposureTime", 5000.5)

        self.properties.set_value.assert_called_once_with(ic4.PropId.EXPOSURE_AUTO, "Off")
        self.assertEqual(self.exposure.value, 5000.5)
        self.exposure.increment_mode = ic4.PropertyIncrementMode.INCREMENT
        self.exposure.increment = 0.5
        self.nodes["ExposureAuto"].value = "Off"
        info = camera.get_property_info("ExposureTime")
        self.assertEqual(
            (info["value"], info["minimum"], info["maximum"], info["increment"]), (5000.5, 20, 10000, 0.5)
        )
        self.assertEqual(info["auto"], "Off")
        self.assertFalse(info["read_only"])
        self.grabber.stream_stop.assert_not_called()
        self.grabber.stream_setup.assert_called_once_with(self.original_sink)

    def test_exposure_uses_legacy_boolean_auto_mode_and_writes_seconds(self):
        def find_exposure(name):
            if name == ic4.PropId.EXPOSURE_TIME:
                raise ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, name)
            self.assertEqual(name, "Exposure")
            return legacy_exposure

        legacy_exposure = Mock(
            spec=ic4.PropFloat, minimum=0.001, maximum=0.2, value=0.002,
            increment_mode=ic4.PropertyIncrementMode.INCREMENT, increment=0.0001,
        )
        self.properties.find_float.side_effect = find_exposure
        del self.nodes["ExposureAuto"]
        self._add_auto("Exposure_Auto", True)
        camera = MyVideoCapture()

        camera.set_property("ExposureTime", 5000)

        self.properties.find.assert_called_with("Exposure_Auto")
        self.properties.set_value.assert_called_once_with("Exposure_Auto", False)
        self.assertAlmostEqual(legacy_exposure.value, 0.005)
        self.assertEqual(self.gain.value, 1.0)

        with self.assertRaisesRegex(ValueError, "1000～200000 µs"):
            camera.set_property("ExposureTime", 500)
        self.assertAlmostEqual(legacy_exposure.value, 0.005)

    def test_exposure_uses_legacy_auto_mode_with_standard_time_node(self):
        del self.nodes["ExposureAuto"]
        self._add_auto("Exposure_Auto", True)
        camera = MyVideoCapture()

        camera.set_property("ExposureTime", 5000)

        self.properties.set_value.assert_called_once_with("Exposure_Auto", False)
        self.properties.find_float.assert_called_once_with(ic4.PropId.EXPOSURE_TIME)
        self.assertEqual(self.exposure.value, 5000.0)

    def test_flip_updates_only_requested_axis_and_restarts_stream(self):
        camera = MyVideoCapture()
        self.properties.get_value_bool.return_value = True
        camera.set_flip(vertical=False)
        self.properties.get_value_bool.assert_called_once_with(ic4.PropId.REVERSE_Y)
        self.properties.set_value.assert_called_once_with(ic4.PropId.REVERSE_Y, False)
        self.grabber.stream_stop.assert_called_once()
        self.grabber.stream_setup.assert_called_with(self.new_sink)

    def test_flip_combines_hardware_horizontal_and_software_vertical(self):
        camera = MyVideoCapture()
        missing = ic4.IC4Exception(ic4.ErrorCode.GenICamFeatureNotFound, "ReverseY")
        self.properties.get_value_bool.side_effect = [False, missing]
        camera.set_flip(horizontal=True, vertical=True)
        self.properties.set_value.assert_called_once_with(ic4.PropId.REVERSE_X, True)
        raw = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        self.new_sink.snap_single.return_value.numpy_wrap.return_value = raw
        ok, frame = camera.read(timeout_ms=100)
        self.assertTrue(ok)
        np.testing.assert_array_equal(frame, raw[::-1])
        self.assertTrue(frame.flags.c_contiguous)
        self.assertFalse(np.shares_memory(frame, raw))

    def test_flip_restores_first_axis_when_second_write_fails(self):
        camera = MyVideoCapture()
        self.properties.get_value_bool.return_value = False
        error = ic4.IC4Exception(ic4.ErrorCode.GenICamDeviceError, "ReverseY")
        self.properties.set_value.side_effect = [None, error, None]
        with self.assertRaises(CameraError):
            camera.set_flip(horizontal=True, vertical=True)
        self.assertEqual(self.properties.set_value.call_args_list, [
            call(ic4.PropId.REVERSE_X, True), call(ic4.PropId.REVERSE_Y, True),
            call(ic4.PropId.REVERSE_X, False),
        ])
        self.grabber.stream_setup.assert_called_with(self.new_sink)

    def test_flip_preserves_write_error_when_rollback_fails(self):
        camera = MyVideoCapture()
        self.properties.get_value_bool.return_value = False
        write_error = ic4.IC4Exception(ic4.ErrorCode.GenICamDeviceError, "ReverseY")
        rollback_error = ic4.IC4Exception(ic4.ErrorCode.GenICamNotImplemented, "ReverseX")
        self.properties.set_value.side_effect = [None, write_error, rollback_error]
        with self.assertLogs(MyVideoCapture.__module__, level="ERROR") as logs:
            with self.assertRaises(CameraError) as raised:
                camera.set_flip(horizontal=True, vertical=True)
        self.assertIs(raised.exception.__cause__, write_error)
        self.assertIs(logs.records[0].exc_info[1], rollback_error)
        self.grabber.stream_setup.assert_called_with(self.new_sink)

    def test_gain_and_exposure_can_be_changed_independently(self):
        camera = MyVideoCapture()
        self.properties.find.reset_mock()
        camera.set_property("Gain", 6.0)

        self.assertEqual(self.gain.value, 6.0)
        self.assertEqual(self.exposure.value, 100.0)
        self.properties.find.assert_called_once_with(ic4.PropId.GAIN_AUTO)
        self.properties.set_value.assert_called_once_with(ic4.PropId.GAIN_AUTO, "Off")

        camera.set_property("ExposureTime", 5000)

        self.assertEqual(self.gain.value, 6.0)
        self.assertEqual(self.exposure.value, 5000.0)
        self.assertEqual(
            self.properties.set_value.call_args_list,
            [call(ic4.PropId.GAIN_AUTO, "Off"), call(ic4.PropId.EXPOSURE_AUTO, "Off")],
        )
        self.grabber.stream_stop.assert_not_called()
        self.grabber.stream_setup.assert_called_once_with(self.original_sink)

    def test_gain_can_be_applied_before_restarting_the_stream(self):
        def stop_stream():
            self.assertEqual(self.gain.value, 1.0)

        def start_stream(sink):
            self.grabber.stream_stop.assert_called_once()
            self.assertEqual(self.gain.value, 6.0)
            self.assertEqual(self.exposure.value, 100.0)
            self.assertIs(sink, self.new_sink)

        camera = MyVideoCapture()
        self.grabber.stream_stop.side_effect = stop_stream
        self.grabber.stream_setup.side_effect = start_stream
        camera.set_property("Gain", 6.0, restart_stream=True)

        self.properties.set_value.assert_called_once_with(ic4.PropId.GAIN_AUTO, "Off")
        self.assertEqual(self.grabber.stream_setup.call_args_list, [call(self.original_sink), call(self.new_sink)])

    def test_out_of_range_gain_leaves_auto_mode_untouched(self):
        camera = MyVideoCapture()
        self.nodes["GainAuto"].value = "Once"

        with self.assertRaisesRegex(ValueError, "ゲインは 0～24"):
            camera.set_property("Gain", 30.0)

        self.assertEqual(self.gain.value, 1.0)
        self.properties.set_value.assert_not_called()

    def test_gain_disables_the_legacy_boolean_auto_mode(self):
        del self.nodes["GainAuto"]
        self._add_auto("Gain_Auto", True)
        camera = MyVideoCapture()

        camera.set_property("Gain", 6.0)

        self.properties.find.assert_called_with("Gain_Auto")
        self.properties.set_value.assert_called_once_with("Gain_Auto", False)
        self.assertEqual(self.gain.value, 6.0)
        self.assertEqual(self.exposure.value, 100.0)

    def test_gain_uses_integer_node_after_float_type_mismatch(self):
        integer_gain = Mock(spec=ic4.PropInteger, minimum=0, maximum=24, value=1)
        self.properties.find_float.side_effect = ic4.IC4Exception(ic4.ErrorCode.GenICamTypeMismatch, "Gain")
        self.properties.find_integer.return_value = integer_gain
        camera = MyVideoCapture()

        camera.set_property("Gain", 6.0)

        self.properties.find_integer.assert_called_once_with(ic4.PropId.GAIN)
        self.assertIs(type(integer_gain.value), int)
        self.assertEqual(integer_gain.value, 6)
        self.assertEqual(self.exposure.value, 100.0)

    def test_fractional_gain_is_rejected_for_integer_node(self):
        integer_gain = Mock(spec=ic4.PropInteger, minimum=0, maximum=24, value=1)
        self.properties.find_float.side_effect = ic4.IC4Exception(ic4.ErrorCode.GenICamTypeMismatch, "Gain")
        self.properties.find_integer.return_value = integer_gain
        camera = MyVideoCapture()

        with self.assertRaisesRegex(ValueError, "ゲインは整数"):
            camera.set_property("Gain", 6.5)

        self.assertEqual(integer_gain.value, 1)
        self.properties.set_value.assert_not_called()

    def test_gain_without_auto_features_leaves_auto_properties_alone(self):
        del self.nodes["GainAuto"]
        camera = MyVideoCapture()

        camera.set_property("Gain", 6.0)

        self.properties.set_value.assert_not_called()
        self.assertEqual(self.gain.value, 6.0)

    def test_restart_stream_keeps_device_open_and_reads_from_new_sink(self):
        with MyVideoCapture() as camera:
            self.grabber.reset_mock()
            camera.restart_stream()
            self.grabber.stream_stop.assert_called_once_with()
            self.grabber.stream_setup.assert_called_once_with(self.new_sink)
            self.grabber.device_open.assert_not_called()
            self.grabber.device_close.assert_not_called()
            self.assertTrue(camera.read(timeout_ms=100)[0])
            self.new_sink.snap_single.assert_called_once_with(100)

    def test_exposure_restart_discards_frames_from_original_stream(self):
        def stop_stream():
            self.assertEqual(self.exposure.value, 100.0)
            self.properties.set_value.assert_not_called()

        def start_stream(sink):
            self.grabber.stream_stop.assert_called_once()
            self.properties.set_value.assert_called_once_with(ic4.PropId.EXPOSURE_AUTO, "Off")
            self.assertEqual(self.exposure.value, 5000.0)
            self.assertIs(sink, self.new_sink)

        def complete_previous_read(_timeout):
            camera.set_property("ExposureTime", 5000, restart_stream=True)
            return previous_buffer

        camera = MyVideoCapture(on_disconnect=Mock())
        self.addCleanup(camera.release)
        previous_buffer = Mock(spec=ic4.ImageBuffer)
        next_frame = object()
        self.new_sink.snap_single.return_value.numpy_copy.return_value = next_frame
        self.grabber.stream_stop.side_effect = stop_stream
        self.grabber.stream_setup.side_effect = start_stream
        self.original_sink.snap_single.side_effect = complete_previous_read

        self.assertEqual(camera.read(timeout_ms=50), (False, None))
        previous_buffer.release.assert_called_once()
        self.assertEqual(camera.read(timeout_ms=50), (True, next_frame))
        self.original_sink.snap_single.assert_called_once()
        self.grabber.event_add_device_lost.assert_called_once()
        self.grabber.event_remove_device_lost.assert_not_called()

    def test_invalid_exposure_restarts_stream_without_changing_auto_mode(self):
        camera = MyVideoCapture()
        with self.assertRaisesRegex(ValueError, "20～10000 µs"):
            camera.set_property("ExposureTime", 20000, restart_stream=True)

        self.grabber.stream_stop.assert_called_once()
        self.properties.set_value.assert_not_called()
        self.assertEqual(self.exposure.value, 100.0)
        self.assertEqual(self.grabber.stream_setup.call_args_list, [call(self.original_sink), call(self.new_sink)])

    def test_failed_restart_preserves_validation_errors(self):
        self.snap_sink.side_effect = [self.original_sink, Mock(), self.new_sink]
        restart_error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "restart failed")
        with MyVideoCapture() as camera:
            self.grabber.stream_setup.side_effect = restart_error
            for value, expected in (("abc", TypeError), (-1, ValueError)):
                with self.subTest(value=value), self.assertLogs(MyVideoCapture.__module__, level="ERROR") as logs:
                    with self.assertRaisesRegex(expected, "Gamma"):
                        camera.set_property("Gamma", value, restart_stream=True)
                    self.assertIs(logs.records[0].exc_info[1], restart_error)
            self.properties.set_value.assert_not_called()
            self.assertEqual(camera.read(timeout_ms=0), (False, None))

    def test_failed_restart_preserves_write_error_and_wakes_auto_reconnect(self):
        write_error = ic4.IC4Exception(ic4.ErrorCode.GenICamAccessDenied, "write failed")
        restart_error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "restart failed")
        previous = bytearray(b"previous")
        self.grabber.device_save_state.return_value = previous
        self.snap_sink.side_effect = [self.original_sink, Mock(), self.new_sink]
        frame = object()
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        with MyVideoCapture(auto_reconnect=True) as camera:
            self.properties.set_value.side_effect = write_error
            self.grabber.stream_setup.side_effect = [restart_error, None]
            with self.assertLogs(MyVideoCapture.__module__, level="ERROR") as logs:
                with self.assertRaises(CameraError) as caught:
                    camera.set_property("Gamma", 1.2, restart_stream=True)
                self.assertIs(caught.exception.__cause__, write_error)
                self.assertIs(logs.records[0].exc_info[1], restart_error)
            self.assertEqual(camera.read(timeout_ms=2000), (True, frame))
            self.grabber.device_open_from_state.assert_called_once_with(previous)

    def test_failed_stream_restart_does_not_expose_original_stream(self):
        camera = MyVideoCapture()
        self.grabber.stream_setup.side_effect = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "restart failed")

        with self.assertRaises(CameraError):
            camera.set_property("ExposureTime", 5000, restart_stream=True)

        self.assertEqual(camera.read(timeout_ms=50), (False, None))
        self.assertEqual((camera.width, camera.height), (0, 0))
        self.original_sink.snap_single.assert_not_called()

    def test_failed_exposure_stream_restart_wakes_auto_reconnect(self):
        self._check_failed_restart(
            lambda camera: camera.set_property("ExposureTime", 5000, restart_stream=True), b"5000.0"
        )

    def test_failed_format_conversion_reconnects_with_last_working_state(self):
        previous = bytearray(b"Mono12p")
        self.grabber.device_save_state.return_value = previous
        self.snap_sink.side_effect = [self.original_sink, Mock(), Mock(), self.new_sink]
        frame = np.zeros((2, 3, 1), dtype=np.uint16)
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        error = ic4.IC4Exception(ic4.ErrorCode.ConversionNotSupported, "Mono16")
        with MyVideoCapture(auto_reconnect=True) as camera:
            camera.set_output_format("Mono16")
            self.grabber.device_save_state.reset_mock()
            self.grabber.device_save_state.return_value = bytearray(b"Mono8")
            # 変換候補に含まれていても実際のストリーム構築で拒否されることがある。
            self.grabber.stream_setup.side_effect = [error, None]
            with self.assertRaises(CameraError) as raised:
                camera.set_property("PixelFormat", "Mono8", restart_stream=True)
            self.assertIs(raised.exception.__cause__, error)
            ok, image = camera.read(timeout_ms=2000)
            self.assertTrue(ok)
            np.testing.assert_array_equal(image, frame[:, :, 0])
            self.grabber.device_save_state.assert_not_called()
            self.grabber.device_open_from_state.assert_called_once_with(previous)
            self.snap_sink.assert_called_with(accepted_pixel_formats=[ic4.PixelFormat.Mono16])

    def test_failed_restart_stream_wakes_auto_reconnect(self):
        self._check_failed_restart(lambda camera: camera.restart_stream(), b"100.0")

    def _check_failed_restart(self, restart, expected_state):
        def start_stream(sink):
            if sink is self.new_sink:
                self.assertTrue(self.grabber.is_device_valid)
                raise restart_error

        restart_error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "restart failed")
        reconnected_sink = Mock(spec=["snap_single"])
        frame = object()
        reconnected_sink.snap_single.return_value.numpy_copy.return_value = frame
        self.snap_sink.side_effect = [self.original_sink, self.new_sink, reconnected_sink]
        self.grabber.stream_setup.side_effect = start_stream
        self.grabber.device_save_state.side_effect = lambda: bytearray(str(self.exposure.value), "ascii")
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)

        with self.assertRaises(CameraError) as raised:
            restart(camera)
        self.assertIs(raised.exception.__cause__, restart_error)

        captured = []
        reader = Thread(target=lambda: captured.append(camera.read()), daemon=True)
        reader.start()
        try:
            reader.join(timeout=2)
            self.assertFalse(reader.is_alive(), "ストリームの再開失敗後に read() が待ち続けました。")
            self.assertEqual(captured, [(True, frame)])
            self.grabber.device_open_from_state.assert_called_once_with(bytearray(expected_state))
            self.original_sink.snap_single.assert_not_called()
        finally:
            camera.release()
            reader.join(timeout=2)

    def test_disconnect_during_exposure_change_wakes_auto_reconnect(self):
        def save_state():
            if self.grabber.device_save_state.call_count == 2:
                self.grabber.is_device_valid = False
            return bytearray(b"camera-state")

        self.grabber.device_save_state.side_effect = save_state
        self.grabber.device_open_from_state.side_effect = lambda _state: setattr(self.grabber, "is_device_valid", True)
        frame = object()
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)

        with self.assertRaises(CameraConnectionError):
            camera.set_property("ExposureTime", 5000, restart_stream=True)

        captured = []
        reader = Thread(target=lambda: captured.append(camera.read()), daemon=True)
        reader.start()
        try:
            reader.join(timeout=2)
            self.assertFalse(reader.is_alive(), "露光変更中の切断後に read() が待ち続けました。")
            self.assertEqual(captured, [(True, frame)])
            self.grabber.device_open_from_state.assert_called_once_with(bytearray(b"camera-state"))
        finally:
            camera.release()
            reader.join(timeout=2)

    def test_auto_reconnect_waits_for_original_camera_and_uses_latest_exposure_and_gain(self):
        def find_available_devices():
            if original_camera_returned.is_set():
                return [other_camera, self.device]
            waiting_for_target.set()
            return [other_camera]

        def restore_state(state):
            self.grabber.is_device_open = True
            self.grabber.is_device_valid = True
            self.exposure.value, self.gain.value = map(float, state.decode().split(","))

        original_camera_returned = Event()
        waiting_for_target = Event()
        stream_restarted = Event()
        other_camera = SimpleNamespace(unique_name="camera-b")
        reconnected_sink = SimpleNamespace(output_image_type=SimpleNamespace(width=640))
        self.snap_sink.side_effect = [self.original_sink, self.new_sink, reconnected_sink]
        self.grabber.device_save_state.side_effect = lambda: bytearray(
            f"{self.exposure.value},{self.gain.value}", "ascii"
        )
        self.grabber.device_open_from_state.side_effect = restore_state

        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)
        camera.set_property("ExposureTime", 3000)
        camera.set_property("ExposureTime", 5000, restart_stream=True)
        camera.set_property("Gain", 6.0)
        self.exposure.value = 100.0
        self.gain.value = 1.0

        self.grabber.stream_setup.side_effect = lambda _sink: stream_restarted.set()
        self.devices.side_effect = find_available_devices
        self.grabber.is_device_valid = False
        (notify,) = self.grabber.event_add_device_lost.call_args.args
        notify(self.grabber)

        self.assertTrue(waiting_for_target.wait(timeout=2))
        self.grabber.device_open_from_state.assert_not_called()
        original_camera_returned.set()

        self.assertTrue(stream_restarted.wait(timeout=3))
        # width はストリームの再開と同じロックを使う。
        self.assertEqual(camera.width, 640)
        self.assertEqual(self.exposure.value, 5000.0)
        self.assertEqual(self.gain.value, 6.0)
        self.grabber.device_open_from_state.assert_called_once_with(bytearray(b"5000.0,6.0"))
        self.grabber.stream_setup.assert_called_with(reconnected_sink)
        self.original_sink.snap_single.assert_not_called()

    def test_auto_reconnect_retries_an_incomplete_restore(self):
        def close_camera():
            self.grabber.is_device_open = False
            self.grabber.is_device_valid = False

        def restore_state(_state):
            self.grabber.is_device_open = True
            self.grabber.is_device_valid = True
            if self.grabber.device_open_from_state.call_count == 1:
                raise ic4.IC4Exception(ic4.ErrorCode.Incomplete, "restore failed")

        stream_restarted = Event()
        reconnect_notified = Event()
        state = bytearray(b"camera-state")
        self.grabber.device_save_state.return_value = state
        self.grabber.device_close.side_effect = close_camera
        self.grabber.device_open_from_state.side_effect = restore_state
        camera = MyVideoCapture(auto_reconnect=True, on_reconnect=reconnect_notified.set)
        self.addCleanup(camera.release)
        self.grabber.stream_setup.side_effect = lambda _sink: stream_restarted.set()
        self.grabber.is_device_valid = False

        (notify,) = self.grabber.event_add_device_lost.call_args.args
        notify(self.grabber)

        self.assertTrue(stream_restarted.wait(timeout=3))
        self.assertTrue(reconnect_notified.wait(timeout=2))
        self.assertEqual(self.grabber.device_open_from_state.call_args_list, [call(state), call(state)])
        self.assertEqual(self.grabber.device_close.call_count, 2)
        self.grabber.stream_setup.assert_called_with(self.new_sink)

    def test_failed_settings_load_and_rollback_wake_auto_reconnect(self):
        def close_camera():
            self.grabber.is_device_open = False
            self.grabber.is_device_valid = False

        def restore_state(_state):
            if self.grabber.device_open_from_state.call_count == 1:
                raise restore_error
            self.grabber.is_device_open = True
            self.grabber.is_device_valid = True

        load_error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "load failed")
        restore_error = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "rollback failed")
        self.grabber.device_open_from_state_file.side_effect = load_error
        self.grabber.device_open_from_state.side_effect = restore_state
        self.grabber.device_close.side_effect = close_camera
        frame = object()
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)

        with TemporaryDirectory() as directory:
            config = Path(directory) / "camera.json"
            config.write_text("{}", encoding="utf-8")
            with self.assertRaises(CameraError) as raised:
                camera.load_config(config)
        self.assertIs(raised.exception.__cause__, load_error)
        self.assertIs(load_error.__cause__, restore_error)

        captured = []
        reader = Thread(target=lambda: captured.append(camera.read()), daemon=True)
        reader.start()
        try:
            reader.join(timeout=2)
            self.assertFalse(reader.is_alive(), "設定復元の失敗後に read() が待ち続けました。")
            self.assertEqual(captured, [(True, frame)])
        finally:
            camera.release()
            reader.join(timeout=2)

    def test_property_dialog_failure_is_reported_as_camera_error(self):
        with MyVideoCapture() as camera, patch.object(ic4, "Dialogs", create=True) as dialogs, patch.object(
            ic4, "PropertyDialogFlags", create=True
        ):
            dialogs.grabber_device_properties.side_effect = ic4.IC4Exception(ic4.ErrorCode.DeviceError, "dialog")
            with self.assertRaises(CameraError):
                camera.show_property_dialog()
            self.assertFalse(camera._dialog_open)

    def test_property_dialog_rejects_disconnected_and_released_cameras(self):
        self.grabber.device_close.side_effect = lambda: setattr(self.grabber, "is_device_valid", False)
        with patch.object(ic4, "Dialogs", create=True) as dialogs, patch.object(
            ic4, "PropertyDialogFlags", create=True
        ):
            dialogs.grabber_device_properties.side_effect = ic4.IC4Exception(
                ic4.ErrorCode.DeviceInvalid, "device unavailable"
            )
            for released in (False, True):
                with self.subTest(released=released):
                    self.grabber.is_device_valid = True
                    camera = MyVideoCapture()
                    self.addCleanup(camera.release)
                    if released:
                        camera.release()
                    else:
                        self.grabber.is_device_valid = False

                    expected = CameraStateError if released else CameraConnectionError
                    message = "解放済み" if released else "カメラに接続されていません"
                    with self.assertRaisesRegex(expected, message):
                        camera.show_property_dialog()
                    self.assertFalse(camera._dialog_open)
            dialogs.grabber_device_properties.assert_not_called()

    def test_release_cancels_a_pending_reconnect(self):
        self.grabber.device_save_state.return_value = bytearray(b"camera-state")
        with patch("my_video_capture.my_video_capture.Thread") as thread:
            camera = MyVideoCapture(auto_reconnect=True)
            run_worker = thread.call_args.kwargs["target"]
            worker_args = thread.call_args.kwargs["args"]

        self.grabber.is_device_valid = False
        (notify,) = self.grabber.event_add_device_lost.call_args.args
        notify(self.grabber)
        camera.release()
        run_worker(*worker_args)

        self.grabber.device_open_from_state.assert_not_called()
        self.grabber.event_remove_device_lost.assert_called_once_with(self.grabber.event_add_device_lost.return_value)

    def test_auto_reconnect_remembers_loaded_and_dialog_settings(self):
        initial = bytearray(b"initial")
        loaded = bytearray(b"loaded")
        adjusted = bytearray(b"adjusted")
        self.grabber.device_save_state.side_effect = [initial, initial, loaded, adjusted]
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)

        with TemporaryDirectory() as directory:
            config = Path(directory) / "camera.json"
            config.write_text("{}", encoding="utf-8")
            camera.load_config(config)
        self.assertEqual(camera._reconnect_state, (self.device.unique_name, loaded))

        with patch.object(ic4, "Dialogs", create=True), patch.object(
            ic4, "PropertyDialogFlags", create=True
        ):
            camera.show_property_dialog()
        self.assertEqual(camera._reconnect_state, (self.device.unique_name, adjusted))

    def test_disconnected_read_waits_until_its_timeout(self):
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)
        self.grabber.is_device_valid = False

        with patch.object(camera._stream_changed, "wait", wraps=camera._stream_changed.wait) as wait:
            self.assertEqual(camera.read(timeout_ms=0), (False, None))
            wait.assert_not_called()
            started = monotonic()
            self.assertEqual(camera.read(timeout_ms=50), (False, None))

        self.assertGreaterEqual(monotonic() - started, 0.04)
        self.original_sink.snap_single.assert_not_called()

    def test_waiting_read_gets_first_frame_after_reconnection(self):
        def restore_state(_state):
            self.grabber.is_device_valid = True

        def snap_after_disconnect(_timeout):
            self.grabber.is_device_valid = False
            raise ic4.IC4Exception(ic4.ErrorCode.DeviceInvalid, "device lost")

        def wait_for_stream(timeout):
            waiting.set()
            return original_wait(timeout)

        waiting = Event()
        captured = []
        frame = object()
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        self.grabber.device_open_from_state.side_effect = restore_state
        self.original_sink.snap_single.side_effect = snap_after_disconnect
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)
        (notify,) = self.grabber.event_add_device_lost.call_args.args
        original_wait = camera._stream_changed.wait

        with patch.object(camera._stream_changed, "wait", side_effect=wait_for_stream):
            reader = Thread(target=lambda: captured.append(camera.read(timeout_ms=1000)), daemon=True)
            reader.start()
            self.assertTrue(waiting.wait(timeout=2))
            notify(self.grabber)
            reader.join(timeout=2)

        self.assertEqual(captured, [(True, frame)])

    def test_read_continues_when_reconnect_finishes_before_old_snap_returns(self):
        self._check_fast_reconnect(timeout_ms=-1, expected_wait=1000)

    def test_fast_reconnect_uses_only_remaining_read_timeout(self):
        self._check_fast_reconnect(timeout_ms=1000, expected_wait=250)

    def _check_fast_reconnect(self, timeout_ms, expected_wait):
        reconnected = Event()

        def abort_old_snap(_timeout):
            self.grabber.is_device_valid = False
            notify(self.grabber)
            self.assertTrue(reconnected.wait(timeout=2))
            clock.return_value += 0.75
            raise ic4.IC4Exception(ic4.ErrorCode.SnapAborted, "old stream stopped")

        self.original_sink.snap_single.side_effect = abort_old_snap
        self.grabber.device_open_from_state.side_effect = lambda _state: setattr(self.grabber, "is_device_valid", True)
        frame = object()
        self.new_sink.snap_single.return_value.numpy_copy.return_value = frame
        with MyVideoCapture(auto_reconnect=True, on_reconnect=reconnected.set) as camera:
            (notify,) = self.grabber.event_add_device_lost.call_args.args
            with patch("my_video_capture.my_video_capture.monotonic", return_value=1.0) as clock:
                self.assertEqual(camera.read(timeout_ms=timeout_ms), (True, frame))
            self.new_sink.snap_single.assert_called_once_with(expected_wait)

    def test_manual_restart_still_interrupts_read_with_auto_reconnect(self):
        def abort_old_snap(_timeout):
            camera.restart_stream()
            raise ic4.IC4Exception(ic4.ErrorCode.SnapAborted, "manual restart")

        self.original_sink.snap_single.side_effect = abort_old_snap
        with MyVideoCapture(auto_reconnect=True) as camera:
            self.assertEqual(camera.read(), (False, None))
            self.new_sink.snap_single.assert_not_called()

    def test_release_wakes_read_waiting_indefinitely(self):
        def wait_for_stream(timeout):
            waiting.set()
            return original_wait(timeout)

        waiting = Event()
        captured = []
        camera = MyVideoCapture(auto_reconnect=True)
        self.addCleanup(camera.release)
        self.grabber.is_device_valid = False
        original_wait = camera._stream_changed.wait

        with patch.object(camera._stream_changed, "wait", side_effect=wait_for_stream):
            reader = Thread(target=lambda: captured.append(camera.read()), daemon=True)
            reader.start()
            self.assertTrue(waiting.wait(timeout=2))
            camera.release()
            reader.join(timeout=2)

        self.assertEqual(captured, [(False, None)])

    def test_modal_dialog_keeps_reads_available_and_defers_reopening(self):
        def show_dialog(*_args, **_kwargs):
            shown.set()
            if not dismissed.wait(timeout=3):
                raise AssertionError("設定画面を別スレッドから閉じられませんでした。")

        def run_dialog():
            try:
                camera.show_property_dialog()
            except Exception as error:
                dialog_errors.append(error)

        shown = Event()
        dismissed = Event()
        reconnected = Event()
        dialog_errors = []
        camera = MyVideoCapture(auto_reconnect=True, on_reconnect=reconnected.set)
        self.addCleanup(camera.release)
        self.grabber.device_open_from_state.side_effect = lambda _state: setattr(self.grabber, "is_device_valid", True)
        self.original_sink.output_image_type.width = 640

        with patch.object(ic4, "Dialogs", create=True) as dialogs, patch.object(ic4, "PropertyDialogFlags", create=True):
            dialogs.grabber_device_properties.side_effect = show_dialog
            dialog = Thread(target=run_dialog, daemon=True)
            dialog.start()
            try:
                self.assertTrue(shown.wait(timeout=2))
                self.assertEqual(camera.width, 640)
                self.grabber.device_save_state.return_value = bytearray(b"state")
                with TemporaryDirectory() as folder:
                    config = Path(folder) / "camera.json"
                    camera.save_config(config)
                    self.assertIn("ic4_state", json.loads(config.read_bytes()))
                self.assertTrue(dialog.is_alive())
                self.grabber.is_device_valid = False
                (notify,) = self.grabber.event_add_device_lost.call_args.args
                notify(self.grabber)
                self.grabber.device_open_from_state.assert_not_called()
            finally:
                dismissed.set()
                dialog.join(timeout=2)

        self.assertFalse(dialog.is_alive())
        self.assertEqual(dialog_errors, [])
        self.assertEqual(self.grabber.device_save_state.call_count, 2)
        self.assertTrue(reconnected.wait(timeout=2))

    def test_context_manager_releases_camera_after_an_exception(self):
        self.grabber.device_close.side_effect = lambda: setattr(self.grabber, "is_device_open", False)
        with self.assertRaises(ValueError):
            with MyVideoCapture(auto_reconnect=True) as camera:
                self.assertTrue(camera.is_connected)
                raise ValueError("capture failed")

        self.grabber.device_close.assert_called_once()
        self.grabber.event_remove_device_lost.assert_called_once()

    def test_idle_reconnect_thread_does_not_keep_camera_alive(self):
        self.grabber.device_close.side_effect = lambda: setattr(self.grabber, "is_device_open", False)
        camera = MyVideoCapture(auto_reconnect=True)
        camera_ref = ref(camera)
        del camera
        collect()

        self.assertIsNone(camera_ref())
        self.grabber.device_close.assert_called_once()
        self.grabber.event_remove_device_lost.assert_called_once()
