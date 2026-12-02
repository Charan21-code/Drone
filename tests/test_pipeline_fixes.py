import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.camera.threaded_capture import ThreadedCamera
from src.core.types import Telemetry
from src.telemetry.mavlink_reader import PixhawkMavlinkReader
from pi_scout_runner import PiScoutPipeline, load_yaml_config


class TestPipelineFixes(unittest.TestCase):
    def test_timestamped_output_subfolder_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "output": {
                    "directory": tmpdir,
                    "live_json_filename": "survivors.json",
                    "live_csv_filename": "survivors.csv",
                    "record_video": True,
                    "video_filename": "scout_mission.mp4",
                }
            }
            with patch("pi_scout_runner.time.strftime", side_effect=["2026-12-01_16-00-00", "2026-12-01_16-05-00"]):
                p1 = PiScoutPipeline(cfg)
                p2 = PiScoutPipeline(cfg)

            self.assertNotEqual(p1.output_dir, p2.output_dir)
            self.assertTrue(os.path.isdir(p1.output_dir))
            self.assertTrue(os.path.isdir(p2.output_dir))
            self.assertEqual(os.path.dirname(p1.live_json_path), p1.output_dir)
            self.assertEqual(os.path.dirname(p1.live_csv_path), p1.output_dir)
            self.assertEqual(os.path.dirname(p1.video_out_path), p1.output_dir)
            self.assertTrue(p1.live_json_path.endswith("survivors.json"))
            self.assertTrue(p1.live_csv_path.endswith("survivors.csv"))
            self.assertTrue(p1.video_out_path.endswith("scout_mission.mp4"))

    def test_mavlink_get_telemetry_at_closest_timestamp(self):
        reader = PixhawkMavlinkReader(mock_if_missing=True)
        t1 = Telemetry(timestamp=100.0, latitude=17.0, longitude=78.0, altitude_agl=20.0, yaw_deg=10.0, pitch_deg=0.0, roll_deg=0.0)
        t2 = Telemetry(timestamp=100.5, latitude=17.0, longitude=78.0, altitude_agl=20.0, yaw_deg=25.0, pitch_deg=0.0, roll_deg=0.0)
        t3 = Telemetry(timestamp=101.0, latitude=17.0, longitude=78.0, altitude_agl=20.0, yaw_deg=40.0, pitch_deg=0.0, roll_deg=0.0)
        reader._telemetry_history.extend([t1, t2, t3])
        reader._latest_telemetry = t3

        matched = reader.get_telemetry_at(100.48)
        self.assertIsNotNone(matched)
        self.assertEqual(matched.yaw_deg, 25.0)

    def test_scout_config_imx219_defaults(self):
        cfg = load_yaml_config("config/scout_config.yaml")
        self.assertAlmostEqual(cfg["camera"]["hfov_deg"], 62.2)
        self.assertEqual(cfg["camera"]["shutter_us"], 0)
        self.assertEqual(cfg["camera"]["exposure_mode"], "sport")
        self.assertEqual(cfg["camera"]["analogue_gain"], 0.0)
        self.assertFalse(cfg["camera"]["invert_vertical"])
        self.assertTrue(cfg["output"]["record_video"])
        self.assertEqual(cfg["geotagging"]["min_grazing_angle_deg"], 20.0)

    def test_fixed_shutter_sets_analogue_gain(self):
        cam = ThreadedCamera.__new__(ThreadedCamera)
        cam.shutter_us = 2000
        cam.exposure_mode = "sport"
        cam.analogue_gain = 0.0
        picam2 = MagicMock()
        cam._apply_picamera2_controls(picam2)
        picam2.set_controls.assert_called_once_with({
            "AeEnable": False,
            "ExposureTime": 2000,
            "AnalogueGain": 4.0,
        })

        cam.analogue_gain = 6.5
        picam2.reset_mock()
        cam._apply_picamera2_controls(picam2)
        picam2.set_controls.assert_called_once_with({
            "AeEnable": False,
            "ExposureTime": 2000,
            "AnalogueGain": 6.5,
        })

    def test_invert_vertical_frame_orientation(self):
        cam = ThreadedCamera.__new__(ThreadedCamera)
        frame = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8)

        cam.invert_vertical = False
        np.testing.assert_array_equal(cam._orient_frame(frame), frame)

        cam.invert_vertical = True
        flipped = cam._orient_frame(frame)
        np.testing.assert_array_equal(flipped[0], frame[1])
        np.testing.assert_array_equal(flipped[1], frame[0])

    def test_pipeline_reads_invert_vertical_from_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p_true = PiScoutPipeline({"camera": {"invert_vertical": True}, "output": {"directory": tmpdir}})
            p_false = PiScoutPipeline({"camera": {"invert_vertical": False}, "output": {"directory": tmpdir}})
            self.assertTrue(p_true.invert_vertical)
            self.assertFalse(p_false.invert_vertical)


if __name__ == "__main__":
    unittest.main()
