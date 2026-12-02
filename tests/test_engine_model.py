"""TensorRT engine regression test for ugv_camera.cli.load_model().

load_model() accepts any existing model file and hands it to
ultralytics.YOLO(path, task="detect"), which loads TensorRT .engine files.
torch, ultralytics and numpy are mocked, so this runs without a GPU.
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ugv_camera.cli import load_model, parser  # noqa: E402


class EngineModelTests(unittest.TestCase):
    def fakes(self):
        torch = MagicMock()
        torch.cuda.is_available.return_value = True
        return {'torch': torch, 'ultralytics': MagicMock(), 'numpy': MagicMock()}

    def test_tensorrt_engine_is_loaded_and_warmed_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / 'yolov8n.engine'
            engine.write_bytes(b'placeholder, never parsed: YOLO is mocked')
            modules = self.fakes()
            with patch.dict(sys.modules, modules), patch.dict(os.environ):
                args = parser().parse_args(['--model', str(engine), '--imgsz', '640'])
                model = load_model(args)
                self.assertEqual(os.environ['YOLO_AUTOINSTALL'], 'False')
            modules['ultralytics'].YOLO.assert_called_once_with(str(engine.resolve()),
                                                               task='detect')
            model.predict.assert_called_once()
            self.assertEqual(model.predict.call_args.kwargs['imgsz'], 640)
            self.assertEqual(model.predict.call_args.kwargs['device'], '0')

    def test_missing_engine_is_rejected_before_importing_torch(self):
        modules = self.fakes()
        with patch.dict(sys.modules, modules), patch.dict(os.environ):
            args = parser().parse_args(['--model', '/nonexistent/yolov8n.engine'])
            with self.assertRaises(ValueError):
                load_model(args)
        modules['ultralytics'].YOLO.assert_not_called()


if __name__ == '__main__':
    unittest.main()
