import runpy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'src' / 'microEye'


class CudaAvailabilityTests(unittest.TestCase):
    def load_backend(self, backend=None, disabled=False, import_error=None):
        numba = types.ModuleType('numba')
        numba.__path__ = []
        numba.config = types.SimpleNamespace(DISABLE_CUDA=disabled)
        if import_error is None:
            numba.cuda = backend
        else:
            def missing_cuda(name):
                if name == 'cuda':
                    raise import_error
                raise AttributeError(name)

            numba.__getattr__ = Mock(side_effect=missing_cuda)
        with patch.dict(sys.modules, {'numba': numba}):
            result = runpy.run_path(str(SOURCE / '_cuda.py'))
        return result, numba

    def test_missing_package_or_runtime_uses_cpu(self):
        for error in (ImportError('No CUDA target'), RuntimeError('Missing cudart DLL')):
            with self.subTest(error=type(error).__name__):
                result, _ = self.load_backend(import_error=error)
                self.assertFalse(result['CUDA_AVAILABLE'])
                self.assertIsNone(result['cuda'])

    def test_driver_probe_failure_uses_cpu(self):
        backend = types.SimpleNamespace(is_available=Mock(side_effect=OSError('driver')))
        result, _ = self.load_backend(backend)
        self.assertFalse(result['CUDA_AVAILABLE'])

    def test_no_device_uses_cpu(self):
        backend = types.SimpleNamespace(is_available=lambda: False)
        result, _ = self.load_backend(backend)
        self.assertFalse(result['CUDA_AVAILABLE'])

    def test_available_device_preserves_cuda_backend(self):
        backend = types.SimpleNamespace(is_available=lambda: True)
        result, _ = self.load_backend(backend)
        self.assertTrue(result['CUDA_AVAILABLE'])
        self.assertIs(result['cuda'], backend)

    def test_disabled_cuda_does_not_import_target(self):
        result, numba = self.load_backend(
            disabled=True, import_error=RuntimeError('CUDA must not be imported')
        )
        self.assertFalse(result['CUDA_AVAILABLE'])
        numba.__getattr__.assert_not_called()


class CpuHistogramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend = types.ModuleType('microEye._cuda')
        backend.cuda = None
        backend.CUDA_AVAILABLE = False
        # Exercise the real image processing code without initializing camera SDKs.
        previous = sys.modules.get('microEye._cuda')
        sys.modules['microEye._cuda'] = backend
        try:
            cls.image_type = runpy.run_path(str(SOURCE / 'images' / 'uImage.py'))['uImage']
        finally:
            if previous is None:
                del sys.modules['microEye._cuda']
            else:
                sys.modules['microEye._cuda'] = previous

    def test_gpu_histogram_request_falls_back_to_cpu(self):
        for dtype in (np.uint8, np.uint16, np.float32):
            for channels in (1, 3):
                with self.subTest(dtype=dtype, channels=channels):
                    pixels = np.arange(48, dtype=dtype).reshape(4, 4, 3)
                    if channels == 1:
                        pixels = pixels[:, :, 0].copy()
                    image = self.image_type(pixels, axis='YXC')
                    image.calcHist_GPU()
                    hist = image._hist.copy()
                    cdf = image._cdf.copy()
                    image.calcHist()
                    np.testing.assert_array_equal(hist, image._hist)
                    np.testing.assert_array_equal(cdf, image._cdf)
                    np.testing.assert_allclose(hist.sum(axis=0), 1)


if __name__ == '__main__':
    unittest.main()
