'''Optional CUDA support shared by CPU and GPU processing modules.'''

import logging

from numba import config

logger = logging.getLogger(__name__)


def _load_cuda():
    # Avoid importing the CUDA target at all when CPU processing is requested.
    if config.DISABLE_CUDA:
        return None

    try:
        from numba import cuda

        if cuda.is_available():
            return cuda
    except Exception as exc:
        # Some numba-cuda versions load NVIDIA runtime DLLs during import,
        # before is_available() can report that this is a CPU-only machine.
        logger.info('CUDA unavailable; using CPU processing: %s', exc)

    return None


cuda = _load_cuda()
CUDA_AVAILABLE = cuda is not None
