from microEye._cuda import CUDA_AVAILABLE

from microEye.analysis.fitting.pyfit3Dcspline.mainfunctions import (
    CPUmleFit_LM,
    get_roi_list,
    get_roi_list_CMOS,
)

if CUDA_AVAILABLE:
    from microEye.analysis.fitting.pyfit3Dcspline.mainfunctions import GPUmleFit_LM
