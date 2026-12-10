"""Un-blurred anomaly maps from the exported PatchCore models.

Anomalib's exported graph ends with: patch distances on a 32 x 32 grid -> nearest-neighbour upsampling to 256 x 256 ->
Gaussian blur (sigma 4, 33 x 33 kernel) -> `anomaly_map`. compile_noblur() adds the output of the upsampling step, i.e.
the same memory and the same distances without the Gaussian: each 8 x 8 block of the 256 x 256 map is one patch.
"""
from pathlib import Path

import numpy as np


def compile_noblur(model_dir, threads=None):
    """-> callable(x (1, 3, 256, 256) float32 RGB in [0, 1]) -> (unblurred 256 x 256 map, blurred 256 x 256 map)."""
    import openvino as ov
    core = ov.Core()
    if threads: core.set_property("CPU", {"INFERENCE_NUM_THREADS": int(threads)})
    xml = next(Path(model_dir).rglob("model.xml")); m = core.read_model(str(xml))
    res = next(r for r in m.get_results() if any("anomaly_map" in n for n in r.input_value(0).get_names()) or "anomaly_map" in r.get_friendly_name())
    node = res.input_value(0).get_node()
    while node.get_type_name() != "Interpolate":      # Convolution (the blur) <- Pad <- Interpolate (nearest upsampling)
        node = node.input_value(0).get_node()
    m.add_outputs([node.output(0)]); net = core.compile_model(m, "CPU")
    i_blur = next(k for k, o in enumerate(net.outputs) if "anomaly_map" in o.get_names())
    i_raw = len(net.outputs) - 1

    def run(x):
        o = net(np.ascontiguousarray(x, np.float32))
        return np.asarray(o[i_raw]).reshape(256, 256), np.asarray(o[i_blur]).reshape(256, 256)
    return run
