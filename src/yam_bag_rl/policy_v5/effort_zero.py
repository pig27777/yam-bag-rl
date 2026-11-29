"""Causal effort tare using quiet, unloaded public telemetry."""

def zero_effort(history, valid, phase, effort_valid):
    """Apply a per-episode tare to current and gravity-compensated readings."""
    quiet = (valid & (phase == 0) & (history[..., 6:12].abs().amax(-1) < .06) &
             (history[..., 37].abs() < .02))
    weight = quiet[..., None]
    count = weight.sum(1, keepdim=True).clamp_min(1)
    sample = history[..., 24:39]
    mean = (sample * weight).sum(1, keepdim=True) / count
    output = history.clone()
    output[..., 24:30] = (sample[..., :6] - mean[..., :6]) * effort_valid[:, None, :6]
    output[..., 30:36] = (sample[..., 6:12] - mean[..., 6:12]) * effort_valid[:, None, :6]
    output[..., 38] = (sample[..., 14] - mean[..., 14]) * effort_valid[:, 6:7]
    return output
