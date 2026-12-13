"""Policy action parameterization for centroidal MPC cost scales.

Contact/foot and inactive-force soft penalties have fixed nominal weights.
Off-diagonal entries are zero; multiplicative scaling preserves zero baselines.
"""

import math
from functools import lru_cache

LAYOUT = (("pos", 3), ("rot", 3), ("vel", 3), ("omega", 3), ("grf", 12),
          ("q", 12), ("dq", 12))
FIXED_LAYOUT = (("contact", 12), ("inactive_grf", 12))
WEIGHT_LAYOUT = LAYOUT + FIXED_LAYOUT
ACTION_DIM = sum(size for _, size in LAYOUT)
ACTION_NAMES = tuple(
    f"{name}.{axis}" for name, size in LAYOUT
    for axis in (("x", "y", "z") if size == 3 else
                 tuple(f"{leg}.{a}" for leg in ("FL", "FR", "RL", "RR")
                       for a in (("hip", "thigh", "calf") if name in ("q", "dq") else ("x", "y", "z"))))
)
GROUP_NAMES = ("pos.xy", "pos.z", "rot.xy", "rot.z", "q.hip_thigh", "q.calf",
               "linear_momentum.xy", "linear_momentum.z", "angular_momentum.xy",
               "angular_momentum.z", "dq", "grf")
_GROUPS_BY_COST = {
    "pos": (0, 0, 1), "rot": (2, 2, 3), "vel": (6, 6, 7), "omega": (8, 8, 9),
    "grf": (11,) * 12, "q": (4, 4, 5) * 4, "dq": (10,) * 12,
}
WEIGHT_SIZES = (ACTION_DIM, len(GROUP_NAMES))
WEIGHT_PARAMS = ("linear", "piecewise-log", "blp", "solp")
DEFAULT_WEIGHT_PARAM = "piecewise-log"
DEFAULT_SCALE_MAX = 1000


def validate_scale_bounds(minimum, maximum):
    if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum < 1 < maximum):
        raise ValueError("Scale bounds must be finite and satisfy 0 < min < 1 < max")


def validate_nominal_diagonals(values):
    if set(values) != {key for key, _ in WEIGHT_LAYOUT}:
        raise ValueError("Nominal weights must contain exactly " + ", ".join(key for key, _ in WEIGHT_LAYOUT))
    for key, size in WEIGHT_LAYOUT:
        if len(values[key]) != size or not all(math.isfinite(v) and v >= 0 for v in values[key]):
            raise ValueError(f"{key} needs {size} finite nonnegative diagonal weights")
    for key in ("grf", "inactive_grf"):
        if not all(v > 0 for v in values[key]):
            raise ValueError(f"{key} weights must be strictly positive")


def nominal_matrices(config_weights):
    """Select all costs and separate the formerly shared force penalty."""
    result = {key: config_weights[key] for key, _ in WEIGHT_LAYOUT if key != "inactive_grf"}
    result["inactive_grf"] = config_weights.get("inactive_grf", config_weights["grf"])
    return result


def config_weight_diagonals(config_weights):
    import numpy as np

    return {key: np.diag(matrix).tolist() for key, matrix in nominal_matrices(config_weights).items()}


def scale_weights(nominal, scales):
    """Pure JAX function; a single environment, suitable for jit(vmap)."""
    import jax.numpy as jnp
    result, start = dict(nominal), 0
    for key, size in LAYOUT:
        result[key] = jnp.diag(jnp.diag(nominal[key]) * scales[start:start + size])
        start += size
    return result


def actions_to_scales(actions, minimum=0.25, maximum=4.0):
    """Torch policy coordinates -> physical scales, zero action -> one."""
    import torch
    bounded = torch.tanh(actions)
    log_scale = torch.where(bounded >= 0, bounded * math.log(maximum),
                            -bounded * math.log(minimum))
    return torch.exp(log_scale)


@lru_cache(maxsize=8)
def _helmert_basis(size, device, dtype):
    import torch

    with torch.inference_mode(False):
        row = torch.arange(size, device=device)[:, None]
        k = torch.arange(1, size, device=device)[None, :]
        # Column k has k equal positive entries and one negative entry summing to zero.
        coefficients = torch.where(row < k, 1, torch.where(row == k, -k, 0))
        return coefficients / (k * (k + 1)).to(dtype).sqrt()


@lru_cache(maxsize=8)
def _group_indices(device):
    import torch

    with torch.inference_mode(False):
        return torch.tensor([index for key, _ in LAYOUT for index in _GROUPS_BY_COST[key]], device=device)


class WeightParameterization:
    def __init__(self, weight_size=ACTION_DIM, weight_param=DEFAULT_WEIGHT_PARAM,
                 scale_max=DEFAULT_SCALE_MAX, *, legacy_scale_min=None):
        if weight_size not in WEIGHT_SIZES or weight_param not in WEIGHT_PARAMS:
            raise ValueError(f"Unsupported weight size or parameterization: {weight_size}, {weight_param}")
        if not math.isfinite(scale_max) or scale_max <= 1:
            raise ValueError("scale-max must be finite and greater than 1")
        scale_min = 1 / scale_max
        if legacy_scale_min is not None:
            if weight_param != "piecewise-log" or weight_size != ACTION_DIM:
                raise ValueError("Saved lower bounds require the legacy 48-dimensional piecewise-log mapping")
            validate_scale_bounds(legacy_scale_min, scale_max)
            scale_min = legacy_scale_min
        self.weight_size = weight_size
        self.weight_param = weight_param
        self.scale_max = scale_max
        self.scale_min = scale_min
        self.legacy_scale_min = legacy_scale_min
        self.beta = math.log(scale_max)
        self.scale_names = ACTION_NAMES if weight_size == ACTION_DIM else GROUP_NAMES
        self.action_dim = weight_size - 1 if weight_param == "solp" else weight_size
        self.action_names = (tuple(f"helmert.{k}" for k in range(1, weight_size))
                             if weight_param == "solp" else self.scale_names)

    def metadata(self):
        settings = {"weight_size": self.weight_size, "weight_param": self.weight_param,
                    "scale_max": self.scale_max, "num_actions": self.action_dim}
        if self.legacy_scale_min is not None:
            settings["legacy_scale_min"] = self.legacy_scale_min
        return settings

    def __call__(self, actions):
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"{self.weight_param} requires {self.action_dim} actor outputs")
        if self.weight_param == "solp":
            basis = _helmert_basis(self.weight_size, actions.device, actions.dtype)
            logits = actions @ basis.T
            norm = logits.abs().amax(dim=-1, keepdim=True)
            return (logits / (norm / self.beta).clamp_min(1)).exp()
        if self.weight_param == "piecewise-log":
            return actions_to_scales(actions, self.scale_min, self.scale_max)
        bounded = actions.tanh()
        if self.weight_param == "blp":
            return (self.beta * bounded).exp()
        return self.scale_min + (self.scale_max - self.scale_min) * ((bounded + 1) * 0.5)

    def expand(self, scales):
        """Broadcast group scales to the 48 MPC diagonal entries in LAYOUT order."""
        if self.weight_size == ACTION_DIM:
            return scales
        return scales.index_select(-1, _group_indices(scales.device))
