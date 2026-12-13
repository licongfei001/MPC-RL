"""MPC scale penalties shared by the training CLI and Isaac Lab reward manager."""


def scale_rate_l2(env):
    """Sum the squared changes of the MPC weight scales."""
    term = env.action_manager.get_term("mpc_weights")
    return (term.processed_actions - term.previous_scales).square().sum(dim=1)


def log_scale_rate_l2(env):
    """Sum the squared changes of the natural log of the MPC weight scales."""
    term = env.action_manager.get_term("mpc_weights")
    return (term.processed_actions.log() - term.previous_scales.log()).square().sum(dim=1)


def sctr_scale_rate(env):
    """Weight the predicted MPC trajectory change by the MPC tracking metric."""
    term = env.action_manager.get_term("mpc_weights")
    if term.cfg.nominal_only:
        return term.processed_actions.new_zeros(term.processed_actions.shape[0])
    return term.bridge.scale_sensitivity_cost


def sctr_reg_scale_rate(env):
    """Normalize SCTR costs by their L2 norm across environments."""
    cost = sctr_scale_rate(env)
    return cost / (1.0 + cost.norm())


def pseudo_huber_scale_rate(env):
    """Rationalize sqrt(1 + h²) - 1 to retain small penalties."""
    h = sctr_scale_rate(env)
    return h * (h / (h.hypot(h.new_ones(())) + 1.0))


def cauchy_scale_rate(env):
    """Compute ln(1 + h²), including when squaring h overflows."""
    h = sctr_scale_rate(env)
    h2 = h.square()
    return h2.log1p().where(h2.isfinite(), 2.0 * h.abs().clamp_min(1.0).log())


def welsch_scale_rate(env):
    """Compute 1 - exp(-h²) without cancellation near zero."""
    h = sctr_scale_rate(env)
    return -(-h.square()).expm1()


def geman_mcclure_scale_rate(env):
    """Compute h² / (1 + h²) without overflowing the ratio for large h."""
    h = sctr_scale_rate(env)
    return (h / h.hypot(h.new_ones(()))).square()


SCTR_RATES = {
    "sctr": sctr_scale_rate,
    "sctr-reg": sctr_reg_scale_rate,
    "pse-hub": pseudo_huber_scale_rate,
    "cau": cauchy_scale_rate,
    "wel": welsch_scale_rate,
    "ge-mc": geman_mcclure_scale_rate,
}
ACTION_RATE_FUNCS = {"linear": scale_rate_l2, "log": log_scale_rate_l2, **SCTR_RATES}
