# src/ML/modules/metrics.py


import pandas as pd
import torch
import torch.nn.functional as F


def calculate_metrics_on_tensors(
    pred: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    """Calculates a dictionary of regression metrics for flattened tensors.

    Args:
        pred (torch.Tensor): The prediction tensor.
        target (torch.Tensor): The ground truth tensor.

    Returns:
        Dict[str, float]: A dictionary of calculated metrics (MSE, RMSE, MAE, R², SMAPE).
    """
    pred_flat = pred.flatten()
    target_flat = target.flatten()

    # Use a small epsilon to prevent division by zero in R² and SMAPE
    epsilon = 1e-9

    mse = F.mse_loss(pred_flat, target_flat).item()
    mae = F.l1_loss(pred_flat, target_flat).item()

    ss_tot = torch.sum((target_flat - torch.mean(target_flat)) ** 2)
    ss_res = torch.sum((target_flat - pred_flat) ** 2)
    r2 = (1 - ss_res / (ss_tot + epsilon)).item()

    smape_demoninator = torch.abs(target_flat) + torch.abs(pred_flat) + epsilon
    smape = (
        torch.mean(2 * torch.abs(pred_flat - target_flat) / smape_demoninator) * 100
    ).item()

    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": mae,
        "r2": r2,
        "smape": smape,
    }


def evaluate_predictions(
    predictions: tuple[torch.Tensor | None, torch.Tensor | None],
    targets: tuple[torch.Tensor | None, torch.Tensor | None],
    output_fields: list[str],
    output_scalars: list[str],
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Calculates metrics for a full set of predictions and targets.

    Args:
        predictions (Tuple): A tuple of (field_predictions, scalar_predictions).
        targets (Tuple): A tuple of (field_targets, scalar_targets).
        output_fields (List[str]): List of names for the field variables.
        output_scalars (List[str]): List of names for the scalar variables.

    Returns:
        A tuple containing:
        - A dictionary of aggregated metrics for each variable and overall.
        - A pandas DataFrame with detailed per-case metrics.
    """
    field_preds, scalar_preds = predictions
    field_targs, scalar_targs = targets

    all_metrics: dict[str, dict[str, float]] = {}
    per_case_data = []

    # Process field variables
    if field_preds is not None and field_targs is not None:
        for i, name in enumerate(output_fields):
            pred_var, targ_var = field_preds[:, i], field_targs[:, i]
            all_metrics[name] = calculate_metrics_on_tensors(pred_var, targ_var)
            for j in range(pred_var.shape[0]):  # Iterate through batch
                case_metrics = calculate_metrics_on_tensors(pred_var[j], targ_var[j])
                per_case_data.append(
                    {"case_id": j, "variable": name, "type": "field", **case_metrics}
                )

    # Process scalar variables
    if scalar_preds is not None and scalar_targs is not None:
        for i, name in enumerate(output_scalars):
            pred_var, targ_var = scalar_preds[:, i], scalar_targs[:, i]
            all_metrics[name] = calculate_metrics_on_tensors(pred_var, targ_var)
            for j in range(pred_var.shape[0]):
                case_metrics = calculate_metrics_on_tensors(pred_var[j], targ_var[j])
                per_case_data.append(
                    {"case_id": j, "variable": name, "type": "scalar", **case_metrics}
                )

    per_case_df = pd.DataFrame(per_case_data)
    return all_metrics, per_case_df


def compute_mass_balance_metrics(
    h: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dx: float,
    dy: float,
    q0: float | torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute steady-state mass-conservation V&V diagnostics for 2D shallow water fields.

    Evaluates the local continuity residual ``d(hu)/dx + d(hv)/dy`` and longitudinal
    consistency of cross-sectional discharge ``Q(x) = integral(h * u dy)`` across the
    channel, plus the fraction of non-physical negative water depths.

    Args:
        h: Water depth tensor of shape ``(Ny, Nx)`` or ``(B, Ny, Nx)``.
        u: Longitudinal velocity tensor matching ``h``.
        v: Transverse velocity tensor matching ``h``.
        dx: Longitudinal grid spacing (m).
        dy: Transverse grid spacing (m).
        q0: Optional prescribed inflow discharge (m^3/s), scalar or tensor of shape ``(B,)``.

    Returns:
        Dictionary of V&V mass-balance metrics.
    """
    if h.dim() == 2:
        h = h.unsqueeze(0)
        u = u.unsqueeze(0)
        v = v.unsqueeze(0)

    eps = 1e-9
    hu = h * u
    hv = h * v

    # Spatial derivatives along y (dim=1) and x (dim=2)
    d_hu_dx = torch.gradient(hu, spacing=dx, dim=2)[0]
    d_hv_dy = torch.gradient(hv, spacing=dy, dim=1)[0]
    residual = d_hu_dx + d_hv_dy

    # Cross-sectional discharge Q(x) integrated across channel width (y-axis)
    q_x = torch.trapezoid(hu, dx=dy, dim=1)  # shape: (B, Nx)
    q_mean = torch.mean(q_x, dim=1)
    q_std = torch.std(q_x, dim=1)
    discharge_cv = torch.mean(q_std / (torch.abs(q_mean) + eps)).item()

    metrics: dict[str, float] = {
        "continuity_residual_rms": torch.sqrt(torch.mean(residual**2)).item(),
        "continuity_residual_mae": torch.mean(torch.abs(residual)).item(),
        "continuity_residual_max": torch.max(torch.abs(residual)).item(),
        "discharge_cv": discharge_cv,
        "negative_depth_fraction": torch.mean((h < 0).float()).item(),
    }

    if q0 is not None:
        q0_tensor = torch.as_tensor(q0, dtype=q_x.dtype, device=q_x.device).view(-1, 1)
        rel_err = torch.abs(q_x - q0_tensor) / (torch.abs(q0_tensor) + eps)
        metrics["discharge_rel_error_mean"] = torch.mean(rel_err).item()

    return metrics


# Physical training parameter envelope from config.yml.
# Inputs outside these bounds are out-of-distribution for the surrogate and
# warrant falling back to the full TELEMAC-2D solver.
TRAINING_PARAMETER_ENVELOPE: dict[str, tuple[float, float]] = {
    "H0": (0.1, 0.3),
    "Q0": (0.005, 0.02),
    "n": (0.01, 0.2),
    "SLOPE": (3e-6, 0.1),
    "Fr": (0.01, 1.0),
    "Re": (100.0, 75000.0),
    "Ar": (1.0, 40.0),
    "Hr": (0.001, 15.0),
    "M": (0.01, 30.0),
}

MAX_DISCHARGE_CV_THRESHOLD = 0.10
MAX_NEGATIVE_DEPTH_FRACTION = 0.01


def check_surrogate_validity(
    scalar_inputs: dict[str, float],
    h: torch.Tensor | None = None,
    u: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    dx: float | None = None,
    dy: float | None = None,
) -> dict[str, object]:
    """Check whether inputs and predicted fields lie within the surrogate's valid envelope.

    Returns a V&V report indicating whether inputs are within the LHS training
    envelope, optional mass-balance diagnostics, and whether falling back to
    TELEMAC-2D is recommended.
    """
    reasons: list[str] = []
    within_envelope = True

    for name, val in scalar_inputs.items():
        if name in TRAINING_PARAMETER_ENVELOPE:
            low, high = TRAINING_PARAMETER_ENVELOPE[name]
            if val < low or val > high:
                within_envelope = False
                reasons.append(
                    f"Input '{name}'={val:.4g} is outside training range [{low}, {high}]; fall back to TELEMAC-2D."
                )

    mass_balance: dict[str, float] | None = None
    if h is not None:
        neg_frac = torch.mean((h < 0).float()).item()
        if neg_frac > MAX_NEGATIVE_DEPTH_FRACTION:
            reasons.append(
                f"Predicted depth has {neg_frac * 100:.1f}% negative nodes (> {MAX_NEGATIVE_DEPTH_FRACTION * 100:.1f}%); fall back to TELEMAC-2D."
            )

        if u is not None and v is not None and dx is not None and dy is not None:
            mass_balance = compute_mass_balance_metrics(
                h, u, v, dx=dx, dy=dy, q0=scalar_inputs.get("Q0")
            )
            if mass_balance["discharge_cv"] > MAX_DISCHARGE_CV_THRESHOLD:
                reasons.append(
                    f"Cross-sectional discharge drift CV={mass_balance['discharge_cv']:.3f} exceeds {MAX_DISCHARGE_CV_THRESHOLD:.2f}; fall back to TELEMAC-2D."
                )

    return {
        "within_training_envelope": within_envelope,
        "fallback_recommended": len(reasons) > 0,
        "fallback_reasons": reasons,
        "mass_balance": mass_balance,
    }
