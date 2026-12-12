import pytest
import torch

from ML.modules.metrics import check_surrogate_validity, compute_mass_balance_metrics

pytestmark = pytest.mark.unit


def test_mass_balance_exact_uniform_flow():
    """Uniform steady open-channel flow should have zero continuity residual and zero Q(x) drift."""
    ny, nx = 11, 41
    width, length = 0.3, 12.0
    dx = length / (nx - 1)
    dy = width / (ny - 1)

    h = torch.full((ny, nx), 0.2)
    u = torch.full((ny, nx), 0.25)
    v = torch.zeros((ny, nx))
    q0 = 0.2 * 0.25 * width  # 0.015 m^3/s

    metrics = compute_mass_balance_metrics(h, u, v, dx=dx, dy=dy, q0=q0)

    assert metrics["continuity_residual_rms"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["continuity_residual_max"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["discharge_cv"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["discharge_rel_error_mean"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["negative_depth_fraction"] == pytest.approx(0.0, abs=1e-9)


def test_mass_balance_detects_non_conservation_and_negative_depth():
    """Non-conserving fields and negative depths should be flagged by V&V metrics."""
    ny, nx = 11, 41
    dx, dy = 0.3, 0.03

    x = torch.linspace(0.0, 1.0, nx).unsqueeze(0).expand(ny, nx)
    h = 0.2 - 0.3 * x  # becomes negative downstream
    u = 0.2 + 0.5 * x  # non-constant discharge along x
    v = torch.zeros((ny, nx))

    metrics = compute_mass_balance_metrics(h, u, v, dx=dx, dy=dy, q0=0.012)

    assert metrics["continuity_residual_rms"] > 1e-3
    assert metrics["discharge_cv"] > 0.1
    assert metrics["negative_depth_fraction"] > 0.1
    assert metrics["discharge_rel_error_mean"] > 0.1


def test_check_surrogate_validity_in_and_out_of_envelope():
    """check_surrogate_validity should pass uniform in-range flow and flag OOD inputs."""
    ny, nx = 11, 21
    h = torch.full((ny, nx), 0.2)
    u = torch.full((ny, nx), 0.25)
    v = torch.zeros((ny, nx))

    ok = check_surrogate_validity(
        {"H0": 0.2, "Q0": 0.015, "n": 0.03}, h=h, u=u, v=v, dx=0.6, dy=0.03
    )
    assert ok["within_training_envelope"] is True
    assert ok["fallback_recommended"] is False

    ood = check_surrogate_validity(
        {"H0": 0.2, "Q0": 0.5, "n": 0.03}, h=-h, u=u, v=v, dx=0.6, dy=0.03
    )
    assert ood["within_training_envelope"] is False
    assert ood["fallback_recommended"] is True
    assert any("Q0" in r for r in ood["fallback_reasons"])
    assert any("negative" in r.lower() for r in ood["fallback_reasons"])
