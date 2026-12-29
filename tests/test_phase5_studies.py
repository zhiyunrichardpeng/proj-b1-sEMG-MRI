"""Unit tests for Phase 5 (`T25`–`T31`) DIR Jacobian, C7 Ziva adapter, and UQ invariants."""

from __future__ import annotations

import numpy as np

from src.phase5_dynamic_dir import compute_displacement_jacobian_det


def test_dir_jacobian_identity_and_uniform_expansion() -> None:
    # Zero displacement -> det(F) == 1.0 everywhere
    u_zero = np.zeros((10, 10, 10, 3), dtype=np.float32)
    j0 = compute_displacement_jacobian_det(u_zero, (1.5, 1.5, 1.5))
    assert np.allclose(j0, 1.0, atol=1e-5)

    # Uniform 10% linear expansion in x, y, z -> det(F) == 1.1^3 == 1.331 in interior
    zz, yy, xx = np.indices((12, 12, 12), dtype=np.float32)
    u_exp = np.stack([0.1 * xx * 1.5, 0.1 * yy * 1.5, 0.1 * zz * 1.5], axis=-1)
    j1 = compute_displacement_jacobian_det(u_exp, (1.5, 1.5, 1.5))
    assert np.allclose(j1[2:-2, 2:-2, 2:-2], 1.1**3, atol=1e-3)
