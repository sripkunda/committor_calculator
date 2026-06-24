import numpy as np

from committor_calculator import DirichletModel


def test_dirichlet_scaling_changes_only_clock():
    model = DirichletModel(
        stiffness=np.eye(3),
        mean_basis=np.ones(3),
        diffusion_scale=1.0,
        quadrature_size=10,
    )
    scaled = model.scaled(4.0)
    np.testing.assert_allclose(scaled.stiffness, 4.0 * model.stiffness)
    assert scaled.diffusion_scale == 4.0
    np.testing.assert_allclose(scaled.mean_basis, model.mean_basis)
