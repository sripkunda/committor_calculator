import numpy as np

from committor_calculator import (
    BoxState,
    CosineTensorBasis,
    DirichletModel,
    solve_mfpt,
)


def test_mfpt_target_is_zero():
    basis = CosineTensorBasis(np.array([[0.0, 1.0]]), (3,))
    model = DirichletModel(
        stiffness=np.diag([0.0, 1.0, 4.0, 9.0]),
        mean_basis=np.ones(4),
        diffusion_scale=1.0,
        quadrature_size=101,
    )
    points = np.linspace(0.0, 1.0, 101)[:, None]
    weights = np.ones(101) / 101
    target = BoxState.from_center([0.9], 0.1, name="B")
    solution = solve_mfpt(
        model, basis, target, points, weights, boundary_penalty=1e8
    )
    values = solution.evaluate(basis, target.collocation_points())
    assert np.sqrt(np.mean(values**2)) < 1e-3
