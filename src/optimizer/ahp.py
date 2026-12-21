import numpy as np

CRITERIA = ("k1", "cycle_ms", "ram_mib", "power_w")
SCENARIOS = {
    "Збалансований": (4, 3, 2, 1),
    "Пріоритет якості": (8, 1.5, 1, 1),
    "Пріоритет ресурсів": (1, 4, 3, 3),
}


class AHPSolver:
    """Saaty's principal eigenvector method for the four benefit/cost criteria."""

    @staticmethod
    def matrix(priorities):
        w = np.asarray(priorities, dtype=float)
        if w.shape != (4,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("Укажіть чотири додатні пріоритети")
        return w[:, None] / w[None, :]

    @staticmethod
    def solve(matrix):
        a = np.asarray(matrix, dtype=float)
        if (
            a.shape != (4, 4)
            or not np.isfinite(a).all()
            or (a <= 0).any()
            or not np.allclose(a * a.T, 1, atol=1e-6)
            or not np.allclose(a.diagonal(), 1)
        ):
            raise ValueError(
                "Матриця МАІ має бути додатною, взаємно оберненою та мати одиничну діагональ"
            )
        vals, vecs = np.linalg.eig(a)
        idx = vals.real.argmax()
        weights = np.abs(vecs[:, idx].real)
        cr = max(0.0, (vals[idx].real - 4) / (3 * 0.90))
        if cr >= 0.10:
            raise ValueError(
                f"Матриця неузгоджена (CR = {cr:.3f}). Перегляньте попарні судження."
            )
        return weights / weights.sum(), float(cr)
