import numpy as np
import pytest

from arbq.planning import Instance


@pytest.fixture
def rng():
    return np.random.default_rng(123)


def random_instance(n_routes: int = 3, sizes=(0, 1), seed: int = 0, alpha: float = 1.0,
                    tight: bool = True) -> Instance:
    """A small synthetic allocation instance with the structure of the paper's QUBO."""
    rng = np.random.default_rng(seed)
    vars_ = [(r, l) for r in range(n_routes) for l in sizes]
    n = len(vars_)
    pi = rng.uniform(-2, 10, n)
    kappa = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            if vars_[a][0] != vars_[b][0] and rng.random() < 0.5:
                kappa[a, b] = kappa[b, a] = rng.uniform(0, 1)
    usage = np.zeros((6, n))
    for k, (r, l) in enumerate(vars_):
        usage[r % 3, k] = rng.uniform(1, 3) * (l + 1)
        usage[3 + (r + 1) % 3, k] = rng.uniform(0.1, 0.3) * (l + 1)
    caps = usage.sum(1) * (0.4 if tight else 2.0) + 1e-6
    active = usage.sum(1) > caps
    return Instance(vars=vars_, pi=pi, kappa=kappa, usage=usage, caps=caps, active=active, alpha=alpha)


@pytest.fixture
def instance():
    return random_instance()
