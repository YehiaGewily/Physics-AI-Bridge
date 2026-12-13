"""NumPy binary RBM: E(v,h) = -a.v - b.h - v^T W h, with v,h in {0,1}.

All stochastic operations use the Generator supplied by the caller. Training
uses sampled visible negative particles and conditional hidden expectations.
The separate gaussian_hidden_log_weight helper marginalizes Gaussian hidden
units coupled to visible spins. The RBM class itself remains binary {0,1}.
"""
from __future__ import annotations

import numpy as np


def gaussian_hidden_log_weight(v: np.ndarray, W: np.ndarray) -> np.ndarray | np.float64:
    """Log marginal weight for visible spins with normalized N(0,I) hidden prior.

    For v in {-1,+1}^n and W shaped (n,P), integrate
    exp(v^T W h) against the normalized standard-normal measure on h:
    log E_h[exp(v^T W h)] = ||v^T W||^2 / 2. This is an unnormalized
    visible log weight, not a normalized visible log probability.

    With W[i,mu] = xi[mu,i]/sqrt(n), this equals -E_Hopfield(v) + P/2
    when the Hebbian Hopfield matrix has its diagonal removed. Integrating
    against unnormalized Lebesgue weight exp(-h.h/2) would additionally
    contribute (P/2)*log(2*pi); that convention is not used here.

    Accept a single visible state or any batch shape ending in n. This
    deterministic helper does not alter the binary RBM or its sampler.
    """
    weights = np.asarray(W, dtype=np.float64)
    visible = np.asarray(v, dtype=np.float64)
    if (weights.ndim != 2 or min(weights.shape) < 1
            or not np.isfinite(weights).all()):
        raise ValueError("W must be a nonempty finite (n_visible, n_hidden) matrix")
    if (visible.ndim == 0 or visible.size == 0 or visible.shape[-1] != weights.shape[0]
            or not np.all((visible == -1) | (visible == 1))):
        raise ValueError("visible states must be spins {-1,+1} with last dimension W.shape[0]")
    return 0.5 * np.sum((visible @ weights) ** 2, axis=-1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class RBM:
    """Binary RBM with W shaped (n_visible, n_hidden) and biases a, b.

    Initial weights are N(0, 0.01^2); biases are zero. The caller owns the
    generator and must record its seed alongside experiment outputs.
    """

    def __init__(self, n_visible: int, n_hidden: int, *, rng: np.random.Generator) -> None:
        _positive_integer(n_visible, "n_visible")
        _positive_integer(n_hidden, "n_hidden")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.rng = rng
        self.W = rng.normal(0.0, 0.01, (n_visible, n_hidden))
        self.a = np.zeros(n_visible)
        self.b = np.zeros(n_hidden)
        self.persistent_visible: np.ndarray | None = None
        self.n_updates = 0

    @staticmethod
    def _values(values: np.ndarray, width: int, *, binary: bool = True) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 0 or array.shape[-1] != width or array.size == 0:
            raise ValueError(f"expected nonempty input with last dimension {width}")
        valid = (array == 0) | (array == 1) if binary else (array >= 0) & (array <= 1)
        if not np.all(valid):
            raise ValueError("inputs must be finite binary values" if binary else "inputs must lie in [0,1]")
        return array

    def energy(self, v: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Joint energy, broadcasting over any leading dimensions."""
        v = self._values(v, self.n_visible)
        h = self._values(h, self.n_hidden)
        return -v @ self.a - h @ self.b - np.sum((v @ self.W) * h, axis=-1)

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        """Exactly marginalize binary hidden states using stable softplus."""
        v = self._values(v, self.n_visible)
        return -v @ self.a - np.logaddexp(0.0, self.b + v @ self.W).sum(axis=-1)

    def hidden_probabilities(self, v: np.ndarray) -> np.ndarray:
        """Return sigmoid(b + v W); also accepts mean activations in [0,1]."""
        return _sigmoid(self._values(v, self.n_visible, binary=False) @ self.W + self.b)

    def visible_probabilities(self, h: np.ndarray) -> np.ndarray:
        """Return sigmoid(a + h W^T); also accepts mean activations in [0,1]."""
        return _sigmoid(self._values(h, self.n_hidden, binary=False) @ self.W.T + self.a)

    def sample_h_given_v(self, v: np.ndarray) -> np.ndarray:
        """Draw conditionally independent binary hidden units."""
        probability = self.hidden_probabilities(self._values(v, self.n_visible))
        return (self.rng.random(probability.shape) < probability).astype(np.float64)

    def sample_v_given_h(self, h: np.ndarray) -> np.ndarray:
        """Draw conditionally independent binary visible units."""
        probability = self.visible_probabilities(self._values(h, self.n_hidden))
        return (self.rng.random(probability.shape) < probability).astype(np.float64)

    def _gibbs_step(self, v: np.ndarray) -> np.ndarray:
        probability_h = _sigmoid(v @ self.W + self.b)
        h = (self.rng.random(probability_h.shape) < probability_h).astype(np.float64)
        probability_v = _sigmoid(h @ self.W.T + self.a)
        return (self.rng.random(probability_v.shape) < probability_v).astype(np.float64)

    def gibbs_step(self, v: np.ndarray) -> np.ndarray:
        """One full block Gibbs transition v -> h -> v, without mutating input."""
        return self._gibbs_step(self._values(v, self.n_visible))

    def sample(self, n_samples: int, *, steps: int = 1000) -> np.ndarray:
        """Run independent chains from uniform random binary visible starts."""
        _positive_integer(n_samples, "n_samples")
        _positive_integer(steps, "steps")
        v = self.rng.integers(0, 2, (n_samples, self.n_visible)).astype(np.float64)
        for _ in range(steps):
            v = self._gibbs_step(v)
        return v

    def reconstruction_error(self, data: np.ndarray) -> float:
        """Mean pixel MSE of sigmoid(a + sigmoid(b + v W) W^T).

        This deterministic mean-activation reconstruction is a diagnostic, not
        likelihood or a test of equilibrium sampler mixing.
        """
        data = self._values(data, self.n_visible)
        hidden = _sigmoid(data @ self.W + self.b)
        reconstruction = _sigmoid(hidden @ self.W.T + self.a)
        return float(np.mean((data - reconstruction) ** 2))

    def _train(self, data: np.ndarray, *, epochs: int, batch_size: int, k: int,
               learning_rate: float, shuffle: bool, persistent: bool) -> list[dict[str, float | int]]:
        data = self._values(data, self.n_visible)
        if data.ndim != 2:
            raise ValueError("training data must be a (samples, n_visible) matrix")
        for value, name in ((epochs, "epochs"), (batch_size, "batch_size"), (k, "k")):
            _positive_integer(value, name)
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if persistent and self.persistent_visible is None:
            self.persistent_visible = self.rng.integers(0, 2, (batch_size, self.n_visible)).astype(float)

        history: list[dict[str, float | int]] = []
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(data)) if shuffle else np.arange(len(data))
            for start in range(0, len(data), batch_size):
                batch = data[order[start:start + batch_size]]
                positive_h = _sigmoid(batch @ self.W + self.b)
                negative = self.persistent_visible if persistent else batch.copy()
                for _ in range(k):
                    negative = self._gibbs_step(negative)
                negative_h = _sigmoid(negative @ self.W + self.b)
                # Each phase has its own denominator: the last data batch can
                # be shorter than the fixed persistent fantasy population.
                self.W += learning_rate * (batch.T @ positive_h / len(batch)
                                           - negative.T @ negative_h / len(negative))
                self.a += learning_rate * (batch.mean(axis=0) - negative.mean(axis=0))
                self.b += learning_rate * (positive_h.mean(axis=0) - negative_h.mean(axis=0))
                if persistent:
                    self.persistent_visible = negative
                self.n_updates += 1
            if not all(np.isfinite(parameter).all() for parameter in (self.W, self.a, self.b)):
                raise FloatingPointError("nonfinite RBM parameters after training epoch")
            history.append({"epoch": epoch, "updates": self.n_updates,
                            "reconstruction_mse": self.reconstruction_error(data)})
        return history

    def train_cd(self, data: np.ndarray, *, epochs: int = 1, batch_size: int = 100,
                 k: int = 1, learning_rate: float = 0.01,
                 shuffle: bool = True) -> list[dict[str, float | int]]:
        """CD-k minibatch ascent; restart negative chains at each data batch."""
        return self._train(data, epochs=epochs, batch_size=batch_size, k=k,
                           learning_rate=learning_rate, shuffle=shuffle, persistent=False)

    def train_pcd(self, data: np.ndarray, *, epochs: int = 1, batch_size: int = 100,
                  k: int = 10, learning_rate: float = 0.01,
                  shuffle: bool = True) -> list[dict[str, float | int]]:
        """PCD-k ascent with fixed fantasy population retained across calls.

        Population size is the batch_size of the first PCD call. A later call
        may use a different data batch size without resetting the chains.
        """
        return self._train(data, epochs=epochs, batch_size=batch_size, k=k,
                           learning_rate=learning_rate, shuffle=shuffle, persistent=True)
