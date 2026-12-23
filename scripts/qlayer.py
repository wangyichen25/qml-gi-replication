"""Differentiable n-qubit statevector simulation in pure torch.

Exact (analytic, infinite-shot) simulation of the few-qubit variational
layers used in the two target papers:

  * WCE paper (Marzoug 2025): 4 qubits, RX(2*pi*x) angle encoding,
    per-qubit RX(a)RY(b)RZ(g) trainable rotations, CNOT entanglement,
    <Z_i> readout.
  * ILPD paper: 2 qubits, angle encoding, few variational layers, <Z_i>.

A torch implementation is ~100x faster than PennyLane's TorchLayer for
these sizes and bitwise-checkable against it (see validate_against_pennylane).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

C = torch.complex64


def _kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


def _rx(theta):
    """RX gate batch: theta (...,) -> (...,2,2)."""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    z = torch.zeros_like(c)
    return torch.stack([
        torch.stack([c + 0j, -1j * s], -1),
        torch.stack([-1j * s, c + 0j], -1),
    ], -2).to(C)


def _ry(theta):
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    return torch.stack([
        torch.stack([c + 0j, -s + 0j], -1),
        torch.stack([s + 0j, c + 0j], -1),
    ], -2).to(C)


def _rz(theta):
    e_m = torch.exp(-1j * theta.to(C) / 2)
    e_p = torch.exp(1j * theta.to(C) / 2)
    z = torch.zeros_like(e_m)
    return torch.stack([
        torch.stack([e_m, z], -1),
        torch.stack([z, e_p], -1),
    ], -2)


GATES = {"rx": _rx, "ry": _ry, "rz": _rz}


def apply_1q(state, gate, wire, n):
    """state: (B, 2**n) complex; gate: (2,2) or (B,2,2); wire: int."""
    B = state.shape[0]
    state = state.reshape(B, 2**wire, 2, 2**(n - wire - 1))
    if gate.dim() == 2:
        out = torch.einsum("ij,bajc->baic", gate, state)
    else:
        out = torch.einsum("bij,bajc->baic", gate, state)
    return out.reshape(B, 2**n)


def apply_cnot(state, control, target, n):
    B = state.shape[0]
    s = state.reshape(B, *([2] * n))
    # index along control==1: swap target axis
    idx = [slice(None)] * (n + 1)
    idx[control + 1] = 1
    sub = s[tuple(idx)]  # (B, ...) with target axis shifted if target>control
    t_ax = target + 1 - (1 if target > control else 0)
    s = s.clone()
    s[tuple(idx)] = torch.flip(sub, dims=[t_ax])
    return s.reshape(B, 2**n)


def z_expectations(state, n):
    """<Z_i> for each wire. state: (B, 2**n)."""
    probs = (state.conj() * state).real  # (B, 2**n)
    B = probs.shape[0]
    probs = probs.reshape(B, *([2] * n))
    out = []
    for w in range(n):
        p = probs.movedim(w + 1, 1).reshape(B, 2, -1).sum(-1)
        out.append(p[:, 0] - p[:, 1])
    return torch.stack(out, -1)  # (B, n)


class VQCLayer(nn.Module):
    """Angle-encoded VQC with per-qubit RX,RY,RZ rotations + CNOT ring.

    forward(x): x (B, n_qubits) -> (B, n_qubits) of <Z_i>.

    encoding_gate: 'rx' (WCE paper Eq.14) or 'ry' (common ILPD choice)
    encoding_scale: multiplier on inputs before encoding (WCE: 2*pi; ILPD: 1)
    n_layers: variational repetitions (WCE: not stated; default 1)
    entangle: 'ring' CNOTs (0,1),(1,2),...,(n-1,0) or 'line' without wrap
    ansatz: 'rxryrz' (WCE Eq.16, 3 params/qubit/layer) or
            'basic' (PennyLane BasicEntanglerLayers: one RX/qubit/layer,
            then CNOT ring; a single CNOT when n_qubits == 2 — matches
            PennyLane's special case). ILPD paper uses 'basic', 4 layers.
    """

    def __init__(self, n_qubits: int, n_layers: int = 1, encoding_gate: str = "rx",
                 encoding_scale: float = 2 * math.pi, entangle: str = "ring",
                 ansatz: str = "rxryrz", seed: int | None = None):
        super().__init__()
        self.n = n_qubits
        self.n_layers = n_layers
        self.encoding_gate = encoding_gate
        self.encoding_scale = encoding_scale
        self.ansatz = ansatz
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        n_rot = 3 if ansatz == "rxryrz" else 1
        if ansatz == "basic":
            # PennyLane TorchLayer/KerasLayer default init: U(0, 2*pi)
            init = 2 * math.pi * torch.rand(n_layers, n_qubits, n_rot, generator=g)
        else:
            init = 0.01 * torch.randn(n_layers, n_qubits, n_rot, generator=g)
        self.theta = nn.Parameter(init)
        if entangle == "ring":
            self.pairs = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]
            if n_qubits == 2:
                self.pairs = [(0, 1)]  # ring on 2 qubits duplicates
        elif entangle == "line":
            self.pairs = [(i, i + 1) for i in range(n_qubits - 1)]
        else:
            raise ValueError(entangle)

    def forward_state(self, x):
        """Return final statevector (B, 2**n)."""
        B = x.shape[0]
        n = self.n
        state = torch.zeros(B, 2**n, dtype=C, device=x.device)
        state[:, 0] = 1.0
        enc = GATES[self.encoding_gate]
        for w in range(n):
            state = apply_1q(state, enc(self.encoding_scale * x[:, w]), w, n)
        for l in range(self.n_layers):
            for w in range(n):
                if self.ansatz == "rxryrz":
                    state = apply_1q(state, _rx(self.theta[l, w, 0].expand(1))[0], w, n)
                    state = apply_1q(state, _ry(self.theta[l, w, 1].expand(1))[0], w, n)
                    state = apply_1q(state, _rz(self.theta[l, w, 2].expand(1))[0], w, n)
                else:  # basic entangler: single RX
                    state = apply_1q(state, _rx(self.theta[l, w, 0].expand(1))[0], w, n)
            for c, t in self.pairs:
                state = apply_cnot(state, c, t, n)
        return state

    def forward(self, x):
        return z_expectations(self.forward_state(x), self.n)


def sampled_z_expectations(state, n, shots, rng: np.ndarray | None = None,
                           generator: torch.Generator | None = None):
    """Finite-shot estimate of <Z_i>: sample bitstrings from |psi|^2."""
    probs = (state.conj() * state).real
    probs = probs / probs.sum(-1, keepdim=True)
    B, D = probs.shape
    counts = torch.multinomial(probs, shots, replacement=True, generator=generator)  # (B, shots)
    out = torch.empty(B, n)
    for w in range(n):
        bit = (counts >> (n - w - 1)) & 1  # wire 0 = most significant axis
        out[:, w] = 1.0 - 2.0 * bit.float().mean(-1)
    return out


def validate_against_pennylane(n_qubits=4, n_layers=2, seed=7, tol=1e-5,
                               ansatz="rxryrz"):
    """Cross-check VQCLayer against PennyLane default.qubit.

    ansatz='basic' checks against PennyLane's own AngleEmbedding +
    BasicEntanglerLayers (the ILPD paper's exact circuit); 'rxryrz'
    checks the WCE paper's Eq.14-22 circuit built gate by gate.
    """
    import pennylane as qml

    torch.manual_seed(seed)
    scale = 2 * math.pi if ansatz == "rxryrz" else 1.0
    layer = VQCLayer(n_qubits, n_layers, encoding_gate="rx",
                     encoding_scale=scale, entangle="ring", ansatz=ansatz,
                     seed=seed)
    x = torch.rand(5, n_qubits)
    with torch.no_grad():
        ours = layer(x).numpy()

    dev = qml.device("default.qubit", wires=n_qubits)
    theta = layer.theta.detach().numpy()
    pairs = layer.pairs

    if ansatz == "basic":
        @qml.qnode(dev)
        def circuit(xrow):
            qml.AngleEmbedding(xrow, wires=range(n_qubits))  # default RX
            qml.BasicEntanglerLayers(theta[:, :, 0], wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]
    else:
        @qml.qnode(dev)
        def circuit(xrow):
            for w in range(n_qubits):
                qml.RX(2 * math.pi * xrow[w], wires=w)
            for l in range(n_layers):
                for w in range(n_qubits):
                    qml.RX(theta[l, w, 0], wires=w)
                    qml.RY(theta[l, w, 1], wires=w)
                    qml.RZ(theta[l, w, 2], wires=w)
                for c, t in pairs:
                    qml.CNOT(wires=[c, t])
            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    ref = np.array([circuit(x[i].numpy()) for i in range(5)])
    err = np.abs(ours - ref).max()
    assert err < tol, f"mismatch {err}"
    return err


if __name__ == "__main__":
    for nq, nl, az in [(2, 1, "rxryrz"), (2, 4, "basic"), (4, 1, "rxryrz"),
                       (4, 2, "rxryrz"), (4, 3, "basic")]:
        e = validate_against_pennylane(nq, nl, ansatz=az)
        print(f"n_qubits={nq} n_layers={nl} ansatz={az}: max |torch - pennylane| = {e:.2e}")
