import numpy as np
from config import (
    P, N_slots, G, M, Nt, Nrf, Ts, doppler, delta_f, delays, fc_GHz, ranges,
    A_mat, Q, sigma_n, device
)
from utils import to_real_2d

def random_alpha():
    return np.array([
        np.sqrt(10**(-(32.4 + 21*np.log10(r) + 20*np.log10(fc_GHz))/10) / 2)
        * (np.random.randn() + 1j * np.random.randn())
        for r in ranges
    ])

def make_channel(AoA_idx, alpha):
    """Full Hb (Nr, M) and per-slot W_n matrices."""
    Hb = np.zeros((G * N_slots, M), dtype=complex)
    W_list = []
    for p in range(P):
        for n in range(N_slots):
            for m in range(M):
                Hb[AoA_idx[p] + n * G, m] = (
                    alpha[p] *
                    np.exp(1j * 2 * np.pi * n * Ts * doppler[p]) *
                    np.exp(-1j * 2 * np.pi * m * delta_f * delays[p])
                )
    for _ in range(N_slots):
        idx = np.random.randint(0, 2**5, (Nrf, Nt))   # b=5
        W_RF = np.exp(1j * (2 * np.pi * (np.arange(1, 33) / 32))[idx]) / np.sqrt(Nt)  # Q used implicitly
        # Simplified Q: 32 phases equally spaced
        Q_vals = 2 * np.pi * (np.arange(1, 33) - 1) / 32
        W_RF = np.exp(1j * Q_vals[idx]) / np.sqrt(Nt)
        W_list.append(W_RF @ A_mat)
    return Hb, W_list

def make_observation(Hb, W_list, Pt_W):
    """Y (Nm, M) and per-slot Y_n (N_slots, Nrf, M)."""
    Y_slots = np.zeros((N_slots, Nrf, M), dtype=complex)
    for n in range(N_slots):
        h_n = Hb[n * G:(n + 1) * G, :]
        noise = sigma_n * (np.random.randn(Nrf, M) + 1j * np.random.randn(Nrf, M))
        Y_slots[n] = np.sqrt(Pt_W) * W_list[n] @ h_n + noise
    return Y_slots