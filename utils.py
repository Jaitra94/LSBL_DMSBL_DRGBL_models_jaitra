import numpy as np
import torch

def to_real_2d(Z):
    """Complex (a,b) → float32 (2a, b)."""
    return np.vstack([Z.real, Z.imag]).astype(np.float32)

def to_complex_2d(Zr):
    h = Zr.shape[0] // 2
    return Zr[:h] + 1j * Zr[h:]

def nmse_frob(H_true, H_hat):
    return np.linalg.norm(H_true - H_hat, 'fro')**2 / np.linalg.norm(H_true, 'fro')**2

def nmse_loss(pred, true):
    num = (pred - true).pow(2).sum(dim=[1, 2])
    den = true.pow(2).sum(dim=[1, 2]) + 1e-10
    return (num / den).mean()

def mutual_coherence(A):
    M, N = A.shape
    if N < 2:
        return 0.0
    col_norms = np.sqrt(np.sum(A * np.conj(A), axis=0))
    nA = A / col_norms[np.newaxis, :]
    Gmat = np.abs(nA.conj().T @ nA)
    return np.max(np.triu(Gmat, k=1))

def complex_to_real_block(Z):
    """Z: complex (B, N, M) -> real block (B, 2N, M) stacking real and imag."""
    return torch.cat([Z.real, Z.imag], dim=1)

def real_to_complex_block(Zr):
    N = Zr.shape[1] // 2
    return Zr[:, :N] + 1j * Zr[:, N:]