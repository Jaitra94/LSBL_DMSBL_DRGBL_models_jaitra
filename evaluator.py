import numpy as np
import torch
from config import device, N_slots, Nrf, G, M, Nm, Nr, Pn_W, sigma_n
from channel import make_observation
from utils import to_real_2d, to_complex_2d
from models import slot_map

def eval_lsbl(model, Hb, W_list, Pt_W):
    """Run per‑slot L‑SBL and assemble full Hb estimate."""
    model.eval()
    Hb_hat = np.zeros_like(Hb)
    lsnr = float(np.log(Pt_W / Pn_W + 1e-30))
    for n in range(N_slots):
        h_n = Hb[n * G:(n + 1) * G, :]
        scale = max(np.linalg.norm(h_n, 'fro'), 1e-15)
        noise = sigma_n * (np.random.randn(Nrf, M) + 1j * np.random.randn(Nrf, M))
        y_n = np.sqrt(Pt_W) * W_list[n] @ h_n + noise
        slot_map.set(W_list[n], Pt_W, (Pn_W / 2) / (scale ** 2))
        Yr = torch.tensor(to_real_2d(y_n / scale)[None], device=device)
        with torch.no_grad():
            Xr = model(Yr, lsnr).squeeze(0).cpu().numpy()
        Hb_hat[n * G:(n + 1) * G, :] = to_complex_2d(Xr) * scale
    return Hb_hat

def eval_deep_model(model, Hb, W_list, Pt_W):
    """Evaluate DeepMSBL or DeepRGBL."""
    model.eval()
    Psi = np.zeros((Nm, Nr), dtype=complex)
    for n in range(N_slots):
        Psi[n * Nrf:(n + 1) * Nrf, n * G:(n + 1) * G] = W_list[n]
    Phi = np.sqrt(Pt_W) * Psi
    Y_slots = make_observation(Hb, W_list, Pt_W)
    Y = Y_slots.reshape(Nm, M)
    scale = max(np.linalg.norm(Hb, 'fro'), 1e-15)
    sigma2_r = (Pn_W / 2) / (scale ** 2)
    lsnr = float(np.log(Pt_W / Pn_W + 1e-30))
    Yr = torch.tensor(to_real_2d(Y / scale)[None], dtype=torch.float32, device=device)
    Phi_torch = torch.tensor(Phi, dtype=torch.complex64, device=device)
    with torch.no_grad():
        Xr = model(Yr, Phi_torch, lsnr, sigma2=sigma2_r).squeeze(0).cpu().numpy()
    return to_complex_2d(Xr) * scale
