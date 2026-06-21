import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from config import device, N_slots, G, Nrf, Nm, Nr, M, Pt_W_list, Pn_W, sigma_n, velocity, ranges
from channel import random_alpha, make_channel, make_observation
from utils import to_real_2d, nmse_loss
from models import slot_map

# ------------------- Per‑slot LSBL training utilities -------------------
def gen_batch(W_list, AoA_idx, alpha, Pt_W, slot_n, batch_size):
    """Generate batch for a single slot."""
    Yr_l, Xr_l = [], []
    sigma2_r = None
    for _ in range(batch_size):
        Hb = np.zeros((Nr, M), dtype=complex)
        for p in range(len(alpha)):
            for n in range(N_slots):
                for m in range(M):
                    Hb[AoA_idx[p] + n * G, m] = (
                        alpha[p] *
                        np.exp(1j * 2 * np.pi * n * 1.1 / 60e3 * (velocity[p] / 3e8 * 30e9)) *
                        np.exp(-1j * 2 * np.pi * m * 60e3 * (ranges[p] / 3e8))
                    )  # Simplified, but matches original logic
        h_n = Hb[slot_n * G:(slot_n + 1) * G, :]
        noise = sigma_n * (np.random.randn(Nrf, M) + 1j * np.random.randn(Nrf, M))
        y_n = np.sqrt(Pt_W) * W_list[slot_n] @ h_n + noise
        scale = max(np.linalg.norm(h_n, 'fro'), 1e-15)
        Yr_l.append(to_real_2d(y_n / scale))
        Xr_l.append(to_real_2d(h_n / scale))
        sigma2_r = (Pn_W / 2) / (scale ** 2)
    return (torch.tensor(np.array(Yr_l), dtype=torch.float32).to(device),
            torch.tensor(np.array(Xr_l), dtype=torch.float32).to(device),
            float(np.log(Pt_W / Pn_W + 1e-30)),
            sigma2_r)

def val_nmse(model, W_list, AoA_idx, alpha, Pt_W_list, k_stop, n_val=8):
    model.eval()
    total = 0.
    with torch.no_grad():
        for _ in range(n_val):
            n_s = np.random.randint(N_slots)
            Pt_W = np.random.choice(Pt_W_list)
            Yr, Xr, lsnr, sigma2_r = gen_batch(W_list, AoA_idx, alpha, Pt_W, n_s, 8)
            slot_map.set(W_list[n_s], Pt_W, sigma2_r)
            total += nmse_loss(model(Yr, lsnr, k_stop), Xr).item()
    model.train()
    return total / n_val

def train_lsbl(model, W_list, AoA_idx, alpha, R_STEPS=200, E2E_STEPS=500, BATCH=64):
    best_val = float('inf')
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    tr_h, va_h = [], []
    Pt_curriculum = [Pt_W_list[-2:], Pt_W_list]

    for stage, Pt_stage in enumerate(Pt_curriculum):
        sname = "high-SNR (40-50dBm)" if stage == 0 else "full range"
        print(f"\n  [Stage {stage+1}: {sname}]")

        for k in range(model.K):
            for p in model.parameters():
                p.requires_grad_(False)
            for p in model.layers[k].parameters(): 
                p.requires_grad_(True)
            opt1 = torch.optim.Adam(model.layers[k].parameters(), lr=1e-3, weight_decay=1e-4)
            ft_p = []
            for j in range(max(0, k-1), k+1):
                for p in model.layers[j].parameters():
                    p.requires_grad_(True)
                    ft_p.append(p)
            opt2 = torch.optim.Adam(ft_p, lr=4e-4, weight_decay=1e-4)

            best_k = float('inf')
            for ph_i, opt in enumerate([opt1, opt2], 1):
                no_imp, prev = 0, float('inf')
                for step in range(R_STEPS):
                    n_s = np.random.randint(N_slots)
                    Pt_W = np.random.choice(Pt_stage)
                    Yr, Xr, lsnr, sigma2_r = gen_batch(W_list, AoA_idx, alpha, Pt_W, n_s, BATCH)
                    slot_map.set(W_list[n_s], Pt_W, sigma2_r)
                    opt.zero_grad()
                    loss = nmse_loss(model(Yr, lsnr, k+1), Xr)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if (step + 1) % 25 == 0 or step == R_STEPS - 1:
                        vl = val_nmse(model, W_list, AoA_idx, alpha, Pt_stage, k+1)
                        tr_h.append(loss.item()); va_h.append(vl)
                        best_k = min(best_k, vl)
                        if vl >= prev:
                            no_imp += 1
                        else:
                            no_imp = 0
                        prev = vl
                        if no_imp >= 5:
                            break
            print(f"    Layer {k+1}/{model.K}  best_val={10*np.log10(best_k):+.2f} dB")

        print(f"\n    E2E fine-tune ({E2E_STEPS} steps)…")
        for p in model.parameters(): p.requires_grad_(True)
        opt_e = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, E2E_STEPS)
        pbar = tqdm(range(E2E_STEPS), desc="    e2e", ncols=65)
        for step in pbar:
            n_s = np.random.randint(N_slots)
            Pt_W = np.random.choice(Pt_stage)
            Yr, Xr, lsnr, sigma2_r = gen_batch(W_list, AoA_idx, alpha, Pt_W, n_s, BATCH)
            slot_map.set(W_list[n_s], Pt_W, sigma2_r)
            opt_e.zero_grad()
            loss = nmse_loss(model(Yr, lsnr), Xr)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_e.step(); sch.step()
            if (step + 1) % 25 == 0 or step == E2E_STEPS - 1:
                vl = val_nmse(model, W_list, AoA_idx, alpha, Pt_stage, model.K)
                tr_h.append(loss.item()); va_h.append(vl)
                pbar.set_postfix({'tr': f'{loss.item():.3f}', 'val': f'{10*np.log10(vl):+.1f}dB'})
                if vl < best_val:
                    best_val = vl
                    best_state = {k2: v2.clone() for k2, v2 in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"\n  Best val NMSE = {10*np.log10(best_val):+.2f} dB")
    return tr_h, va_h

# ------------------- Full‑channel batch generator and deep model training -------------------
def _build_hb(AoA_idx, alpha):
    Hb = np.zeros((Nr, M), dtype=complex)
    for p in range(len(alpha)):
        for n in range(N_slots):
            for m in range(M):
                Hb[AoA_idx[p] + n * G, m] = (
                    alpha[p] *
                    np.exp(1j * 2 * np.pi * n * 1.1 / 60e3 * (velocity[p] / 3e8 * 30e9)) *
                    np.exp(-1j * 2 * np.pi * m * 60e3 * (ranges[p] / 3e8))
                )
    return Hb

def gen_full_batch(W_list, AoA_idx, alpha, Pt_W, batch_size, randomize_channel=False):
    Yr_list, Xr_list, sigma2_list = [], [], []
    for _ in range(batch_size):
        if randomize_channel:
            AoA_use = np.random.choice(G, len(alpha), replace=False)
            alpha_use = random_alpha()
        else:
            AoA_use = AoA_idx
            alpha_use = alpha
        Hb = _build_hb(AoA_use, alpha_use)
        Y_slots = make_observation(Hb, W_list, Pt_W)
        Y = Y_slots.reshape(Nm, M)
        scale = max(np.linalg.norm(Hb, 'fro'), 1e-15)
        Yr_list.append(to_real_2d(Y / scale))
        Xr_list.append(to_real_2d(Hb / scale))
        sigma2_list.append((Pn_W / 2) / (scale ** 2))
    return (torch.tensor(np.array(Yr_list), dtype=torch.float32).to(device),
            torch.tensor(np.array(Xr_list), dtype=torch.float32).to(device),
            float(np.log(Pt_W / Pn_W + 1e-30)),
            torch.tensor(sigma2_list, dtype=torch.float32, device=device))

def train_deep_model(model, W_list, AoA_idx, alpha, Pt_curriculum, model_name,
                     R_STEPS=200, E2E_STEPS=500, BATCH=64, randomize_sensing=True):
    best_val = float('inf')
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    tr_h, va_h = [], []
    for stage, Pt_stage in enumerate(Pt_curriculum):
        print(f"\n  [Stage {stage+1}: {model_name}]")
        for k in range(model.K):
            for p in model.parameters(): p.requires_grad_(False)
            for p in model.layers[k].parameters(): p.requires_grad_(True)
            opt1 = torch.optim.Adam(model.layers[k].parameters(), lr=1e-3, weight_decay=1e-4)
            ft_p = []
            for j in range(max(0, k-1), k+1):
                for p in model.layers[j].parameters():
                    p.requires_grad_(True); ft_p.append(p)
            opt2 = torch.optim.Adam(ft_p, lr=4e-4, weight_decay=1e-4)
            best_k = float('inf')
            for ph_i, opt in enumerate([opt1, opt2], 1):
                no_imp, prev = 0, float('inf')
                for step in range(R_STEPS):
                    Pt_W = np.random.choice(Pt_stage)
                    W_train = make_channel(AoA_idx, alpha)[1] if randomize_sensing else W_list
                    Yr, Xr, lsnr, sigma2_r = gen_full_batch(W_train, AoA_idx, alpha, Pt_W, BATCH)
                    Psi = np.zeros((Nm, Nr), dtype=complex)
                    for n in range(N_slots):
                        Psi[n * Nrf:(n + 1) * Nrf, n * G:(n + 1) * G] = W_train[n]
                    Phi = np.sqrt(Pt_W) * Psi
                    Phi_torch = torch.tensor(Phi, dtype=torch.complex64).to(device)
                    opt.zero_grad()
                    out_real = model(Yr, Phi_torch, lsnr, k+1, sigma2_r)
                    loss = nmse_loss(out_real, Xr)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if (step + 1) % 25 == 0:
                        model.eval()
                        with torch.no_grad():
                            W_val = make_channel(AoA_idx, alpha)[1] if randomize_sensing else W_list
                            Yr_v, Xr_v, lsnr_v, sigma2_v = gen_full_batch(W_val, AoA_idx, alpha, Pt_W, 8)
                            Psi_v = np.zeros((Nm, Nr), dtype=complex)
                            for n in range(N_slots):
                                Psi_v[n * Nrf:(n + 1) * Nrf, n * G:(n + 1) * G] = W_val[n]
                            Phi_v = np.sqrt(Pt_W) * Psi_v
                            Phi_v_torch = torch.tensor(Phi_v, dtype=torch.complex64).to(device)
                            vl = nmse_loss(model(Yr_v, Phi_v_torch, lsnr_v, k+1, sigma2_v), Xr_v).item()
                        model.train()
                        tr_h.append(loss.item()); va_h.append(vl)
                        best_k = min(best_k, vl)
                        if vl >= prev:
                            no_imp += 1
                        else:
                            no_imp = 0
                        prev = vl
                        if no_imp >= 5:
                            break
            print(f"    Layer {k+1}/{model.K} best_val={10*np.log10(best_k):+.2f} dB")
        print(f"\n    E2E fine‑tune ({E2E_STEPS} steps)…")
        for p in model.parameters(): p.requires_grad_(True)
        opt_e = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, E2E_STEPS)
        pbar = tqdm(range(E2E_STEPS), desc="    e2e", ncols=65)
        for step in pbar:
            Pt_W = np.random.choice(Pt_stage)
            W_train = make_channel(AoA_idx, alpha)[1] if randomize_sensing else W_list
            Yr, Xr, lsnr, sigma2_r = gen_full_batch(W_train, AoA_idx, alpha, Pt_W, BATCH)
            Psi = np.zeros((Nm, Nr), dtype=complex)
            for n in range(N_slots):
                Psi[n * Nrf:(n + 1) * Nrf, n * G:(n + 1) * G] = W_train[n]
            Phi = np.sqrt(Pt_W) * Psi
            Phi_torch = torch.tensor(Phi, dtype=torch.complex64).to(device)
            opt_e.zero_grad()
            out_real = model(Yr, Phi_torch, lsnr, sigma2=sigma2_r)
            loss = nmse_loss(out_real, Xr)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_e.step(); sch.step()
            if (step + 1) % 25 == 0:
                model.eval()
                with torch.no_grad():
                    W_val = make_channel(AoA_idx, alpha)[1] if randomize_sensing else W_list
                    Yr_v, Xr_v, lsnr_v, sigma2_v = gen_full_batch(W_val, AoA_idx, alpha, Pt_W, 8)
                    Psi_v = np.zeros((Nm, Nr), dtype=complex)
                    for n in range(N_slots):
                        Psi_v[n * Nrf:(n + 1) * Nrf, n * G:(n + 1) * G] = W_val[n]
                    Phi_v = np.sqrt(Pt_W) * Psi_v
                    Phi_v_torch = torch.tensor(Phi_v, dtype=torch.complex64).to(device)
                    vl = nmse_loss(model(Yr_v, Phi_v_torch, lsnr_v, sigma2=sigma2_v), Xr_v).item()
                model.train()
                tr_h.append(loss.item()); va_h.append(vl)
                pbar.set_postfix({'tr': f'{loss.item():.3f}', 'val': f'{10*np.log10(vl):+.1f}dB'})
                if vl < best_val:
                    best_val = vl
                    best_state = {k2: v2.clone() for k2, v2 in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"  Best val NMSE = {10*np.log10(best_val):+.2f} dB")
    return tr_h, va_h
