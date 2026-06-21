import numpy as np
import torch
from config import (
    Pt_dBm_list, Pt_W_list, MC_RUNS, G, P, N_slots, M, Nm, Nr, Nrf, Pn_W,
    device, sigma_n) 
from channel import random_alpha, make_channel, make_observation

from baselines import MSBL_Est, RGBL_Est
from models import LSBL, DeepMSBL, DeepRGBL
from trainer import train_lsbl, train_deep_model
from evaluator import eval_lsbl, eval_deep_model
from utils import nmse_frob
from plotter import plot_nmse_comparison

def main():
    # Storage for all methods
    NMSE_msbl = np.zeros((len(Pt_dBm_list), MC_RUNS))
    NMSE_rgbl = np.zeros((len(Pt_dBm_list), MC_RUNS))
    NMSE_lsbl = np.zeros((len(Pt_dBm_list), MC_RUNS))
    NMSE_dmsbl = np.zeros((len(Pt_dBm_list), MC_RUNS))
    NMSE_drgbl = np.zeros((len(Pt_dBm_list), MC_RUNS))

    for mc in range(MC_RUNS):
        print(f"\n{'='*55}\nMC Run {mc+1}/{MC_RUNS}\n{'='*55}")
        np.random.seed(mc)
        torch.manual_seed(mc)

        AoA_idx = np.random.choice(G, P, replace=False)
        alpha = random_alpha()
        Hb, W_list = make_channel(AoA_idx, alpha) #This channel is for evaluation

        # Train per‑slot L‑SBL
        model_lsbl = LSBL(K=8).to(device)
        train_lsbl(model_lsbl, W_list, AoA_idx, alpha, R_STEPS=200, E2E_STEPS=500, BATCH=64)
        model_lsbl.eval()

        # Train DeepMSBL
        model_dmsbl = DeepMSBL(K=8, Nm=Nm, Nr=Nr, sigma2=Pn_W/2).to(device)
        train_deep_model(model_dmsbl, W_list, AoA_idx, alpha,
                         [Pt_W_list[-2:], Pt_W_list], "DeepMSBL")
        model_dmsbl.eval()

        # Train DeepRGBL
        model_drgbl = DeepRGBL(K=8, Nm=Nm, Nr=Nr, GrpSize=G, numGrps=N_slots, sigma2=Pn_W/2).to(device)
        train_deep_model(model_drgbl, W_list, AoA_idx, alpha,
                         [Pt_W_list[-2:], Pt_W_list], "DeepRGBL")
        model_drgbl.eval()

        # Power sweep evaluation
        print("\nPower sweep:")
        for si, (Pt_dBm, Pt_W) in enumerate(zip(Pt_dBm_list, Pt_W_list)):
            # Keep the sensing matrices fixed after training so learned models
            # and baselines are evaluated on the same measurement operator.
            Psi = np.zeros((Nm, Nr), dtype=complex)
            for n in range(N_slots):
                Psi[n * Nrf:(n + 1) * Nrf, n * G:(n + 1) * G] = W_list[n]
            Phi_eff = np.sqrt(Pt_W) * Psi
            Y_slots = make_observation(Hb, W_list, Pt_W)
            Y_flat = Y_slots.reshape(Nm, M)

            Hb_msbl = MSBL_Est(Y_flat, Phi_eff, Pn_W, N_slots * M)
            NMSE_msbl[si, mc] = nmse_frob(Hb, Hb_msbl)

            Hb_rgbl = RGBL_Est(Y_flat, Phi_eff, Pn_W, M, N_slots)
            NMSE_rgbl[si, mc] = nmse_frob(Hb, Hb_rgbl)

            Hb_lsbl = eval_lsbl(model_lsbl, Hb, W_list, Pt_W)
            NMSE_lsbl[si, mc] = nmse_frob(Hb, Hb_lsbl)

            Hb_dmsbl = eval_deep_model(model_dmsbl, Hb, W_list, Pt_W)
            NMSE_dmsbl[si, mc] = nmse_frob(Hb, Hb_dmsbl)

            Hb_drgbl = eval_deep_model(model_drgbl, Hb, W_list, Pt_W)
            NMSE_drgbl[si, mc] = nmse_frob(Hb, Hb_drgbl)

            print(f"  Pt={Pt_dBm:2d}dBm | MSBL {10*np.log10(NMSE_msbl[si,mc]):+5.1f}dB "
                  f"RGBL {10*np.log10(NMSE_rgbl[si,mc]):+5.1f}dB "
                  f"L‑SBL {10*np.log10(NMSE_lsbl[si,mc]):+5.1f}dB "
                  f"D‑MSBL {10*np.log10(NMSE_dmsbl[si,mc]):+5.1f}dB "
                  f"D‑RGBL {10*np.log10(NMSE_drgbl[si,mc]):+5.1f}dB")

    # Average results and plot
    nmse_avg = {
        'MSBL': 10 * np.log10(NMSE_msbl.mean(1)),
        'RGBL': 10 * np.log10(NMSE_rgbl.mean(1)),
        'L‑SBL': 10 * np.log10(NMSE_lsbl.mean(1)),
        'DeepMSBL': 10 * np.log10(NMSE_dmsbl.mean(1)),
        'DeepRGBL': 10 * np.log10(NMSE_drgbl.mean(1))
    }
    plot_nmse_comparison(Pt_dBm_list, nmse_avg)

if __name__ == "__main__":
    main()
