# compare_baselines.py
import numpy as np
import time
from config import (
    Pt_dBm_list, Pt_W_list, Pn_W, N_slots, Nrf, G, M, Nm, Nr,
    MC_RUNS, sigma_n, fc_GHz, ranges, Ts, doppler, delta_f, delays
)
from channel import random_alpha, make_channel, make_observation
from baselines import MSBL_Est, RGBL_Est
from plotter import plot_nmse_comparison

def compute_nmse(true, est):
    """Return NMSE in dB."""
    mse = np.linalg.norm(true - est, 'fro')**2
    norm_true = np.linalg.norm(true, 'fro')**2
    if norm_true == 0:
        return np.inf
    return 10 * np.log10(mse / norm_true)

def run_comparison():
    nmse_results = {'MSBL': [], 'RGBL': []}

    for idx, Pt_dBm in enumerate(Pt_dBm_list):
        Pt_W = Pt_W_list[idx]
        print(f"\nTransmit power: {Pt_dBm} dBm ({Pt_W:.2e} W)")

        nmse_msbl_list = []
        nmse_rgbl_list = []

        for run in range(MC_RUNS):
            # Generate random channel
            alpha = random_alpha()
            AoA_idx = np.random.randint(0, G, size=3)  # P=3 paths
            Hb, W_list = make_channel(AoA_idx, alpha)

            # Generate observations
            Y_slots = make_observation(Hb, W_list, Pt_W)
            Y = Y_slots.reshape(Nm, M)                     # (Nm, M)

            # Build measurement matrix Phi (Nm, Nr)
            Psi = np.zeros((Nm, Nr), dtype=complex)
            for n in range(N_slots):
                Psi[n*Nrf:(n+1)*Nrf, n*G:(n+1)*G] = W_list[n]
            Phi = np.sqrt(Pt_W) * Psi

            # Estimate using MSBL
            t0 = time.time()
            H_msbl = MSBL_Est(z=Y, phi=Phi, sigma_2=Pn_W, numMeas=Nm)
            t_msbl = time.time() - t0

            # Estimate using RGBL (groups = slots)
            t0 = time.time()
            H_rgbl = RGBL_Est(z=Y, phi=Phi, sigma_2=Pn_W, numMeas=Nm, numGrps=N_slots)
            t_rgbl = time.time() - t0

            # Compute NMSE
            nmse_msbl = compute_nmse(Hb, H_msbl)
            nmse_rgbl = compute_nmse(Hb, H_rgbl)

            nmse_msbl_list.append(nmse_msbl)
            nmse_rgbl_list.append(nmse_rgbl)

            print(f"  Run {run+1:2d}: MSBL NMSE = {nmse_msbl:5.2f} dB, "
                  f"RGBL NMSE = {nmse_rgbl:5.2f} dB (times: {t_msbl:.2f}s / {t_rgbl:.2f}s)")

        # Average over runs
        avg_msbl = np.mean(nmse_msbl_list)
        avg_rgbl = np.mean(nmse_rgbl_list)
        nmse_results['MSBL'].append(avg_msbl)
        nmse_results['RGBL'].append(avg_rgbl)

        print(f"  --> Avg NMSE: MSBL = {avg_msbl:.2f} dB, RGBL = {avg_rgbl:.2f} dB")

    # Plot comparison
    plot_nmse_comparison(
        Pt_dBm_list,
        nmse_results,
        title="Baseline Algorithms: MSBL vs RGBL",
        save_path="baseline_comparison.png"
    )

if __name__ == "__main__":
    run_comparison()