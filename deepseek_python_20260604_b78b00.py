import numpy as np
import torch

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# System parameters
fc = 30e9
c = 3e8
Nt = 16
Nrf = 8
N_slots = 8
M = 16
BW = 100e6
delta_f = 60e3
Ts = 1.1 / delta_f
G = Nt               # beamspace grid size
P = 3                # number of paths
MC_RUNS = 4
b = 5
Q = 2 * np.pi * (np.arange(1, 2**b + 1) - 1) / 2**b

# Transmit power sweep
Pt_dBm_list = np.arange(0, 51, 10)
Pt_W_list = [10**((p - 30) / 10) for p in Pt_dBm_list]

# Noise parameters
NF_dB = 7
Pn_dBm = -174 + 10 * np.log10(BW) + NF_dB
Pn_W = 10**((Pn_dBm - 30) / 10)
sigma_n = np.sqrt(Pn_W / 2)

# Derived dimensions
Nr = G * N_slots      # 128
Nm = Nrf * N_slots    # 64

# Velocity, range, Doppler, delay
velocity = np.array([-10., 0., 10.])
doppler = velocity / c * fc
ranges = np.array([50., 100., 150.])
delays = ranges / c
fc_GHz = fc / 1e9

# DFT codebook (beamspace)
cosphi = 2 * np.arange(G) / G - 1
A_mat = np.exp(-1j * np.pi * np.arange(Nt)[:, None] * cosphi[None, :])   # (Nt, G)

# For deep unfolded per‑slot L‑SBL
IN_DIM = 2 * G + 2 * G + 1   # 65
HIDDEN = 128
K_LAYERS = 8