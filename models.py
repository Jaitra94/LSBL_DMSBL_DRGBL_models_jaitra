import torch
import torch.nn as nn
import numpy as np
from config import device, Nrf, G, M, IN_DIM, HIDDEN

# ------------------- SlotMAP and LSBL (per‑slot) -------------------
class SlotMAP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('W', torch.zeros(2 * Nrf, 2 * G))
        self.sigma2_r = 1.0

    def set(self, Wn_complex, Pt_W, sigma2):
        Wn = np.sqrt(Pt_W) * Wn_complex
        Wr = Wn.real.astype(np.float32)
        Wi = Wn.imag.astype(np.float32)
        self.W.copy_(torch.tensor(np.block([[Wr, -Wi], [Wi, Wr]]), dtype=torch.float32))
        self.sigma2_r = float(sigma2)

    def forward(self, Y_r_b, gam_b):
        B = Y_r_b.shape[0]
        W = self.W.unsqueeze(0).expand(B, -1, -1)
        Rx = torch.diag_embed(gam_b)
        WRx = torch.bmm(W, Rx)
        S = torch.bmm(WRx, W.permute(0, 2, 1)) + self.sigma2_r * torch.eye(2 * Nrf, device=self.W.device)
        tmp = torch.linalg.solve(S, WRx)
        SiY = torch.linalg.solve(S, Y_r_b)
        Xh = gam_b.unsqueeze(-1) * (W.permute(0, 2, 1) @ SiY)
        ph = torch.clamp(gam_b - (WRx * tmp).sum(dim=1), min=1e-10)
        return Xh, ph

slot_map = SlotMAP().to(device)

class LSBLLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IN_DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(HIDDEN, 2 * G),
            nn.Softplus()
        )
        nn.init.constant_(self.net[-2].bias, 1.0)
        nn.init.xavier_uniform_(self.net[-2].weight, gain=0.1)

    def forward(self, Y_r_b, Xh_p, ph_p, log_snr):
        B = Y_r_b.shape[0]
        re = (Xh_p ** 2).mean(dim=-1)
        lsnr = torch.full((B, 1), log_snr, device=device)
        gam = self.net(torch.cat([re, ph_p, lsnr], dim=-1)) + 1e-6
        return slot_map(Y_r_b, gam)

class LSBL(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.K = K
        self.layers = nn.ModuleList([LSBLLayer() for _ in range(K)])

    def forward(self, Y_r_b, log_snr, k_stop=None):
        B = Y_r_b.shape[0]
        Xh = torch.zeros(B, 2 * G, M, device=device, dtype=torch.float32)
        ph = torch.ones(B, 2 * G, device=device, dtype=torch.float32) * 0.1
        for lyr in self.layers[:k_stop or self.K]:
            Xh, ph = lyr(Y_r_b, Xh, ph, log_snr)
        return Xh

# ------------------- DeepMSBL -------------------
def complex_to_real_matrix(Phi):
    return torch.cat([
        torch.cat([Phi.real, -Phi.imag], dim=1),
        torch.cat([Phi.imag, Phi.real], dim=1)
    ], dim=0).to(device)

class FullMAP(nn.Module):
    def __init__(self, Nm, Nr, sigma2):
        super().__init__()
        self.Nm = Nm
        self.Nr = Nr
        self.register_buffer('sigma2', torch.tensor(sigma2, dtype=torch.float32))

    def forward(self, Y_r_b, Phi, gam_b, sigma2=None):
        B = Y_r_b.shape[0]
        Phi_r = complex_to_real_matrix(Phi)
        Phi_b = Phi_r.unsqueeze(0).expand(B, -1, -1)
        Phi_t = Phi_r.T.unsqueeze(0).expand(B, -1, -1)
        Rx = torch.diag_embed(gam_b)
        PhiRx = torch.bmm(Phi_b, Rx)
        eye = torch.eye(2 * self.Nm, device=Phi_r.device)
        if sigma2 is None:
            sigma2_term = self.sigma2
        else:
            sigma2_term = torch.as_tensor(sigma2, dtype=torch.float32, device=Phi_r.device)
            if sigma2_term.ndim == 1:
                sigma2_term = sigma2_term.view(B, 1, 1)
        S = torch.bmm(PhiRx, Phi_t) + sigma2_term * eye
        tmp = torch.linalg.solve(S, PhiRx)
        SiY = torch.linalg.solve(S, Y_r_b)
        Xh = gam_b.unsqueeze(-1) * torch.bmm(Phi_t, SiY)
        ph = torch.clamp(gam_b - (PhiRx * tmp).sum(dim=1), min=1e-10)
        return Xh, ph

class DeepMSBLLayer(nn.Module):
    def __init__(self, Nm, Nr, sigma2):
        super().__init__()
        self.map = FullMAP(Nm, Nr, sigma2)
        self.net = nn.Sequential(
            nn.Linear(4 * Nr + 1, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(HIDDEN, 2 * Nr),
            nn.Softplus()
        )
        nn.init.constant_(self.net[-2].bias, 1.0)
        nn.init.xavier_uniform_(self.net[-2].weight, gain=0.1)

    def forward(self, Y_r_b, Phi, Xh_p, ph_p, log_snr, sigma2=None):
        B = Y_r_b.shape[0]
        re = (Xh_p ** 2).mean(dim=-1)
        lsnr = torch.full((B, 1), log_snr, device=device)
        gam = self.net(torch.cat([re, ph_p, lsnr], dim=-1)) + 1e-6
        return self.map(Y_r_b, Phi, gam, sigma2)

class DeepMSBL(nn.Module):
    def __init__(self, K, Nm, Nr, sigma2):
        super().__init__()
        self.K = K
        self.Nr = Nr
        self.layers = nn.ModuleList([DeepMSBLLayer(Nm, Nr, sigma2) for _ in range(K)])

    def forward(self, Y, Phi, log_snr, k_stop=None, sigma2=None):
        B = Y.shape[0]
        Xh = torch.zeros(B, 2 * self.Nr, M, device=device, dtype=torch.float32)
        ph = torch.ones(B, 2 * self.Nr, device=device, dtype=torch.float32) * 0.1
        for lyr in self.layers[:k_stop or self.K]:
            Xh, ph = lyr(Y, Phi, Xh, ph, log_snr, sigma2)
        return Xh

# ------------------- DeepRGBL -------------------
class DeepRGBLLayer(nn.Module):
    def __init__(self, Nm, Nr, GrpSize, numGrps, sigma2):
        super().__init__()
        self.Nr = Nr
        self.GrpSize = GrpSize
        self.numGrps = numGrps
        self.map = FullMAP(Nm, Nr, sigma2)
        self.net = nn.Sequential(
            nn.Linear(4 * GrpSize + 1, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(HIDDEN, 2 * GrpSize),
            nn.Softplus()
        )
        nn.init.constant_(self.net[-2].bias, 1.0)
        nn.init.xavier_uniform_(self.net[-2].weight, gain=0.1)

    def _average_slots(self, stats):
        real_stats = stats[:, :self.Nr].reshape(-1, self.numGrps, self.GrpSize)
        imag_stats = stats[:, self.Nr:].reshape(-1, self.numGrps, self.GrpSize)
        return torch.cat([real_stats.mean(dim=1), imag_stats.mean(dim=1)], dim=1)

    def _repeat_slots(self, gamma_group):
        real_gamma = gamma_group[:, :self.GrpSize].unsqueeze(1).expand(-1, self.numGrps, -1)
        imag_gamma = gamma_group[:, self.GrpSize:].unsqueeze(1).expand(-1, self.numGrps, -1)
        return torch.cat([
            real_gamma.reshape(-1, self.Nr),
            imag_gamma.reshape(-1, self.Nr)
        ], dim=1)

    def forward(self, Y_r_b, Phi, Xh_p, ph_p, log_snr, sigma2=None):
        B = Y_r_b.shape[0]
        re = self._average_slots((Xh_p ** 2).mean(dim=-1))
        ph = self._average_slots(ph_p)
        lsnr = torch.full((B, 1), log_snr, device=device)
        gamma_group = self.net(torch.cat([re, ph, lsnr], dim=-1)) + 1e-6
        gam = self._repeat_slots(gamma_group)
        return self.map(Y_r_b, Phi, gam, sigma2)

class DeepRGBL(nn.Module):
    def __init__(self, K, Nm, Nr, GrpSize, numGrps, sigma2):
        super().__init__()
        self.K = K
        self.Nr = Nr
        self.GrpSize = GrpSize
        self.numGrps = numGrps
        self.layers = nn.ModuleList([DeepRGBLLayer(Nm, Nr, GrpSize, numGrps, sigma2) for _ in range(K)])

    def forward(self, Y, Phi, log_snr, k_stop=None, sigma2=None):
        B = Y.shape[0]
        Xh = torch.zeros(B, 2 * self.Nr, M, device=device, dtype=torch.float32)
        ph = torch.ones(B, 2 * self.Nr, device=device, dtype=torch.float32) * 0.1
        for lyr in self.layers[:k_stop or self.K]:
            Xh, ph = lyr(Y, Phi, Xh, ph, log_snr, sigma2)
        return Xh
