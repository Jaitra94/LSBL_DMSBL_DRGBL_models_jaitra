import numpy as np

def MSBL_Est(z, phi, sigma_2, numMeas):
    _, M = phi.shape
    Gamma = np.eye(M, dtype=complex)
    for _ in range(50):
        Sigma = np.linalg.inv((1.0 / sigma_2) * (phi.conj().T @ phi) + np.linalg.inv(Gamma))
        mu = (1.0 / sigma_2) * Sigma @ phi.conj().T @ z
        diag_Sigma = np.real(np.diag(Sigma))
        row_energy = (1.0 / numMeas) * np.sum(np.abs(mu)**2, axis=1)
        Gamma = np.diag(diag_Sigma + row_energy)
    return mu

def RGBL_Est(z, phi, sigma_2, numMeas, numGrps):
    _, M = phi.shape
    GrpSize = M // numGrps
    Gamma1 = np.eye(GrpSize, dtype=complex)
    for _ in range(50):
        Gamma = np.kron(np.eye(numGrps), Gamma1)
        Sigma = np.linalg.inv((1.0 / sigma_2) * (phi.conj().T @ phi) + np.linalg.inv(Gamma))
        mu = (1.0 / sigma_2) * Sigma @ phi.conj().T @ z
        diag_Sigma = np.real(np.diag(Sigma))
        row_energy = (1.0 / numMeas) * np.sum(np.abs(mu)**2, axis=1)
        GammaTemp = diag_Sigma + row_energy
        GammaTemp_mat = GammaTemp.reshape(GrpSize, numGrps, order='F')
        gamma1_diag = (1.0 / numGrps) * np.sum(GammaTemp_mat, axis=1)
        Gamma1 = np.diag(gamma1_diag)
    return mu