import matplotlib.pyplot as plt

def plot_nmse_comparison(Pt_dBm_list, nmse_dict, title="Channel Estimation Performance", save_path="combined_comparison.png"):
    plt.figure(figsize=(9, 6))
    markers = ['-d', '-s', '-o', '-^', '-v']
    colors = ['C1', 'C2', 'C0', 'C3', 'C4']
    for (name, vals), m, c in zip(nmse_dict.items(), markers, colors):
        plt.plot(Pt_dBm_list, vals, m, lw=2.5, ms=8, color=c, label=name)
    plt.xlabel('Transmit Power (dBm)', fontsize=12)
    plt.ylabel('NMSE (dB)', fontsize=12)
    plt.title(title)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Plot saved → {save_path}")