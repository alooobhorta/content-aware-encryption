import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

# Entropy data (from all_test_results.json - MG/MR only)
entropy_enc = {
    'Anon1': 7.527585, 'Anon2': 4.356301, 'Anon3': 7.619455,
    'Anon4': 7.601488, 'Anon5': 7.543680, 'Anon6': 7.501352,
}
entropy_orig = {
    'Anon1': 5.156597, 'Anon2': 5.704293, 'Anon3': 7.888161,
    'Anon4': 4.095275, 'Anon5': 2.656505, 'Anon6': 5.804627,
}

without2 = [v for k,v in entropy_enc.items() if k != 'Anon2']
all_enc = list(entropy_enc.values())
without2_orig = [v for k,v in entropy_orig.items() if k != 'Anon2']
all_orig = list(entropy_orig.values())

print(f"Entropy orig avg WITHOUT Anon2: {np.mean(without2_orig):.3f}")
print(f"Entropy enc avg WITHOUT Anon2: {np.mean(without2):.3f}")
print(f"Entropy orig avg WITH Anon2: {np.mean(all_orig):.3f}")
print(f"Entropy enc avg WITH Anon2: {np.mean(all_enc):.3f}")

# Correlation data (absolute values for comparison table)
corr = {
    'Anon1': (0.019321, 0.015204, 0.005042),
    'Anon2': (0.105670, 0.100338, 0.394866),
    'Anon3': (0.035451, 0.006019, 0.000001),
    'Anon4': (0.003960, 0.008979, 0.020762),
    'Anon5': (0.046984, 0.008615, 0.024994),
    'Anon6': (0.005620, 0.002613, 0.009256),
}
for include, label in [(False, "WITHOUT Anon2"), (True, "WITH Anon2")]:
    hs = [v[0] for k,v in corr.items() if include or k != 'Anon2']
    vs = [v[1] for k,v in corr.items() if include or k != 'Anon2']
    ds = [v[2] for k,v in corr.items() if include or k != 'Anon2']
    print(f"Corr avg |abs| {label}: H={np.mean(hs):.4f} V={np.mean(vs):.4f} D={np.mean(ds):.4f}")

# NPCR/UACI from supplementary results
npcr_data = {
    'Anon1': (98.944, 35.122), 'Anon2': (100.0, 48.3062),
    'Anon3': (99.1949, 34.6769), 'Anon4': (99.1385, 34.7113),
    'Anon5': (99.2398, 34.5959), 'Anon6': (99.2631, 34.2419),
}
for include, label in [(False, "WITHOUT Anon2"), (True, "WITH Anon2")]:
    ns = [v[0] for k,v in npcr_data.items() if include or k != 'Anon2']
    us = [v[1] for k,v in npcr_data.items() if include or k != 'Anon2']
    print(f"NPCR/UACI avg {label}: NPCR={np.mean(ns):.2f}% UACI={np.mean(us):.2f}%")

# PSNR/MSE averages
enc_psnr = {'Anon1': 5.4714, 'Anon2': 5.8655, 'Anon3': 4.6175,
            'Anon4': 4.7359, 'Anon5': 3.8995, 'Anon6': 4.0629}
enc_ssim = {'Anon1': 0.003278, 'Anon2': -0.001507, 'Anon3': 0.001747,
            'Anon4': 0.002593, 'Anon5': 0.001189, 'Anon6': 0.001806}
enc_mse = {'Anon1': 18447.6313, 'Anon2': 16847.2988, 'Anon3': 22456.0035,
           'Anon4': 21852.1324, 'Anon5': 26492.6949, 'Anon6': 25514.917}

for include, label in [(False, "WITHOUT Anon2"), (True, "WITH Anon2")]:
    ps = [v for k,v in enc_psnr.items() if include or k != 'Anon2']
    ss = [v for k,v in enc_ssim.items() if include or k != 'Anon2']
    ms = [v for k,v in enc_mse.items() if include or k != 'Anon2']
    print(f"PSNR/SSIM/MSE avg {label}: PSNR={np.mean(ps):.2f} SSIM={np.mean(ss):.6f} MSE={np.mean(ms):.2f}")
