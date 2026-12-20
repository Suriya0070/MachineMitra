"""Turn CWRU 12 kHz drive-end vibration into the SAME features the MachineMitra ESP32 computes:
   low-pass 260 Hz + 1 kHz sampling (like MPU6050 DLPF), 256-sample windows, Hann FFT,
   32-band fingerprint, band shares (8-43 / 43-121 / 121-500 Hz), crest factor, main frequency,
   2x/3x harmonic ratio, all RELATIVE to the same machine's learned normal at the same load."""
import glob, os, sys, numpy as np, scipy.io as sio
from scipy import signal
D = sys.argv[1]; OUT = sys.argv[2]
N, FS = 256, 1000.0
win = np.hanning(N)
b, a = signal.butter(4, 260, fs=12000)
def loadsig(path):
    m = sio.loadmat(path); k = [x for x in m if x.endswith("DE_time")][0]
    x = m[k].ravel() * 9.80665                      # g -> m/s^2
    x = signal.filtfilt(b, a, x)[::12]              # 260 Hz low-pass, 12 kHz -> 1 kHz
    return x
def win_feats(w):
    w = w - w.mean(); rms = np.sqrt((w ** 2).mean()); crest = np.abs(w).max() / rms
    P = np.abs(np.fft.rfft(w * win))[:128] ** 2
    spec = np.array([np.sqrt(P[max(3, i*4):i*4+4].sum()) for i in range(32)]); spec /= np.linalg.norm(spec) + 1e-12
    lo, mi, hi = P[3:11].sum(), P[11:31].sum(), P[31:128].sum(); s = lo + mi + hi
    k = 3 + int(np.argmax(P[3:])); return rms, crest, spec, np.array([lo, mi, hi]) / s, k, P
rows = []
for load in range(4):
    nx = loadsig(os.path.join(D, f"Normal_{load}.mat"))
    W = [nx[i:i+N] for i in range(0, len(nx) - N, N)]
    half = len(W) // 2                                  # first half of normal = "learning", second half = test
    base = [win_feats(w) for w in W[:half]]
    rmsM = np.mean([f[0] for f in base]); crestM = np.mean([f[1] for f in base])
    specM = np.mean([f[2] for f in base], 0); specM /= np.linalg.norm(specM)
    bandM = np.mean([f[3] for f in base], 0); k1 = int(round(np.mean([f[4] for f in base])))
    def feat(w, label, fault, size):
        rms, crest, spec, band, k, P = win_feats(w)
        e = lambda kk: P[max(3, kk-1):kk+2].sum() if kk < 127 else 0
        harm = (e(2*k1) + e(3*k1)) / (e(k1) + 1e-12)
        rows.append([load, label, fault, size, rms / rmsM, float(spec @ specM), k / k1, crest / crestM,
                     band[0] - bandM[0], band[1] - bandM[1], band[2] - bandM[2], harm])
    for w in W[half:]: feat(w, "normal", "none", 0)
    for f in sorted(glob.glob(os.path.join(D, f"*_{load}.mat"))):
        n = os.path.basename(f)
        if n.startswith("Normal"): continue
        typ = {"IR": "bearing_inner", "B0": "bearing_ball", "OR": "bearing_outer"}[n[:2]]
        size = int(n[2:5] if n[0] != "B" else n[1:4])
        x = loadsig(f); WW = [x[i:i+N] for i in range(0, len(x) - N, N)]
        for w in WW: feat(w, typ, n.split("_")[0], size)
import csv
with open(OUT, "w", newline="") as fh:
    c = csv.writer(fh); c.writerow(["load", "label", "file", "size_mils", "vib_ratio", "match", "f_ratio", "crest_ratio", "d_lo", "d_mid", "d_hi", "harm"])
    c.writerows([[r[0], r[1], r[2], r[3]] + [round(float(v), 5) for v in r[4:]] for r in rows])
print(len(rows), "windows ->", OUT)
