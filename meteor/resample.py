import numpy as np
from math import gcd
from scipy.signal import resample_poly, fftconvolve

def rrc_taps(sps, span, beta):
    """ RRC taps. span = length in symbols, beta = roll-off """
    N = span * sps
    t = (np.arange(N+1)- N/2) / sps
    taps = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-8: 
            taps[i] = 1 - beta + 4*beta / np.pi
        elif beta > 0 and abs(abs(ti) -1 / (4*beta)) < 1e-8:   # special point t = +-1/(4*beta)
            taps[i] = (beta / np.sqrt(2))*((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + \
                (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + \
                  4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            taps[i] = num / den
    taps /= np.sqrt(np.sum(taps ** 2))   
    return taps                         

def resample_to_sps(iq, fs, symbol_rate, out_sps):
    """Resample to exactly out_sps samples per symbol """
    target_fs = int(symbol_rate * out_sps)
    g = gcd(target_fs, int (fs))
    up, down = target_fs // g, int(fs) // g
    return resample_poly(iq, up, down), target_fs

def matched_filter(iq, sps, beta=0.6, span=16):
    """Apply RRC matche filter"""
    taps = rrc_taps(sps, span, beta)
    return fftconvolve(iq, taps, mode='same')