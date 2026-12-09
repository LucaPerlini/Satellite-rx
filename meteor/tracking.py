import numpy as np


def qpsk_decision(x):
    """Nearest QPSK symbol (4 corners), unit average power."""
    return (np.sign(x.real) + 1j * np.sign(x.imag)) / np.sqrt(2)


def dd_carrier_tracking(symbols, alpha=0.01, beta=0.001):
    """Decision-directed carrier/phase tracking loop (PI controller)."""
    s = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))   # normalize power
    out = np.zeros_like(s)
    phase = 0.0
    freq = 0.0
    for n in range(len(s)):
        y = s[n] * np.exp(-1j * phase)       # apply current phase estimate
        out[n] = y
        d = qpsk_decision(y)                  # nearest ideal symbol
        err = np.angle(y * np.conj(d))        # phase error to that symbol
        freq += beta * err                    # integrator (tracks drift)
        phase += freq + alpha * err           # proportional + integral
    return out


def evm(symbols):
    """Error vector magnitude (%), lower is better."""
    s = symbols / np.sqrt(np.mean(np.abs(symbols) ** 2))
    d = qpsk_decision(s)
    return np.sqrt(np.mean(np.abs(s - d) ** 2)) * 100
