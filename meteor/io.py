import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from datetime import datetime

def to_complex(data):
    """ Wav samples with shape (N,2) -> complex: column 0 = I, column 1 = Q """
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("this is not an IQ recording: it needs 2 channels (left = I, right = Q)")
    zero = 128 if data.dtype == np.uint8 else 0    # 8-bit wavs go from 0 to 255, so 128 = zero
    return (data[:,0].astype(np.float32) - zero) +1j * (data[:,1].astype(np.float32) - zero)

def load_iq(path):
    """ Load a complex IQ recording from a stereo Wav (L=I, R=Q) """
    fs, data = wav.read(path) #data = samples with shape (N,2)
    iq = to_complex(data)
    iq /= np.max(np.abs(iq)) #normalize so the biggest sample is 1
    return fs, iq

def wav_info(path):
    """Return (sample rate, length in seconds) without loading the samples."""
    fs, data = wav.read(path, mmap=True)   # mmap = look at the file, don't load it
    return fs, len(data) / fs

def load_iq_segment(path, start_s, duration_s):
    """Like load_iq, but loads only a piece of the file: from start_s, for
    duration_s seconds. A whole 15-minute pass does not fit in memory once
    it goes through the DSP chain, so we decode it piece by piece."""
    fs, data = wav.read(path, mmap=True)   # nothing is loaded yet
    a = int(start_s * fs)
    b = int((start_s + duration_s) * fs)
    piece = data[a:b]                      # only now these samples are read
    iq = to_complex(piece)
    iq /= np.max(np.abs(iq)) + 1e-12       # normalize (+tiny value avoids /0)
    return fs, iq

def plot_spectrum(iq, fs, nfft=1 << 20): #nfft from 1 to 2^20
    """ Plot the power spectrum to see the signal band """
    n = min(len(iq), nfft)
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/fs)) #frequency axis in Hz centered in 0
    S = np.fft.fftshift(np.abs(np.fft.fft(iq[:n]))) #fft -> magnitude -> center the 0Hz bin
    plt.plot(f, 20*np.log10(S+1e-9)) #plot in dB (log scale); 1e-9 avoids log(0)
    plt.xlabel("frequency (Hz)") 
    plt.ylabel("Magnitude (dB)")
    plt.title("Received spectrum")
    plt.grid(True);
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"output/spectrum_{stamp}.png"
    plt.savefig(fname, dpi=120)
    print(f"saved {fname}")

def plot_constellation(symbols, max_pts=20000):
    """Scatter plot of complex symbols, saved to output/."""
    from datetime import datetime
    s = symbols[:max_pts]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"output/constellation_{stamp}.png"
    plt.figure(figsize=(5, 5))
    plt.scatter(s.real, s.imag, s=1, alpha=0.3)
    plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
    plt.gca().set_aspect("equal"); plt.title("Constellation")
    plt.savefig(fname, dpi=120); print(f"saved {fname}")


