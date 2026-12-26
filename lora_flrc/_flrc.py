import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve, resample_poly

from ._fec import viterbi, words

RATES = (260, 325, 520, 650, 1040, 1300, 2080, 2600)
CODES = {"1/2": 6, "2/3": 8, "3/4": 9, "none": 12}


def crc16(data):
    # Effective parameters for fixed-length frames, programmed sync 930b51de.
    v = 0x5B01
    for b in data:
        v ^= b << 8
        for _ in range(8):
            v = ((v << 1) ^ (0x755B if v & 0x8000 else 0)) & 65535
    return v.to_bytes(2, "big")


def coded(d):
    return words[
        np.convolve(np.unpackbits(np.frombuffer(d, "u1")), 1 << np.arange(7))
    ].ravel()


def decode(ll, fc, n):
    if fc == 12:
        return np.packbits(ll[85:] > 0).tobytes(), 0
    mask = np.resize(
        {6: [1, 1], 8: [1, 1, 1, 0], 9: [1, 1, 1, 0, 0, 1]}[fc], 2 * (8 * n + 6)
    ).astype(bool)
    z = np.zeros(len(mask))
    z[mask] = ll[85 : 85 + mask.sum()]
    d = viterbi(z)
    return d, int(np.sum((z[mask] > 0) != coded(d)[mask]))


def detect(y, j, br, ref):
    fs = br * 8000
    v = y[j : j + 641 * 8]
    m = 65536
    power = abs(np.fft.fft(v * v, m)) ** 2
    bins = np.arange(-round(40000 * 2 * m / fs), round(40000 * 2 * m / fs) + 1)
    k = bins[np.argmax(power[bins + m // 16] + power[bins - m // 16])]
    hz = k * fs / (2 * m)
    y = y * np.exp(-2j * np.pi * hz * np.arange(len(y)) / fs)
    # full preamble plus known sync; account for unknown initial polarity
    candidates = []
    for polarity in (1, -1):
        r = (ref if polarity == 1 else ref.conj())[8:-8]
        v = abs(fftconvolve(y, r[::-1].conj(), "valid"))
        i = v.argmax() - 8
        candidates.append((v[i + 8] / len(r), i, polarity))
    peak, i, pol = max(candidates)
    return y, i, hz, pol, peak


def soft(y, t, count, pre, smooth):
    q = y[t : t + 8 * count]
    h = np.cos(np.pi * np.arange(-7, 8) / 16)
    idx = np.arange(1, count + 1)
    b = (
        np.convolve(np.r_[0, q], h, "same")[8::8]
        * (-1j) ** (idx % 4)
        * (1 - 2 * (idx // 2 % 2))
    )
    theta = 0.5 * np.unwrap(np.angle(gaussian_filter1d(b**2, smooth)))
    ll = (b * np.exp(-1j * theta)).real
    ll *= np.sign(ll[:85] @ (2 * pre - 1))
    return ll


class FLRC:
    fs = 8000000

    def __init__(self, br=520, cr="1/2", size=32, *, sync=0x930B51DE, bt=0.5, crc=True):
        if (
            br not in RATES
            or cr not in CODES
            or not 1 <= size <= 255
            or bt not in (0.5, 1)
            or not 0 <= sync < 2**32
        ):
            raise ValueError("FLRC parameters")
        self.br, self.cr, self.size, self.crc = br, cr, size, crc
        self.fc = CODES[cr]
        self.n = size + 2 * crc
        self.count = 85 + math.ceil((8 * self.n + 6 * (self.fc != 12)) * 12 / self.fc)
        self.sigma = 4 * np.sqrt(np.log(2)) / (np.pi * bt)
        self.pre = np.r_[
            np.tile([1, 0], 16),
            list(map(int, "111100100110100100101")),
            np.unpackbits(np.frombuffer(sync.to_bytes(4, "big"), "u1")),
        ]
        self.ref = self._wave(self.pre)

    def _wave(self, b):
        raw = b ^ np.r_[0, b[:-1]] ^ (np.arange(len(b)) % 2)
        f = gaussian_filter1d(np.repeat(1.0 - 2 * raw, 8), self.sigma, mode="nearest")
        return np.exp(1j * np.cumsum(f) * np.pi / 16)

    def tx(self, data):
        if len(data) != self.size:
            raise ValueError("fixed length")
        d = data + crc16(data) if self.crc else data
        fc = self.fc
        if fc == 12:
            bits = np.unpackbits(np.frombuffer(d, "u1"))
        else:
            u = coded(d)
            bits = u[
                np.resize(
                    {6: [1, 1], 8: [1, 1, 1, 0], 9: [1, 1, 1, 0, 0, 1]}[fc], len(u)
                ).astype(bool)
            ]
        return resample_poly(self._wave(np.r_[self.pre, bits]), 1000, self.br)

    def rx(self, x):
        br = self.br
        length = round(self.count * 8000 / br)
        if len(x) < length or not np.any(x):
            raise ValueError("short or empty")
        v = np.cumsum(np.r_[0.0, abs(x) ** 2])
        i = int((v[length:] - v[:-length]).argmax())
        a = max(0, i - 4096)
        j = round((i - a) * br / 1000)
        y = resample_poly(x[a : i + length + 4096], br, 1000)
        y, t, _, pol, _ = detect(y, j, br, self.ref)
        if pol == -1:
            y = y.conj()
        for delta in (0, -1, 1):
            k = t + delta
            if k < 0 or k + 8 * self.count > len(y):
                continue
            for sm in (20, 40):
                ll = soft(y, k, self.count, self.pre, sm)
                if np.count_nonzero((ll[53:85] > 0) != self.pre[53:]) > 4:
                    continue
                d, _ = decode(ll, self.fc, self.n)
                if not self.crc:
                    return d
                if crc16(d[:-2]) == d[-2:]:
                    return d[:-2]
        raise ValueError("sync or CRC")
