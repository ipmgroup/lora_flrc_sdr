"""LoRa short interleaver and shared packet synchronizer."""

import binascii
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve

BWS = (
    31250,
    41667,
    62500,
    83340,
    101563,
    125000,
    203000,
    250000,
    406000,
    500000,
    812000,
    1000000,
)
RATES = (260, 325, 520, 650, 1040, 1300, 2080, 2600)


def whiten(d):
    s = 255
    out = bytearray()
    for b in d:
        out.append(b ^ s)
        s = ((s << 1) & 255) | ((s & 0xB8).bit_count() & 1)
    return bytes(out)


def crc_lora(d):
    v = binascii.crc_hqx(d[:-2], 0) ^ int.from_bytes(d[-2:], "big")
    return v.to_bytes(2, "little")


def header(n, cr):
    v = (n << 4) | (2 * cr + 1)
    c = 0
    for mask in (0xF00, 0x8E1, 0x49A, 0x257, 0x12F):
        c = 2 * c + ((v & mask).bit_count() & 1)
    return np.array([n >> 4, n & 15, v & 15, c >> 4, c & 15])


@lru_cache(None)
def words(cr):
    masks = [1, 2, 4, 8] + ([15] if cr == 1 else [7, 14, 11, 13][:cr])
    return np.array([[(v & m).bit_count() & 1 for m in masks] for v in range(16)])


def interleave(nib, sf, width, cr):
    code = words(cr)[nib].reshape(-1, width, 4 + cr)
    g = np.stack(
        [
            np.roll(code[:, :, i], -i, 1) @ (1 << np.arange(width))
            for i in range(4 + cr)
        ],
        1,
    ).ravel()
    for p in (1, 2, 4, 8):
        g ^= g >> p
    return ((g << (sf - width)) + 1) % (1 << sf)


def deinterleave(power, sf, width, cr):
    k = np.arange(1 << width)
    gray = k ^ (k >> 1)
    bins = ((k << (sf - width)) + 1) % (1 << sf)
    p = power[:, bins]
    ll = []
    for j in range(width):
        mask = (gray >> j) & 1
        ll.append(p[:, mask == 1].max(1) - p[:, mask == 0].max(1))
    ll = np.array(ll).T.reshape(-1, 4 + cr, width)
    soft = np.stack([np.roll(ll[:, i], i, 1) for i in range(4 + cr)], 2)
    return (soft @ words(cr).T).argmax(2).ravel()


class CSS:
    def __init__(self, sf=7, bw=1000000, cr=1, os=4, sync=0x12):
        if sf not in range(5, 13) or bw not in BWS or cr not in range(1, 5) or os < 2:
            raise ValueError("CSS parameters")
        self.sf, self.bw, self.cr, self.os = sf, bw, cr, os
        self.fs = bw * os
        self.m = 1 << sf
        self.L = self.m * os
        self.h = sf if sf <= 6 else sf - 2
        self.width = sf - 2 * int(
            sf >= 11 and bw not in (500000, 1000000) and not (sf == 11 and bw == 250000)
        )
        self.pre = 12 if sf <= 6 else 8
        t = np.arange(self.L) / self.L
        self.up = np.exp(1j * np.pi * self.m * (t * t - t))
        self.fft = np.fft.fft(self.up).conj()
        self.start = np.r_[
            np.tile(self.up, self.pre),
            self.chirps(np.array([sync >> 4, sync & 15]) * 8),
            np.tile(self.up.conj(), 5)[
                : (4 if sf <= 6 else 2) * self.L + self.L // 4 - os
            ],
        ]

    def chirps(self, ids):
        # Cyclic frequency shifts with phase reset at the symbol boundary.
        shift = (ids * self.os) % self.L
        return (
            self.up[(shift[:, None] + np.arange(self.L)) % self.L]
            * self.up[shift, None].conj()
        ).ravel()

    def encode(self, d):
        if not 1 <= len(d) <= 255:
            raise ValueError("length")
        payload = np.frombuffer(whiten(d) + crc_lora(d), "u1")
        nib = np.r_[
            header(len(d), self.cr), np.stack([payload & 15, payload >> 4], 1).ravel()
        ]
        a = nib[self.h :]
        a = np.pad(a, (0, -len(a) % self.width), constant_values=15)
        return np.r_[
            interleave(nib[: self.h], self.sf, self.h, 4),
            interleave(a, self.sf, self.width, self.cr),
        ]

    def tx(self, d):
        return np.r_[self.start, self.chirps(self.encode(d))]

    def rx(self, x):
        # Noncoherent combination of the known sync sequence. Estimate fractional CFO from upchirps.
        L = self.L
        z = np.zeros(
            min(len(x) - len(self.start) - getattr(self, "symbols", 8) * L, 1024) + 1
        )
        if len(z) < 1:
            raise ValueError("short")
        for i in range(self.pre + 4):
            v = x[i * L : i * L + L + len(z) - 1]
            ref = self.start[i * L : (i + 1) * L]
            z += abs(fftconvolve(v, ref[::-1].conj(), "valid")) ** 2
        start = z.argmax()
        y = x[start:]
        p = y[: self.pre * L].reshape(-1, L) @ self.up.conj()
        step = np.angle(np.vdot(p[:-1], p[1:]))
        if np.mean(abs(p) ** 2) <= 3 * L * np.mean(abs(y[: self.pre * L]) ** 2):
            raise ValueError("preamble")
        if min(
            abs(np.vdot(self.start[i * L : (i + 1) * L], y[i * L : (i + 1) * L]))
            for i in (self.pre, self.pre + 1)
        ) ** 2 < 2 * L * np.mean(abs(y) ** 2):
            raise ValueError("sync")
        # LR2021 captures can start data one chip later than the ToA numerator.
        # Try both alignments, accepting only a checked header and payload CRC.
        for delta in (0, self.os):
            try:
                return self._data(y[len(self.start) + delta :], step)
            except ValueError as ex:
                if delta == 0:
                    first_error = ex
        raise first_error

    def _data(self, a, step):
        L = self.L
        if len(a) < getattr(self, "symbols", 8) * L:
            raise ValueError("short")
        a = a[: len(a) // L * L].reshape(-1, L) * np.exp(-1j * step * np.arange(L) / L)
        corr = abs(np.fft.ifft(np.fft.fft(a) * self.fft)) ** 2
        # Blind sub-chip timing track: payload shifts are multiples of os.
        # Average residual peak positions before unwrapping the common drift.
        peak = corr.argmax(1)
        j = np.arange(len(a))
        left = corr[j, peak - 1]
        mid = corr[j, peak]
        right = corr[j, (peak + 1) % L]
        frac = 0.5 * (right - left) / np.maximum(2 * mid - left - right, 1e-12)
        ph = np.exp(2j * np.pi * (peak + frac) / self.os)
        mean = gaussian_filter1d(ph, 5, mode="reflect")
        drift = np.unwrap(np.angle(mean)) * self.os / (2 * np.pi)
        offset = np.rint(drift).astype(int)
        power = corr[j[:, None], (offset[:, None] - np.arange(self.m) * self.os) % L]
        if getattr(self, "hard", False):
            power = (power == power.max(1, keepdims=True)).astype(float)
        return self.unpack(power)

    def unpack(self, power):
        h = deinterleave(power[:8], self.sf, self.h, 4)
        n = int(16 * h[0] + h[1])
        cr = int(h[2] >> 1)
        if not n or cr not in range(1, 5) or not np.array_equal(h[:5], header(n, cr)):
            raise ValueError("header")
        size = ((2 * n + 9 - self.h + self.width - 1) // self.width) * (4 + cr)
        if len(power) < 8 + size:
            raise ValueError("short")
        a = np.r_[h[5:], deinterleave(power[8 : 8 + size], self.sf, self.width, cr)][
            : 2 * n + 4
        ]
        raw = (a[::2] + 16 * a[1::2]).astype("u1").tobytes()
        d = whiten(raw[:-2])
        if crc_lora(d) != raw[-2:]:
            raise ValueError("crc")
        return d
