"""LR2021 LI explicit CRC16."""

import binascii
from functools import lru_cache

import numpy as np

from ._css import CSS, crc_lora, deinterleave, header, interleave, whiten, words
from ._fec import viterbi
from ._fec import words as convwords


def nibbles(d):
    x = np.frombuffer(d, "u1")
    return np.stack((x & 15, x >> 4), axis=1).ravel()


def li_header(n, c):
    h = header(n, c % 8)
    if c >= 8:
        h[3:] ^= [4, 14]
    return h


@lru_cache(512)
def permutation(c, n):
    # Indices into paired K=7 outputs, including two zero pad pairs.
    length = (n + 3) * 8
    if c == 8:
        return np.concatenate(
            [
                np.arange(2 * j + t, 2 * length, 16)
                for j in range(8)
                for t in range(2 - j % 2)
            ]
        )
    if length % 13 == 0:
        return np.arange(2 * length).reshape(-1, 13, 2).transpose(1, 2, 0).ravel()
    v = np.arange(length) * 13 % length
    return np.r_[2 * v, 2 * v + 1]


class CSSLong(CSS):
    def __init__(self, sf=7, bw=1000000, cr=5, os=4, sync=0x12):
        if cr not in range(5, 10):
            raise ValueError("LI coding")
        super().__init__(sf, bw, 1, os, sync)
        self.cr = cr
        self.den = {5: 5, 6: 6, 7: 8, 8: 6, 9: 8}[cr]
        self.H = (self.h - 5) // 2

    def check(self, d):
        return (
            crc_lora(d)
            if self.cr < 8
            else binascii.crc_hqx(d, 0xCD05).to_bytes(2, "little")
        )

    def encode(self, d):
        if not 1 <= len(d) <= 253:
            raise ValueError("LI length")
        h = min(self.H, len(d))
        crc = self.check(d)
        prefix = np.r_[
            li_header(len(d), self.cr), nibbles(whiten(d) + crc)[: self.h - 5]
        ]
        first = interleave(prefix, self.sf, self.h, 4)
        raw = whiten(d[h:]) + crc
        if self.cr < 8:
            planes = words(self.den - 4)[nibbles(raw)].T
            bits = planes.ravel()
            pad = np.roll(planes, -1, axis=1).ravel()
        else:
            u = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little")
            encoded = np.pad(
                convwords[np.convolve(u, 1 << np.arange(7))], ((0, 2), (0, 0))
            )
            perm = permutation(self.cr, len(d) - h)
            bits = encoded.ravel()[perm]
            pad = (
                np.roll(bits, -1)
                if self.cr == 8 or len(encoded) % 13 == 0
                else np.roll(encoded, -1, axis=0).ravel()[perm]
            )
        bits = np.r_[bits, pad[: (-len(bits)) % self.width]]
        v = bits.reshape(-1, self.width) @ (1 << np.arange(self.width))
        for p in (1, 2, 4, 8):
            v ^= v >> p
        return np.r_[first, ((v << (self.sf - self.width)) + 1) % self.m]

    def unpack(self, power):
        if len(power) < 8:
            raise ValueError("short header")
        h = deinterleave(power[:8], self.sf, self.h, 4)
        n = int(16 * h[0] + h[1])
        c = self.cr
        if not 1 <= n <= 253 or not np.array_equal(h[:5], li_header(n, c)):
            raise ValueError("header")
        take = min(self.H, n)
        remaining = n - take
        count = 2 * (remaining + 2 + (c >= 8)) * self.den
        ns = (count + self.width - 1) // self.width
        if len(power) < 8 + ns:
            raise ValueError("short")
        bins = np.arange(1 << self.width)
        gray = bins ^ (bins >> 1)
        v = power[8 : 8 + ns, ((bins << (self.sf - self.width)) + 1) % self.m]
        soft = []
        for j in range(self.width):
            mask = ((gray >> j) & 1).astype(bool)
            soft.append(v[:, mask].max(1) - v[:, ~mask].max(1))
        ll = np.array(soft).T.ravel()[:count]
        if c < 8:
            a = (ll.reshape(self.den, -1).T @ words(self.den - 4).T).argmax(1)
            raw = (a[::2] + 16 * a[1::2]).astype("u1").tobytes()
        else:
            z = np.zeros(16 * (remaining + 3))
            z[permutation(c, remaining)] = ll
            raw = np.frombuffer(viterbi(z[:-4]), "u1")
            raw = np.packbits(np.unpackbits(raw).reshape(-1, 8)[:, ::-1]).tobytes()
        a = h[5 : 5 + 2 * take]
        d = whiten((a[::2] + 16 * a[1::2]).astype("u1").tobytes()) + whiten(raw[:-2])
        if self.check(d) != raw[-2:]:
            raise ValueError("crc")
        return d
