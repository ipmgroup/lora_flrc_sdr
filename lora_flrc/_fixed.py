"""Experimental implicit-header SF5/6 formats for fixed-size links."""

import numpy as np

from ._css import CSS, crc_lora, deinterleave, interleave, whiten, words
from ._li import nibbles


class FixedLoRa(CSS):
    def __init__(self, sf, bw, size, long, crc, sync):
        if not isinstance(size, int) or not 1 <= size <= 255:
            raise ValueError("fixed payload size must be 1..255")
        if sf not in (5, 6):
            raise ValueError("fixed profile requires SF5 or SF6")
        super().__init__(sf, bw, 1, 4, sync)
        self.size, self.long, self.crc = size, long, crc
        self.n = size + 2 * crc
        self.symbols = (
            (10 * self.n + sf - 1) // sf if long else 8 + 5 * ((2 * self.n - 1) // sf)
        )

    def encode(self, d):
        if len(d) != self.size:
            raise ValueError("fixed length")
        a = nibbles(whiten(d) + (crc_lora(d) if self.crc else b""))
        if not self.long:
            if len(a) < self.sf:
                a = np.pad(a, (0, self.sf - len(a)), constant_values=15)
            tail = a[self.sf :]
            tail = np.pad(tail, (0, -len(tail) % self.sf), constant_values=15)
            return np.r_[
                interleave(a[: self.sf], self.sf, self.sf, 4),
                interleave(tail, self.sf, self.sf, 1),
            ]
        planes = words(1)[a].T
        bits = np.r_[
            planes.ravel(),
            np.roll(planes, -1, axis=1).ravel()[: (-planes.size) % self.sf],
        ]
        v = bits.reshape(-1, self.sf) @ (1 << np.arange(self.sf))
        for p in (1, 2, 4):
            v ^= v >> p
        return (v + 1) % self.m

    def unpack(self, power):
        if len(power) < self.symbols:
            raise ValueError("short")
        power = power[: self.symbols]
        if not self.long:
            a = np.r_[
                deinterleave(power[:8], self.sf, self.sf, 4),
                deinterleave(power[8:], self.sf, self.sf, 1),
            ][: 2 * self.n]
        else:
            bins = np.arange(self.m)
            gray = bins ^ (bins >> 1)
            v = power[:, (bins + 1) % self.m]
            soft = []
            for j in range(self.sf):
                mask = ((gray >> j) & 1).astype(bool)
                soft.append(v[:, mask].max(1) - v[:, ~mask].max(1))
            ll = np.array(soft).T.ravel()[: 10 * self.n]
            a = (ll.reshape(5, -1).T @ words(1).T).argmax(1)
        raw = (a[::2] + 16 * a[1::2]).astype("u1").tobytes()
        d = whiten(raw[: self.size])
        if self.crc and crc_lora(d) != raw[-2:]:
            raise ValueError("crc")
        return d
