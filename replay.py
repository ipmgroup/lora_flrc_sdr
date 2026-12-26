"""Replay external LR2021 captures. No device access or temporary I/Q files."""

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import oaconvolve

from lora_flrc import FLRC, LoRa
from lora_flrc._flrc import CODES


def payload(p, n):
    if p < 4:
        return bytes([[0, 255, 170, 85][p]]) * n
    if p == 4:
        return bytes(range(n))
    x = 1
    d = []
    for _ in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        d.append(x & 255)
    return bytes(d)


def load(path):
    with np.load(
        io.BytesIO(subprocess.check_output(["zstd", "-dc", str(path)]))
    ) as cap:
        a = cap["iq"]
        x = a[:, 0] + 1j * a[:, 1]
        x -= x.mean()
        return x, int(cap["fs"]), str(cap["reply"]) if "reply" in cap else ""


def main(root):
    p = LoRa()
    x, fs, _ = load(root / "lr_sf7_01.npz.zst")
    assert fs == p.fs
    z = abs(oaconvolve(x, p.up[::-1].conj(), "valid")) ** 2
    i = int(sum(z[j * p.L : j * p.L + len(z) - 8 * p.L] for j in range(8)).argmax())
    assert p.rx(x[i - 512 : i + 80000]) == bytes(range(32))
    print("LoRa SF7 OK")
    li = sorted((root / "lora_special").glob("b1000_*.npz.zst"))
    assert len(li) == 15
    for path in li:
        x, fs, reply = load(path)
        params = dict(k.split("=") for k in reply.split() if "=" in k)
        p = LoRa(cr=int(params["cr"]))
        assert fs == p.fs
        z = abs(oaconvolve(x, p.up[::-1].conj(), "valid")) ** 2
        i = int(sum(z[j * p.L : j * p.L + len(z) - 8 * p.L] for j in range(8)).argmax())
        assert p.rx(x[i - 512 : i + 55000]) == payload(int(params["pattern"]), 32), path
    print("LoRa LI OK:", len(li))
    paths = [
        path
        for folder in ("flrc_cr_iq", "lr_flrc_sweep")
        for path in sorted((root / folder).glob("*.npz.zst"))
    ]
    assert len(paths) == 36
    for path in paths:
        x, fs, reply = load(path)
        params = dict(k.split("=") for k in reply.split() if "=" in k)
        br, fc, n, pat = [int(params[k]) for k in ["br", "fc", "len", "pattern"]]
        p = FLRC(br, {v: k for k, v in CODES.items()}[fc], n)
        assert fs == p.fs
        try:
            d = p.rx(x)
        except ValueError as exc:
            raise ValueError(path) from exc
        assert d == payload(pat, n), path
    print("FLRC OK:", len(paths))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
