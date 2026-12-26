"""Deterministic baseband sweep; no external data required."""

import numpy as np

from lora_flrc import BWS, FLRC, RATES, LoRa


def main():
    rng = np.random.default_rng(42)
    for name, profiles in [
        (
            "LoRa",
            (
                LoRa(sf, bw, cr, 2)
                for sf in range(5, 13)
                for bw in BWS
                for cr in range(1, 10)
            ),
        ),
        (
            "FLRC",
            (FLRC(br, cr) for br in RATES for cr in ("1/2", "2/3", "3/4", "none")),
        ),
    ]:
        count = 0
        for radio in profiles:
            data = rng.bytes(32)
            if radio.rx(radio.tx(data)) != data:
                raise RuntimeError(name, count)
            count += 1
        print(name, count, "round trips OK")


if __name__ == "__main__":
    main()
