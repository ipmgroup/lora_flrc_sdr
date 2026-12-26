import unittest

import numpy as np

import lora_flrc as phy


class Packets(unittest.TestCase):
    def loop(self, radio, n):
        data = np.random.default_rng(n).bytes(n)
        x = radio.tx(data)
        self.assertEqual(radio.rx(np.pad((0.2 + 0.5j) * x, (39, 145))), data)
        with self.assertRaises(ValueError):
            radio.rx(np.zeros_like(x))
        with self.assertRaises(ValueError):
            radio.rx(x[: len(x) // 2])

    def test_explicit(self):
        for cr in range(1, 10):
            for sf in range(5, 13):
                self.loop(phy.LoRa(sf=sf, cr=cr, os=2), 32)

    def test_flrc(self):
        for br in phy.RATES:
            for cr in ("1/2", "2/3", "3/4", "none"):
                self.loop(phy.FLRC(br, cr, 32), 32)

    def test_fixed(self):
        for sf in (5, 6):
            for long in (False, True):
                for crc in (False, True):
                    p = phy.FixedLoRa(
                        sf=sf, bw=250000, size=64, long=long, crc=crc, sync=0x12
                    )
                    self.loop(p, 64)
                    with self.assertRaises(ValueError):
                        p.tx(bytes(63))
        for size in (0, 256):
            with self.assertRaises(ValueError):
                phy.FixedLoRa(5, 250000, size, True, True, 0x12)

    def test_small_fixed_payloads(self):
        for sf in (5, 6):
            for long in (False, True):
                for crc in (False, True):
                    for n in range(1, 6):
                        p = phy.FixedLoRa(sf, 250000, n, long, crc, 0x12)
                        d = bytes(range(n))
                        self.assertEqual(p.rx(p.tx(d)), d)

    def test_generic_api(self):
        self.assertEqual(
            set(phy.__all__), {"LoRa", "FixedLoRa", "FLRC", "BWS", "RATES"}
        )
        self.loop(phy.FLRC(650, "1/2", 64, bt=1, sync=0x12345678, crc=False), 64)

    def test_exact(self):
        for br in phy.RATES:
            for cr in ("1/2", "2/3", "3/4", "none"):
                for n in (16, 64, 255):
                    p = phy.FLRC(br, cr, n, bt=1, sync=0x12345678)
                    d = np.random.default_rng(br + n).bytes(n)
                    with self.subTest(br=br, cr=cr, n=n):
                        self.assertEqual(p.rx(p.tx(d)), d)

    def test_sync(self):
        x = phy.LoRa(sync=0x13).tx(bytes(32))
        with self.assertRaises(ValueError):
            phy.LoRa().rx(x)
