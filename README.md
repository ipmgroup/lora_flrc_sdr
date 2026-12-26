# LoRa / FLRC SDR

Standalone Python packet PHY for host applications. No radio, SSH, FPGA, other checkout or device drivers required. Python 3.10+, NumPy and SciPy. Not a real-time scheduler or MCU firmware.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install .
OPENBLAS_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 python matrix.py
# Optional: zstd executable and external LR2021 captures
OPENBLAS_NUM_THREADS=1 python replay.py "$IQ_DIRECTORY"
```

Install the wheel in another project's Python environment, or run `pip install /path/to/lora_flrc_sdr` there.

```python
from lora_flrc import LoRa, FixedLoRa, FLRC

for modem in (LoRa(sf=7, bw=125000, cr=1),
              FixedLoRa(sf=6, bw=250000, size=64, long=True, crc=True, sync=0x12),
              FLRC(br=650, cr="1/2", size=64)):
    packet = bytes(range(64))
    iq = modem.tx(packet)        # 1-D complex samples, rate modem.fs Hz
    assert modem.rx(iq) == packet
```

`rx` expects a single packet at the configured sample rate. LoRa searches the first 1024 samples; FLRC chooses the strongest packet-length energy window. Failed acquisition or checksum raises ValueError. Correct large frequency and clock offsets externally. No hardware tuning, hopping, transport or application framing. No RF output. CRC-disabled modes can return corrupt bytes: always verify the application frame.

## Reference modes

* LoRa explicit CRC16: SF5–12, `BWS` in nominal Hz, `os` samples/chip. CR 1–4: short 4/5 through 4/8; 5–7: long 4/5, 4/6, 4/8; 8–9: convolutional long 4/6, 4/8. Maximum 255 bytes short, 253 long. For physical SDR use, fractional channel widths (e.g. 812.5 kHz) need exact resampling, and some bands need I/Q conjugation. No bench-specific offsets baked into TX.
* FLRC fixed length 1–255 bytes, `RATES` in kbit/s, CR `1/2`, `2/3`, `3/4`, `none`, 8 MS/s. Reference: BT 0.5, 32-bit sync 0x930B51DE, CRC16. Effective CRC parameters derived for this sync; changing sync does not automatically recalibrate CRC.
* `matrix.py`: 32-byte software round trips, not independent RF evidence. `replay.py`: SF7 BW1M explicit (one short and 15 long), 36 fixed-length FLRC BT0.5 LR2021 recordings. No captures included.
* `FixedLoRa`: implicit header, SF5/6, 4/5 coding, 4 samples per chip. Select short or long interleaving with `long`, and PHY checksum with `crc`. The payload is 1–255 bytes. Very short packets have only been tested in software. Verify compatibility against the intended radio before deployment.

## Integration

Construct modems in the calling application, which owns its frame format, radio settings, timing, frequency corrections and link identifiers. No host paths, drivers or consumer repositories are needed for the core tests.

## License

[MIT](LICENSE)
