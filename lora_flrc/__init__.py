from ._css import BWS as BWS
from ._css import CSS as _CSS
from ._fixed import FixedLoRa
from ._flrc import FLRC as FLRC
from ._flrc import RATES as RATES
from ._li import CSSLong as _CSSLong


def LoRa(sf=7, bw=1000000, cr=1, os=4, sync=0x12):
    return (_CSS if cr < 5 else _CSSLong)(sf, bw, cr, os, sync)


__all__ = ["BWS", "FLRC", "RATES", "FixedLoRa", "LoRa"]
