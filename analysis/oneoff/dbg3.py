import sys
from pnwstore import WaveformClient
import obspy
cl = WaveformClient()
rows = list(cl._query(["network", "station", "location", "channel", "starttime", "endtime", "byteoffset", "bytes", "filename"], network="UW", station="LO2", channel="EHZ", year=2022, doy=19))
for r in rows: print(r)
