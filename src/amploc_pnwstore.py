"""
PNWstore wave_source adapter for amploc.

amploc's built-in "directory" wave_source does ``read(path)`` on an entire
directory (waveform_utils.get_data_files), which cannot traverse the PNWstore
archive layout:

    /auto/pnwstore1-wd{XX}/PNW{YYYY}/{NET}/{YYYY}/{DOY}/{STA}.{NET}.{YYYY}.{DOY}

i.e. per-day, per-station files spread over 11 autofs volumes and reached
through a per-year SQLite index. This module registers "PNWSTORE" as an extra
source keyword by wrapping waveform_utils._get_waveforms_from_source.

Usage in the config:

    wave_source: ["PNWSTORE", "EARTHSCOPE"]

amploc already tries sources in order *per station*, so events the local
archive cannot serve (2023 onward, ~37% of the Rainier su catalog) fall
through to FDSN with no extra logic.

Call install() once, before any amploc command runs.
"""

from __future__ import annotations

import ssl
import threading

import obspy
from obspy import Stream, UTCDateTime
from loguru import logger

_SENTINEL = "PNWSTORE"
_installed = False

# --- one pnwstore client PER THREAD -----------------------------------------
#
# THIS is what was segfaulting. WaveformClient.__init__ opens ~44 sqlite3
# connections (one per archive year) and keeps ONE cursor per year on the
# instance. A single cached client shared across amploc's 5 concurrent event
# workers meant several threads calling .execute() and stepping results on the
# SAME cursor object, which corrupts SQLite's statement state and kills the
# process.
#
# The dying frame was always mseed.py:203 -- `for _i in rst:`, i.e. iterating
# that shared cursor -- with NO obspy frame above it, so the crash was in
# SQLite, not in the mseed parser. Only PNWSTORE years ever crashed (2013-2023:
# 26 segfaults; 2024-2025, which are served by FDSN: zero), and bisecting a
# chunk made it pass because fewer events ran at once.
#
# sqlite3 connections are not shareable across threads anyway, so give each
# thread its own client. Construction is lazy and measured at ~0.00 s, so this
# costs nothing and keeps the 5-way parallelism.
_local = threading.local()

# --- FDSN client reuse, to stop a SIGSEGV in concurrent OpenSSL setup ---------
#
# amploc builds a fresh obspy FDSN Client inside every thread-pool worker
# (waveform_utils.get_waveform_data_bulk:1388). Each Client.__init__ runs
# _set_opener -> ssl.create_default_context -> load_default_certs AND
# _discover_services, which spawns its own threads doing TLS handshakes. With
# ~11 workers live that is a dozen threads building SSL contexts and loading
# the CA store at once, and this OpenSSL 3.5.8 build segfaults under it -- the
# 2026-09-06 crash dumped four threads inside load_default_certs / do_handshake
# / _discover_services simultaneously.
#
# Caching one Client per source removes the repeated context creation and
# service discovery entirely; the lock serialises the construction that is
# still needed. Reuse is also much faster: service discovery was re-run on
# every single bulk request.
_fdsn_clients: dict = {}
_fdsn_lock = threading.Lock()


def _shared_fdsn_client(src, timeout=600):
    """One obspy FDSN Client per source, built under a lock and reused."""
    from obspy.clients.fdsn import Client

    key = (str(src), timeout)
    client = _fdsn_clients.get(key)
    if client is not None:
        return client
    with _fdsn_lock:
        # Re-check: another thread may have built it while we waited.
        client = _fdsn_clients.get(key)
        if client is None:
            client = Client(src, timeout=timeout)
            _fdsn_clients[key] = client
    return client


def _get_client():
    """The calling thread's own WaveformClient (see _local above)."""
    client = getattr(_local, "client", None)
    if client is None:
        from pnwstore.mseed import WaveformClient

        client = WaveformClient()
        _local.client = client
    return client


# --- guard against segfaults in the C mseed parser --------------------------
#
# pnwstore.mseed.get_waveforms seeks to a byte offset from its SQLite index,
# reads N bytes off an autofs mount, and hands the raw buffer to obspy.read().
# If the mount hiccups (we log "Missing mount for year ..." routinely) that read
# could come back short, and libmseed would segfault on the truncated record.
#
# NOTE: this guard was added for the 2026-09-06 segfaults and did NOT stop them
# -- it was installed in all 10 chunk processes and fired zero times, because
# the buffers were fine. The real cause was the shared SQLite cursor (see
# _local above). It is kept as cheap insurance against a genuine short read,
# not because it fixed anything.
#
# PNW archive files are plain 512-byte-record miniSEED (verified on
# GUL.UW.2012.002 = 11987 x 512 and ALCT.UW.2012.002 = 59147 x 512), so a valid
# buffer is a whole number of records whose first record carries a SEED fixed
# header: 6 bytes of ASCII sequence number followed by a quality indicator.
_RECLEN = 512
_QUALITY = b"DRQM"


def _looks_like_mseed(buf: bytes) -> bool:
    if len(buf) < _RECLEN or len(buf) % _RECLEN:
        return False  # empty, sub-record, or a short read that lost a tail
    head = buf[:8]
    return head[:6].strip().isdigit() and head[6:7] in _QUALITY


def _install_mseed_guard():
    """Wrap obspy.read as pnwstore sees it, so bad buffers never reach C."""
    try:
        from pnwstore import mseed as _pm
    except Exception as exc:
        logger.debug(f"pnwstore not importable, mseed guard not installed: {exc}")
        return

    real_obspy = _pm.obspy
    if getattr(real_obspy, "_amploc_guarded", False):
        return

    def guarded_read(buff, *args, **kwargs):
        data = buff.getvalue() if hasattr(buff, "getvalue") else None
        if data is not None and not _looks_like_mseed(data):
            logger.debug(
                f"PNWstore: rejecting {len(data)} B buffer "
                f"({len(data) % _RECLEN} B past a {_RECLEN}-byte record boundary "
                f"or bad SEED header) -- would segfault obspy.read"
            )
            return Stream()
        return real_obspy.read(buff, *args, **kwargs)

    class _GuardedObspy:
        """Delegates everything to obspy except read(), which is validated."""

        _amploc_guarded = True
        read = staticmethod(guarded_read)

        def __getattr__(self, name):
            return getattr(real_obspy, name)

    _pm.obspy = _GuardedObspy()
    logger.info("PNWstore mseed guard installed (512-byte record validation)")


def _day_windows(t1: UTCDateTime, t2: UTCDateTime):
    """Split [t1, t2] on UTC day boundaries.

    pnwstore raises NotImplementedError on multi-day requests, and amploc's
    windows (signal +/- 2*sara_int, plus a 60 s pad in get_data) routinely
    straddle midnight.
    """
    out = []
    start = t1
    while start < t2:
        day_end = UTCDateTime(start.year, start.month, start.day) + 86400
        stop = min(day_end - 0.000001, t2)
        out.append((start, stop))
        start = day_end
    return out


def _fetch_pnwstore(nslc: str, t1: UTCDateTime, t2: UTCDateTime) -> Stream:
    """Fetch one NSLC from the local PNWstore archive. Empty Stream on failure."""
    net, sta, loc, chan = nslc.split(".")
    try:
        client = _get_client()
    except Exception as exc:  # pnwstore missing / no archive on this host
        logger.debug(f"PNWstore unavailable: {exc}")
        return Stream()

    st = Stream()
    for w_start, w_stop in _day_windows(t1, t2):
        kwargs = dict(network=net, station=sta, channel=chan)
        if loc:
            kwargs["location"] = loc
        try:
            part = client.get_waveforms(starttime=w_start, endtime=w_stop, **kwargs)
        except ValueError as exc:
            # Missing year index (pre-2010 / post-2023) - fall through to FDSN.
            logger.debug(f"PNWstore no index for {nslc} {w_start}: {exc}")
            continue
        except Exception as exc:
            logger.debug(f"PNWstore query failed for {nslc} {w_start}: {exc}")
            continue
        if part:
            st += part

    if not st:
        return Stream()

    # Blank location codes come back inconsistently; amploc selects on the exact
    # loc string from the config, so normalise before returning.
    for tr in st:
        if tr.stats.location in ("--", "  "):
            tr.stats.location = ""
    try:
        st.merge(method=1, fill_value=None)
    except Exception:
        pass
    return st


def install():
    """Monkeypatch amploc so wave_source "PNWSTORE" reads the local archive."""
    global _installed
    if _installed:
        return

    # Load the CA store once, on the main thread, before any worker can race
    # into load_default_certs(). Cheap, and removes one leg of the crash.
    try:
        ssl.create_default_context()
    except Exception as exc:  # pragma: no cover - never worth failing install
        logger.debug(f"SSL context pre-warm failed: {exc}")

    _install_mseed_guard()

    from amploc.lib.utils import waveform_utils as wu

    # Hand amploc the cached client instead of a per-worker one. waveform_utils
    # calls Client(...) by the name bound in its own module namespace, so
    # rebinding that name is enough and no upstream source is edited.
    wu.Client = _shared_fdsn_client

    original = wu._get_waveforms_from_source

    def patched(nslc, t1, t2, source, source_type, metadata_sources=None,
                metadata_cache_dir=None, save_cache=True, default_port=16022):
        if isinstance(source, str) and source.strip().upper() == _SENTINEL:
            st = _fetch_pnwstore(nslc, t1, t2)
            if not st:
                return Stream()
            # Reuse amploc's own metadata attach + cache so responses,
            # coordinates and the pickle cache behave identically to FDSN.
            for tr in st:
                if not wu.check_metadata(tr):
                    wu.attach_metadata(
                        tr,
                        metadata_sources=metadata_sources,
                        location=True,
                        metadata_cache_dir=metadata_cache_dir,
                    )
            return st
        return original(nslc, t1, t2, source, source_type, metadata_sources,
                        metadata_cache_dir, save_cache, default_port)

    wu._get_waveforms_from_source = patched

    # _classify_source would label the sentinel "fdsn"; harmless because the
    # patch above short-circuits first, but keep it honest for any caller that
    # inspects the type.
    original_classify = wu._classify_source

    def patched_classify(source):
        if isinstance(source, str) and source.strip().upper() == _SENTINEL:
            return "directory"
        return original_classify(source)

    wu._classify_source = patched_classify

    _installed = True
    logger.info("PNWstore wave_source adapter installed")
