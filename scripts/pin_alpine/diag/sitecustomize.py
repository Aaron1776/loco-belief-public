"""Locale watcher for the released-eval driver on Alpine (W, D24 amendment of 2026-10-29).

Probe 35023450 and fp32_f0_s1337 (35038853) failed when Python's default open() encoding became ASCII mid-run,
although the job exported LC_ALL=C.UTF-8. This module records when the C library's LC_CTYPE state changes and
where every thread is at that moment.

Loaded by Python's site machinery only because scripts/pin_alpine/eval.sbatch puts this directory on PYTHONPATH
for the driver command, and active only when LOCO_LOCALE_WATCH names the output file ($RUN/locale_watch.txt).
A daemon thread queries setlocale(LC_CTYPE) and nl_langinfo(CODESET) once a second (read-only queries), writes
the baseline at start, and on every change the time, old and new values and all thread stacks
(faulthandler.dump_traceback) to that file. It never raises: any error is logged to the file and the
thread stops.
"""
import os

_OUT = os.environ.get("LOCO_LOCALE_WATCH")

if _OUT:
    import atexit
    import faulthandler
    import locale
    import threading
    import time

    def _state():
        return locale.setlocale(locale.LC_CTYPE), locale.nl_langinfo(locale.CODESET)

    def _log(f, msg):
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} pid {os.getpid()} {msg}\n")
        f.flush()

    def _at_exit(f):
        try:
            s = _state()
            _log(f, f"exit LC_CTYPE={s[0]!r} CODESET={s[1]!r}")
        except Exception:  # noqa: BLE001
            pass

    def _watch():
        try:
            f = open(_OUT, "a", encoding="utf-8")
        except Exception:  # noqa: BLE001
            return
        try:
            last = _state()
            _log(f, f"baseline LC_CTYPE={last[0]!r} CODESET={last[1]!r}")
            atexit.register(_at_exit, f)
            while True:
                time.sleep(1)
                now = _state()
                if now != last:
                    _log(f, f"CHANGE LC_CTYPE {last[0]!r} -> {now[0]!r}; CODESET {last[1]!r} -> {now[1]!r}; "
                            "all thread stacks follow")
                    faulthandler.dump_traceback(file=f, all_threads=True)
                    f.flush()
                    last = now
        except Exception as e:  # noqa: BLE001
            try:
                _log(f, f"watcher error, stopping: {e!r}")
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=_watch, name="locale-watch", daemon=True).start()
