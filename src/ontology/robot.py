"""Thin wrapper around the ROBOT command line (6.1) and its SPARQL TSV output.

Every call runs `java $ROBOT_JAVA_ARGS -jar <ROBOT_JAR> <args>` as a child process and records the
command line, exit code, wall time and the child's peak resident memory (os.wait4 rusage, so the
number belongs to that call only). A non-zero exit raises RobotError unless check=False.
"""
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from . import sources


class RobotError(RuntimeError):
    def __init__(self, record):
        super().__init__(f"ROBOT exit {record['exit']}: {record['cmd']}\n{record['stderr_tail']}")
        self.record = record


def jar_path():
    return os.environ.get("ROBOT_JAR", sources.ROBOT_JAR)


def available():
    """True when java is on PATH and the pinned jar exists (inside loco-p6onto)."""
    return shutil.which("java") is not None and Path(jar_path()).is_file()


def command(args):
    return ["java", *shlex.split(os.environ.get("ROBOT_JAVA_ARGS", "")), "-jar", jar_path(), *map(str, args)]


def run(args, log_path=None, check=True, cwd=None, timeout=None):
    """Run ROBOT with args; return a record dict with stdout and stderr included. With timeout (s),
    the process is killed when it runs longer and the record says timed_out (exit is then negative)."""
    cmd = command(args)
    timed_out = False
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, cwd=cwd, text=True)
        while True:
            pid, status, rusage = os.wait4(proc.pid, os.WNOHANG if timeout else 0)
            if pid:
                break
            if time.monotonic() - t0 > timeout:
                proc.kill()
                timed_out = True
                _, status, rusage = os.wait4(proc.pid, 0)
                break
            time.sleep(1)
        wall = time.monotonic() - t0
        proc.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    # ru_maxrss is in kilobytes on Linux and in bytes on macOS.
    scale = 1024 if os.uname().sysname == "Linux" else 1
    record = {
        "cmd": shlex.join(cmd),
        "exit": proc.returncode,
        "wall_s": round(wall, 3),
        "timed_out": timed_out,
        "peak_rss_gb": round(rusage.ru_maxrss * scale / 1024 ** 3, 3),
        "stdout": stdout,
        "stderr": stderr,
        "stderr_tail": "\n".join(stderr.splitlines()[-20:]),
    }
    if log_path is not None:
        with open(log_path, "a") as fh:
            fh.write(json.dumps({k: v for k, v in record.items() if k not in ("stdout", "stderr")}) + "\n")
            for name in ("stdout", "stderr"):
                if record[name]:
                    fh.write(f"--- {name}\n{record[name]}")
                    if not record[name].endswith("\n"):
                        fh.write("\n")
    if check and record["exit"] != 0:
        raise RobotError(record)
    return record


def version():
    rec = run(["--version"])
    return rec["stdout"].strip()


def unsatisfiable_from_log(text):
    """IRIs ROBOT reason lists as unsatisfiable ('unsatisfiable: <IRI>' lines of ReasonerHelper)."""
    out = []
    for line in text.splitlines():
        if "unsatisfiable: " in line:
            out.append(line.split("unsatisfiable: ", 1)[1].strip())
    return out


# SPARQL TSV (Jena, as written by robot query)

def _unescape(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            nxt = s[i + 1]
            out.append({"t": "\t", "n": "\n", "r": "\r", '"': '"', "\\": "\\", "'": "'"}.get(nxt, "\\" + nxt))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def parse_term(cell):
    """One TSV cell to a Python value: IRI text, blank node id ('_:...'), literal text, int, or None."""
    if cell == "":
        return None
    if cell.startswith("<") and cell.endswith(">"):
        return cell[1:-1]
    if cell.startswith("_:"):
        return cell
    if cell.startswith('"'):
        end = cell.rfind('"')
        value = _unescape(cell[1:end])
        suffix = cell[end + 1:]
        if suffix.startswith("^^") and ("integer" in suffix or "#int" in suffix or "#long" in suffix):
            return int(value)
        if suffix.startswith("^^") and "boolean" in suffix:
            return value.strip().lower() in ("true", "1")
        return value
    # Jena writes plain integers and booleans unquoted.
    if cell.lstrip("-").isdigit():
        return int(cell)
    if cell in ("true", "false"):
        return cell == "true"
    return cell


def read_tsv(path):
    """Rows of a robot query TSV as dicts keyed by variable name without '?'."""
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        keys = [h[1:] if h.startswith("?") else h for h in header]
        rows = []
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            cells = line.split("\t")
            cells += [""] * (len(keys) - len(cells))
            rows.append({k: parse_term(c) for k, c in zip(keys, cells)})
    return rows
