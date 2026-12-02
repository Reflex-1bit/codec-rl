"""Runs an agent-written script with best-effort restrictions.

Usage: python -I _runner.py <script.py> <input_path> <output_path>

This is a *development* shim: it blocks network sockets and subprocess spawning
at the Python level. It is NOT a security boundary. Real evaluation must run
the agent in a container with no network (Harbor provides this).
"""
import runpy
import socket
import subprocess
import sys


def _blocked(*a, **k):
    raise PermissionError("network and subprocess access are disabled")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]
subprocess.Popen = _blocked               # type: ignore[assignment,misc]

script, inp, outp = sys.argv[1:4]
sys.argv = [script, inp, outp]
runpy.run_path(script, run_name="__main__")
