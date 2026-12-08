# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Minimal clients for a Universal Robots controller (URSim) on localhost: the dashboard server (29999), the primary
interface (30001: send a program, read robot messages, configuration and kinematics data) and RTDE (30004: record
joints). Written from the published protocol descriptions; no third-party client. Everything the controller sends
is data: parsed by fixed layouts, never executed."""
import socket
import struct
import threading
import time

HOST = "127.0.0.1"          # localhost only (owner's ruling 2026-12-06)


# ---------------------------------------------------------------------------------------------------- dashboard
class Dashboard:
    def __init__(self, host=HOST, port=29999, timeout=10.0):
        self.s = socket.create_connection((host, port), timeout=timeout)
        self.f = self.s.makefile("rb")
        self.banner = self.f.readline().decode("utf-8", "replace").strip()

    def cmd(self, text):
        self.s.sendall((text + "\n").encode())
        return self.f.readline().decode("utf-8", "replace").strip()

    def state(self):
        return {k: self.cmd(c) for k, c in (("robotmode", "robotmode"), ("safetystatus", "safetystatus"),
                                            ("programState", "programState"), ("running", "running"),
                                            ("remote", "is in remote control"))}

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------------- primary
MSG_TYPES = {0: "text", 1: "program_label", 2: "popup_or_var_update", 3: "version", 5: "safety_mode",
             6: "error_code", 7: "key", 9: "request_value", 10: "runtime_exception"}


def _printable(b):
    t = b.decode("utf-8", "replace")
    return "".join(ch if ch.isprintable() else " " for ch in t).strip()


class Primary:
    """Reads the primary interface stream in a thread: robot messages (type 20) are kept with their type and text;
    configuration data (robot state sub-package 6) and kinematics info (5) are decoded once."""

    def __init__(self, host=HOST, port=30001):
        self.s = socket.create_connection((host, port), timeout=10.0)
        self.messages = []
        self.config = None
        self.kinematics = None
        self.version = None
        self._stop = False
        self._buf = b""
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def send_program(self, text):
        if not text.endswith("\n"):
            text += "\n"
        self.s.sendall(text.encode("utf-8"))

    def _recv_exact(self, n):
        while len(self._buf) < n:
            chunk = self.s.recv(65536)
            if not chunk:
                raise ConnectionError("primary interface closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _run(self):
        self.s.settimeout(1.0)
        while not self._stop:
            try:
                head = self._recv_exact(5)
            except socket.timeout:
                continue
            except (ConnectionError, OSError):
                break
            size, typ = struct.unpack(">iB", head)
            body = self._recv_exact(size - 5)
            try:
                if typ == 20:
                    self._robot_message(body)
                elif typ == 16:
                    self._robot_state(body)
            except struct.error:
                pass

    def _robot_message(self, b):
        ts, src, mtype = struct.unpack(">QbB", b[:10])
        rest = b[10:]
        m = {"t_host": time.time(), "timestamp": ts, "source": src, "type": MSG_TYPES.get(mtype, str(mtype))}
        if mtype == 3:                                      # version
            n = rest[0]
            name = rest[1:1 + n].decode("utf-8", "replace")
            ma, mi, bf, bn = struct.unpack(">BBii", rest[1 + n:11 + n])
            m["text"] = "{} {}.{}.{}.{}".format(name, ma, mi, bf, bn)
            self.version = m["text"]
        elif mtype in (6, 10):                              # error code / runtime exception: code fields then text
            m["text"] = _printable(rest)
        else:
            m["text"] = _printable(rest)
        self.messages.append(m)

    def _robot_state(self, b):
        i = 0
        while i + 5 <= len(b):
            n, st = struct.unpack(">iB", b[i:i + 5])
            if n <= 0:
                break
            sub = b[i + 5:i + n]
            if st == 6 and self.config is None:
                self.config = _config_data(sub)
            elif st == 5 and self.kinematics is None:
                self.kinematics = _kinematics(sub)
            i += n

    def close(self):
        self._stop = True
        try:
            self.s.close()
        except OSError:
            pass


def _config_data(b):
    v = struct.unpack(">" + "d" * 12, b[:96])
    lim = [(v[2 * k], v[2 * k + 1]) for k in range(6)]
    w = struct.unpack(">" + "d" * 12, b[96:192])
    spd = [(w[2 * k], w[2 * k + 1]) for k in range(6)]
    o = 192
    dflt = struct.unpack(">5d", b[o:o + 40])
    o += 40
    dh = struct.unpack(">24d", b[o:o + 192])
    o += 192
    tail = struct.unpack(">4i", b[o:o + 16]) if len(b) >= o + 16 else ()
    return {"joint_min_max_rad": lim, "joint_max_speed_acc": spd,
            "v_joint_default": dflt[0], "a_joint_default": dflt[1], "v_tool_default": dflt[2],
            "a_tool_default": dflt[3], "eq_radius": dflt[4],
            "dh_a": dh[0:6], "dh_d": dh[6:12], "dh_alpha": dh[12:18], "dh_theta": dh[18:24],
            "masterboard_version": tail[0] if tail else None, "controller_box_type": tail[1] if tail else None,
            "robot_type": tail[2] if tail else None, "robot_subtype": tail[3] if tail else None}


def _kinematics(b):
    cs = struct.unpack(">6I", b[:24])
    d = struct.unpack(">24d", b[24:216])
    cal = struct.unpack(">I", b[216:220])[0] if len(b) >= 220 else None
    return {"checksum": cs, "dh_theta": d[0:6], "dh_a": d[6:12], "dh_d": d[12:18], "dh_alpha": d[18:24],
            "calibration_status": cal}


# ---------------------------------------------------------------------------------------------------- RTDE
RTDE_VER, RTDE_CTRL, RTDE_OUT, RTDE_START, RTDE_PAUSE, RTDE_DATA, RTDE_TEXT = 86, 118, 79, 83, 80, 85, 77
_FMT = {"DOUBLE": "d", "UINT64": "Q", "UINT32": "I", "INT32": "i", "BOOL": "?", "UINT8": "B",
        "VECTOR6D": "6d", "VECTOR3D": "3d", "VECTOR6INT32": "6i", "VECTOR6UINT32": "6I"}


class RTDE:
    """RTDE protocol version 2: one output recipe at the given frequency, read in a thread into self.rows."""

    def __init__(self, names, frequency=500.0, host=HOST, port=30004):
        self.s = socket.create_connection((host, port), timeout=10.0)
        self.names = list(names)
        self._buf = b""
        self.rows = []
        self._stop = False
        self._send(RTDE_VER, struct.pack(">H", 2))
        t, p = self._recv()
        if t != RTDE_VER or not p[0]:
            raise RuntimeError("RTDE protocol 2 refused")
        self._send(RTDE_CTRL, b"")
        t, p = self._recv()
        self.controller_version = struct.unpack(">4I", p[:16])
        self._send(RTDE_OUT, struct.pack(">d", frequency) + ",".join(self.names).encode())
        t, p = self._recv()
        self.recipe_id = p[0]
        self.types = p[1:].decode().split(",")
        bad = [n for n, ty in zip(self.names, self.types) if ty not in _FMT]
        if bad:
            raise RuntimeError("RTDE outputs not available: {} ({})".format(bad, self.types))
        self.fmt = ">B" + "".join(_FMT[ty] for ty in self.types)
        self.frequency = frequency

    def _send(self, typ, payload):
        self.s.sendall(struct.pack(">HB", 3 + len(payload), typ) + payload)

    def _recv(self):
        while True:
            while len(self._buf) < 3:
                chunk = self.s.recv(65536)
                if not chunk:
                    raise ConnectionError("RTDE closed")
                self._buf += chunk
            size, typ = struct.unpack(">HB", self._buf[:3])
            while len(self._buf) < size:
                chunk = self.s.recv(65536)
                if not chunk:
                    raise ConnectionError("RTDE closed")
                self._buf += chunk
            payload, self._buf = self._buf[3:size], self._buf[size:]
            if typ == RTDE_TEXT:
                continue
            return typ, payload

    def start(self):
        self._send(RTDE_START, b"")
        t, p = self._recv()
        if t != RTDE_START or not p[0]:
            raise RuntimeError("RTDE start refused")
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        self.s.settimeout(1.0)
        while not self._stop:
            try:
                t, p = self._recv()
            except socket.timeout:
                continue
            except (ConnectionError, OSError):
                break
            if t != RTDE_DATA:
                continue
            vals = struct.unpack(self.fmt, p)[1:]
            row, k = {}, 0
            for n, ty in zip(self.names, self.types):
                w = len(_FMT[ty]) if not _FMT[ty][0].isdigit() else int(_FMT[ty][0])
                row[n] = vals[k] if w == 1 else tuple(vals[k:k + w])
                k += w
            self.rows.append(row)

    def latest(self):
        return self.rows[-1] if self.rows else None

    def close(self):
        self._stop = True
        try:
            self._send(RTDE_PAUSE, b"")
        except OSError:
            pass
        try:
            self.s.close()
        except OSError:
            pass
