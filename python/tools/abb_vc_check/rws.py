# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A minimal Robot Web Services (RWS 1.0, RobotWare 6) client for the ABB virtual controller check: standard library
only (http.client on one keep-alive connection, HTTP Digest as the controller asks, then the session cookie), JSON replies (?json=1). Localhost only:
the client refuses any host but 127.0.0.1.

Request shapes from ABB's RWS 1.0 reference (developercenter.robotstudio.com/api/rwsApi); the module-load, mastership
and execution request shapes were cross-checked against the public MIT repository eliasbitsch/abb-robotstudio-mcp
(read, not used or vendored). The local default user "Default User" / "robotics" is the one ABB documents for RWS.
"""
import hashlib
import http.client
import json
import os
import re
import time
import urllib.parse

DEFAULT_USER = ("Default User", "robotics")


class RwsError(RuntimeError):
    def __init__(self, status, url, body):
        super().__init__("RWS {} {}: {}".format(status, url, body[:400]))
        self.status, self.url, self.body = status, url, body


def digest_header(chal, user, pwd, method, uri, nc, cnonce):
    """RFC 2617 Digest (MD5, qop=auth) Authorization header for challenge `chal` (the WWW-Authenticate text)."""
    p = dict(re.findall(r'(\w+)="?([^",]*)"?', chal))
    h = lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()  # noqa: E731
    ha1, ha2 = h("{}:{}:{}".format(user, p["realm"], pwd)), h("{}:{}".format(method, uri))
    ncs = "{:08x}".format(nc)
    resp = h("{}:{}:{}:{}:auth:{}".format(ha1, p["nonce"], ncs, cnonce, ha2))
    out = 'Digest username="{}", realm="{}", nonce="{}", uri="{}", qop=auth, nc={}, cnonce="{}", response="{}"'.format(
        user, p["realm"], p["nonce"], uri, ncs, cnonce, resp)
    return out + (', opaque="{}"'.format(p["opaque"]) if "opaque" in p else "")


class Rws:
    """One RWS session on one persistent HTTP connection (keep-alive): Digest once, then the session cookies."""

    def __init__(self, host="127.0.0.1", port=80, user=DEFAULT_USER, timeout=10.0):
        if host != "127.0.0.1":
            raise ValueError("localhost only: host must be 127.0.0.1")
        self.host, self.port, self.user, self.timeout = host, port, user, timeout
        self.cookies, self.conn, self.nc = {}, None, 0

    def _connect(self):
        self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def close(self):
        try:
            self.request("GET", "/logout")
        except Exception:  # noqa: BLE001
            pass
        if self.conn:
            self.conn.close()

    # ------------------------------------------------------------------ transport
    def request(self, method, path, data=None, query=None, raw=None, ctype=None):
        q = dict(query or {})
        if method == "GET":
            q.setdefault("json", "1")
        uri = path + ("?" + urllib.parse.urlencode(q, safe="$") if q else "")
        body = raw
        headers = {}
        if data is not None:
            body = urllib.parse.urlencode(data).encode("ascii")
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        elif raw is not None and ctype:
            headers["Content-Type"] = ctype
        auth = None
        for attempt in range(3):
            if self.conn is None:
                self._connect()
            hdr = dict(headers)
            if self.cookies:
                hdr["Cookie"] = "; ".join("{}={}".format(k, v) for k, v in self.cookies.items())
            if auth:
                hdr["Authorization"] = auth
            try:
                self.conn.request(method, uri, body=body, headers=hdr)
                r = self.conn.getresponse()
                txt = r.read().decode("utf-8", "replace")
            except (http.client.HTTPException, OSError):
                self.conn.close()
                self.conn = None
                continue
            for k, v in r.getheaders():
                if k.lower() == "set-cookie":
                    name, _, val = v.split(";", 1)[0].partition("=")
                    self.cookies[name.strip()] = val.strip()
            if r.status == 401 and attempt < 2:
                self.nc += 1
                auth = digest_header(r.getheader("WWW-Authenticate", ""), self.user[0], self.user[1], method, uri,
                                     self.nc, os.urandom(8).hex())
                continue
            if r.status >= 400:
                raise RwsError(r.status, uri, txt)
            return r.status, txt
        raise RwsError(0, uri, "no answer")
    def get(self, path, **query):
        st, txt = self.request("GET", path, query=query)
        return json.loads(txt) if txt.strip() else {}

    def post(self, path, data=None, **query):
        return self.request("POST", path, data=data if data is not None else {}, query=query)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def states(reply):
        """The state list of a JSON reply (_embedded._state)."""
        return reply.get("_embedded", {}).get("_state", [])

    def state(self, path, **query):
        s = self.states(self.get(path, **query))
        return s[0] if s else {}

    def system(self):
        return self.state("/rw/system")

    def joints(self):
        """(controller-free local time s, [rax_1..rax_6] deg) of ROB_1."""
        s = self.state("/rw/motionsystem/mechunits/ROB_1/jointtarget")
        return time.perf_counter(), [float(s["rax_{}".format(i)]) for i in range(1, 7)]

    def robtarget(self, tool="tool0", wobj="wobj0"):
        s = self.state("/rw/motionsystem/mechunits/ROB_1/robtarget", tool=tool, wobj=wobj, coordinate="Base")
        return [float(s[k]) for k in ("x", "y", "z", "q1", "q2", "q3", "q4")]

    def execution(self):
        return self.state("/rw/rapid/execution")

    def ctrlstate(self):
        return self.state("/rw/panel/ctrlstate").get("ctrlstate")

    def opmode(self):
        return self.state("/rw/panel/opmode").get("opmode")

    def speedratio(self):
        return self.state("/rw/panel/speedratio").get("speedratio")

    def mastership(self, action, domain="rapid"):
        return self.post("/rw/mastership/{}".format(domain), action=action)

    def release(self, domain="rapid"):
        """Release mastership; a 403 "not held by caller" (the controller released it after the call) is fine."""
        try:
            return self.mastership("release", domain)
        except RwsError as e:
            if e.status != 403:
                raise
            return e.status, "not held"

    def motors_on(self):
        return self.post("/rw/panel/ctrlstate", {"ctrl-state": "motoron"}, action="setctrlstate")

    def upload(self, remote, text):
        """PUT a text file to the controller's file service (remote e.g. '$HOME/x.mod')."""
        return self.request("PUT", "/fileservice/" + urllib.parse.quote(remote, safe="$/"),
                            raw=text.encode("utf-8"), ctype="text/plain;v=2.0")

    def load_module(self, task, remote):
        self.mastership("request")
        try:
            return self.post("/rw/rapid/tasks/{}".format(urllib.parse.quote(task)),
                             {"modulepath": remote, "replace": "true"}, action="loadmod")
        finally:
            self.release()

    def unload_module(self, task, module):
        self.mastership("request")
        try:
            return self.post("/rw/rapid/tasks/{}".format(urllib.parse.quote(task)), {"module": module},
                             action="unloadmod")
        finally:
            self.release()

    def modules(self, task="T_ROB1"):
        return [m.get("name") for m in self.states(self.get("/rw/rapid/modules", task=task))]

    def resetpp(self):
        self.mastership("request")
        try:
            return self.post("/rw/rapid/execution", action="resetpp")
        finally:
            self.release()

    def start(self, regain="continue"):
        return self.post("/rw/rapid/execution", {"regain": regain, "execmode": "continue", "cycle": "once",
                                                 "condition": "none", "stopatbp": "disabled",
                                                 "alltaskbytsp": "false"}, action="start")

    def stop(self):
        return self.post("/rw/rapid/execution", {"stopmode": "stop", "usetsp": "normal"}, action="stop")

    def elog(self, domain=0, count=200):
        """Event log messages of `domain` (newest first), each a dict (seqnum, msgtype, code, tstamp, title, desc)."""
        return self.states(self.get("/rw/elog/{}".format(domain), lang="en"))

    def load_cfg(self, remote, action_type="add"):
        return self.post("/rw/cfg", {"filepath": remote, "action-type": action_type}, action="load")

    def restart(self, mode="restart"):
        return self.post("/ctrl", {"restart-mode": mode}, action="restart")

    def signal(self, name):
        s = self.get("/rw/iosystem/signals")
        for x in self.states(s):
            if x.get("name") == name:
                return x
        return None
