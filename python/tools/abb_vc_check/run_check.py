# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Run lithocam's posted RAPID on an ABB virtual controller over Robot Web Services (127.0.0.1 only) and record what
it ran: joints and TCP polled as fast as RWS answers, the execution state, the test I/O signals and the event log.
Then compare with the plan (compare.py).

The controller must already run in AUTO (the VC's mode key) with the test I/O signals defined (see the record
qms/records/ABB_VC_2026-12-07.md). A posted `Stop;` (the operator tool-change stop) is answered by starting again
(regain continue), as an operator's start button does; each answer is logged as an operator action.

Usage: python run_check.py <out_dir> [program ...]   (programs: joints linear io_waits dome)
"""
import csv
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import compare  # noqa: E402
import rws      # noqa: E402

TASK = "T_ROB1"
MODULE = "lc_vccheck"
OUR_MODULES = {"lc_vccheck"}       # modules this harness loads (and only these it unloads)


class Recorder:
    def __init__(self, tool, period=0.008):
        self.period = period          # pause between polls: the RWS server runs in the VC process, on its one core
        self.stop, self.pause = threading.Event(), threading.Event()
        self.joints, self.tcp, self.events, self.clients = [], [], [], []
        self.tool = tool
        self.t0 = time.perf_counter()

    def _loop(self):
        """One session, joints and TCP polled in turn as fast as RWS answers (the controller updates them about
        every 4.5 ms, measured), with `period` s between polls to load the VC lightly; paused while the main thread sends a start (the VC runs on one core)."""
        c = rws.Rws()
        self.clients.append(c)
        while not self.stop.is_set():
            if self.pause.is_set():
                time.sleep(0.005)
                continue
            try:
                t, q = c.joints()
                self.joints.append((t - self.t0, q))
                p = c.robtarget(tool=self.tool)
                self.tcp.append((time.perf_counter() - self.t0, p))
                time.sleep(self.period)
            except Exception as e:  # noqa: BLE001
                self.events.append((time.perf_counter() - self.t0, "poll_error", str(e)[:200]))

    def start(self):
        self.th = [threading.Thread(target=self._loop, daemon=True)]
        for th in self.th:
            th.start()

    def finish(self):
        self.stop.set()
        for th in self.th:
            th.join(5)
        for c in self.clients:
            c.close()


def start_with_retry(c, log, now, rec=None):
    """Start (regain continue); the controller sometimes answers SYS_CTRL_E_REJECT right after a stop: retried up to
    10 times 0.5 s apart, each rejection logged."""
    if rec is not None:
        rec.pause.set()
        time.sleep(0.05)
    try:
        for k in range(10):
            try:
                return c.start()
            except rws.RwsError as e:
                log.setdefault("start_rejections", []).append((now(), e.status, e.body[-160:]))
                time.sleep(0.5)
        raise RuntimeError("start rejected 10 times")
    finally:
        if rec is not None:
            rec.pause.clear()


def module_name(text):
    m = re.search(r"^MODULE (\w+)", text, re.M)
    return m.group(1) if m else MODULE


def drive_inputs(c, prog, log):
    """Set each test input the program waits on to the value its first WaitDI asks (the cell's answer), when every
    wait on that input asks the same value; logged as a cell-side action of the harness. Mixed waits are left alone."""
    want = {}
    for s in prog:
        if s["kind"] == "waitdi":
            want.setdefault(s["signal"], set()).add(s["value"])
    for sig, vals in sorted(want.items()):
        if len(vals) == 1:
            v = vals.pop()
            if str(c.state("/rw/iosystem/signals/" + sig).get("lvalue")) == str(v):
                log["cell_inputs"].append((sig, v, "already {} (not driven)".format(v)))
                continue
            c.post("/rw/iosystem/signals/" + sig, {"lvalue": str(v)}, action="set")
            log["cell_inputs"].append((sig, v, "set by the harness before the start (every WaitDI on it asks {})"
                                       .format(v)))
        else:
            log["cell_inputs"].append((sig, None, "waits ask both values: not driven"))


def run_program(c, name, text, out_dir, period, timeout_s=3600):
    prog = compare.parse(text)
    mod = module_name(text)
    tool = next((s["tool"] for s in prog if s["kind"] in ("movej", "movel")), "tool0")
    n_stop = sum(1 for s in prog if s["kind"] == "stop")
    sigs = sorted({s["signal"] for s in prog if s["kind"] == "setdo"})
    log = {"program": name, "module": mod, "poll_period_s": period, "operator_actions": [], "exec": [],
           "signals": [], "cell_inputs": [], "load": None}
    for m in OUR_MODULES | {mod}:
        if m in c.modules(TASK):
            c.unload_module(TASK, m)
    OUR_MODULES.add(mod)
    c.upload("$HOME/{}.mod".format(mod), text)
    seq0 = max([int(m["_title"].rsplit("/", 1)[1]) for m in c.elog()] or [0])
    try:
        c.load_module(TASK, "$HOME/{}.mod".format(mod))
        log["load"] = "ok"
    except rws.RwsError as e:
        log["load"] = "REJECTED: {}".format(e)
    joints, tcp = [], []
    if log["load"] == "ok":
        c.resetpp()
        drive_inputs(c, prog, log)
        if c.ctrlstate() != "motoron":
            c.motors_on()
            time.sleep(0.5)
        log["opmode"], log["ctrlstate"], log["speedratio"] = c.opmode(), c.ctrlstate(), c.speedratio()
        rec = Recorder(tool, period)
        rec.start()
        time.sleep(0.3)
        now = lambda: time.perf_counter() - rec.t0  # noqa: E731
        start_with_retry(c, log, now, rec)
        stops, t_end, last_sig, seen_tool = 0, time.perf_counter() + timeout_s, {}, False
        while time.perf_counter() < t_end:
            ex = c.execution().get("ctrlexecstate")
            if not log["exec"] or log["exec"][-1][1] != ex:
                log["exec"].append((now(), ex))
            for sname in sigs:
                v = c.state("/rw/iosystem/signals/" + sname).get("lvalue")
                if last_sig.get(sname) != v:
                    log["signals"].append((now(), sname, v))
                    last_sig[sname] = v
            if not seen_tool and ex == "running":
                try:      # what the controller holds: the posted tooldata and the mechanical unit's active tool
                    log["tooldata"] = c.state("/rw/rapid/symbol/data/RAPID/{}/{}/{}".format(TASK, mod, tool))
                    log["mechunit"] = c.state("/rw/motionsystem/mechunits/ROB_1")
                    seen_tool = True
                except rws.RwsError as e:
                    log["tooldata_error"] = str(e)[:300]
                    seen_tool = True
            time.sleep(0.05)          # the state loop: light, the VC shares its core with the RWS server
            if ex == "stopped" and now() > 0.5:
                new = [m for m in c.elog() if int(m["_title"].rsplit("/", 1)[1]) > seq0]
                # an error of this program (its event names the module in the program reference) ends the run; other
                # controller errors are recorded, not acted on
                if any(m.get("msgtype") == "3" and "/{}/".format(mod) in (m.get("desc") or "") for m in new):
                    break
                if stops < n_stop:
                    stops += 1
                    time.sleep(1.0)
                    log["operator_actions"].append((now(), "Stop {} of {} answered: start (regain continue)"
                                                    .format(stops, n_stop)))
                    start_with_retry(c, log, now, rec)
                    continue
                break
        log["mechunit_end"] = c.state("/rw/motionsystem/mechunits/ROB_1")
        time.sleep(0.5)
        rec.finish()
        log["poll_errors"] = rec.events[:20]
        joints, tcp = rec.joints, rec.tcp
    log["elog"] = [{k: m.get(k) for k in ("_title", "msgtype", "code", "tstamp", "title", "desc", "conseqs",
                                           "causes", "actions")}
                   for m in c.elog() if int(m["_title"].rsplit("/", 1)[1]) > seq0]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + ".mod"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, name + "_joints.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s"] + ["rax_{}".format(i) for i in range(1, 7)])
        w.writerows([[t] + q for t, q in joints])
    with open(os.path.join(out_dir, name + "_tcp.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "x", "y", "z", "q1", "q2", "q3", "q4"])
        w.writerows([[t] + p for t, p in tcp])
    with open(os.path.join(out_dir, name + "_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return log, joints, tcp


def t_start(log):
    """The program start on the recorder's clock: the first 'running' state."""
    return next((t for t, s in log.get("exec", []) if s == "running"), 0.0)

def load_trace(out_dir, name):
    def rd(fn):
        with open(os.path.join(out_dir, fn)) as f:
            r = csv.reader(f)
            next(r)
            return [(float(x[0]), [float(v) for v in x[1:]]) for x in r]
    with open(os.path.join(out_dir, name + ".mod"), encoding="utf-8") as f:
        text = f.read()
    with open(os.path.join(out_dir, name + "_log.json")) as f:
        log = json.load(f)
    return text, rd(name + "_joints.csv"), rd(name + "_tcp.csv"), log


SLOW = {"wire_hypar"}      # 60 mm/min wire feed: about 15 min per pass
PASSES = {"geom": 0.0, "timing": 0.008}   # poll pause (s): fast for the waypoints, light for the timing (the RWS
#                                          server shares the VC's one core; fast polling slows the VC's clock)


def report(out_dir, names):
    """Re-judge the recorded traces (offline) and print one summary per program: the waypoints from the geom pass,
    the timing from the timing pass, the controller's messages from both."""
    out = {}
    for name in names:
        row = {}
        for pname in PASSES:
            d = os.path.join(out_dir, pname)
            if not os.path.exists(os.path.join(d, name + "_log.json")):
                continue
            text, j, p, log = load_trace(d, name)
            res, summ = compare.compare(text, j, p, t_start(log)) if j else ([], {"pass": False})
            with open(os.path.join(d, name + "_compare.json"), "w") as f:
                json.dump({"summary": summ, "waypoints": res}, f, indent=1)
            row[pname] = {"summary": summ, "load": log["load"], "exec": log.get("exec"),
                          "operator_actions": log.get("operator_actions"), "cell_inputs": log.get("cell_inputs"),
                          "elog": [(m["msgtype"], m["code"], m["title"]) for m in log["elog"]],
                          "tooldata": log.get("tooldata"), "mechunit": log.get("mechunit"),
                          "signals": log.get("signals"), "start_rejections": log.get("start_rejections"),
                          "timing": [{k: r.get(k) for k in ("line", "kind", "T", "duration", "duration_unc",
                                                              "v_tcp", "tcp_speed_mm_s", "max_joint_speed_deg_s",
                                                              "zone")} for r in res]}
        out[name] = row
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main(argv):
    if argv[1] == "--report":
        r = report(argv[2], argv[3:] or ["joints", "linear", "io_waits", "dome", "wire_hypar"])
        for n, row in r.items():
            for pn, x in row.items():
                print(n, pn, x["load"], {k: v for k, v in x["summary"].items() if k != "waits"})
        return
    out_dir = argv[1]
    names = argv[2:] or ["joints", "linear", "io_waits", "dome", "wire_hypar"]
    import programs
    c = rws.Rws()
    for name in names:
        text, _, _ = programs.post(name)
        for pname, period in PASSES.items():
            if name in SLOW and pname == "geom":
                continue       # a slow cut is sampled densely at the light rate; one pass (timing) serves both
            d = os.path.join(out_dir, pname)
            log, joints, tcp = run_program(c, name, text, d, period)
            res, summ = compare.compare(text, joints, tcp, t_start(log)) if joints else ([], {"pass": False})
            with open(os.path.join(d, name + "_compare.json"), "w") as f:
                json.dump({"summary": summ, "waypoints": res}, f, indent=1)
            print(name, pname, "load:", log["load"], "reached {}/{}".format(summ.get("reached"), summ.get("waypoints")),
                  "pass", summ.get("pass"), "elog warn/err:",
                  [(m["code"], m["title"]) for m in log["elog"] if m.get("msgtype") in ("2", "3")], flush=True)


if __name__ == "__main__":
    main(sys.argv)