"""Step 6 -- the device: wait for deployments and commands, run the model, store results.

The CSE never infers. This script is the device, and it keeps running until you
stop it with Ctrl+C. It learns what to do from NOTIFICATIONS, not by reading a
deployment whose name it already knows:

    start-up   listen on NOTIFY_URL (05_deploy.py subscribed the list to it), then
               RETRIEVE the <modelDeploymentList> once. A notification is sent only
               once, so a deployment created while the device was not listening --
               deploy-1, created by 05_deploy.py -- is found this way.

    new deployment (from the list, or a notification from the list's subscription)
               1. RETRIEVE the model by moid -- a resourceID, so GET /<ri>
               2. look the platform string up in RUNTIMES. Unknown -> refuse this
                  deployment ([STOP]) and keep running for the others.
               3. subscribe to the <modelDeployment> itself, to hear run / stop
               4. if it is already running, start it now

    run        (notification: modelStatus became 1, because ANOTHER application sent
               modelCommand = 1 -- the device never sends it itself)
               infer once on the latest input, write the result to outputResource,
               and subscribe to inputResource so every new input is inferred too

    stop       (notification: modelStatus became 2) -- stop inferring

Run with --wrong-order to see what a mis-declared inputDescriptor costs: the
device swaps the two features, nothing raises, the CSE stores the answer with
RSC 2001, and the number is simply wrong. Stop the running device first (Ctrl+C):
a running deployment is picked up again at start-up, so the swapped order is
used straight away.
"""

import base64
import http.server
import io
import json
import queue
import signal
import sys
import threading
from urllib.parse import urlparse

import joblib
import sklearn

import onem2m as m

# The only runtimes this device knows how to execute. A platform string outside
# this table is a hard stop for that deployment -- see prepare().
RUNTIMES = {f"scikit-learn/{sklearn.__version__}": "sklearn-joblib"}

STATUS = {0: "deployed", 1: "running", 2: "stopped"}

WRONG_ORDER = "--wrong-order" in sys.argv

events = queue.Queue()        # notifications, handed from the listener thread
deployments = {}              # deployment path -> {"dpm", "model", "names", "running"}


# --- notification listener ---------------------------------------------------
class Listener(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8")
        # Answer at once; the work happens on the main thread.
        self.send_response(200)
        self.send_header("X-M2M-RSC", "2000")
        self.send_header("Content-Length", "0")
        self.end_headers()
        try:
            events.put(json.loads(raw).get("m2m:sgn", {}))
        except json.JSONDecodeError:
            pass

    def log_message(self, format, *args):  # keep the device terminal quiet
        pass


def start_listener():
    port = urlparse(m.NOTIFY_URL).port or 80
    try:
        server = http.server.ThreadingHTTPServer(("", port), Listener)
    except OSError as e:
        raise SystemExit(
            f"\n[FAILED] cannot listen on port {port}: {e.strerror}.\n"
            f"  Is another 06_device.py still running? Stop it (Ctrl+C) and try again.\n"
        )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"  listening for notifications on port {port}   (NOTIFY_URL = {m.NOTIFY_URL})")


# --- deployments --------------------------------------------------------------
def subscribe(parent, rn, enc):
    """CREATE a <subscription> to NOTIFY_URL; an existing one (a restart) is fine."""
    resp = m.create(parent, m.TY["sub"],
                    {"m2m:sub": {"rn": rn, "nu": [m.NOTIFY_URL], "enc": enc}})
    if resp.rsc not in ("2001", "4105"):
        m.must(resp, f"subscribe to {parent}")
    return f"{parent}/{rn}"


def prepare(path, dpm):
    """A deployment the device has not seen yet: fetch the model and subscribe."""
    print(f"\n  new deployment {path}")
    print(f"    mds (modelStatus) = {dpm['mds']} ({STATUS.get(dpm['mds'])})   moid = {dpm['moid']}")

    print(f"    GET /{dpm['moid']}      <- unstructured: moid is a resourceID, not a path")
    resp = m.retrieve(dpm["moid"])
    if resp.rsc != "2000":
        print(f"    [STOP] cannot read the model: RSC {resp.rsc} {resp.raw[:120]}")
        return
    mmd = resp.body["m2m:mmd"]
    print(f"    plf (platform) = {mmd['plf']}   mms (mlModelSize) = {mmd.get('mms')} bytes")

    if RUNTIMES.get(mmd["plf"]) is None:
        print(f'    [STOP] This device does not know how to run platform "{mmd["plf"]}".')
        print(f"           Known runtimes: {sorted(RUNTIMES)}")
        print("           This deployment is refused; the device keeps running for the others.")
        return

    names = [f["name"] for f in (mmd.get("ipd") or [])]
    print(f"    ipd (inputDescriptor) order = {names}")
    model = joblib.load(io.BytesIO(base64.b64decode(mmd["mmd"])))
    out_name = (mmd.get("oud") or [{"name": "value"}])[0]["name"]
    deployments[path] = {"dpm": dpm, "model": model, "names": names,
                         "out": out_name, "running": False}

    sub = subscribe(path, "run-sub", {"net": [1]})
    print(f"    subscribed to the deployment itself ({sub}) -- to hear run / stop")

    if dpm["mds"] == 1:
        start(path)
    else:
        print("    waiting for the run command (mcmd = 1 from another application)")


def start(path):
    d = deployments[path]
    if d["running"]:
        return
    d["running"] = True
    dpm = d["dpm"]
    print(f"\n  RUN  {path}   mds = 1 (running)")
    cin = m.retrieve(f"{dpm['inr']}/la")
    if cin.rsc == "2000" and "m2m:cin" in (cin.body or {}):
        infer(path, cin.body["m2m:cin"]["con"], "latest input")
    else:
        print(f"    no input yet in {dpm['inr']} (RSC {cin.rsc})")
    # Every new <contentInstance> in inputResource is inferred while running.
    sub = subscribe(dpm["inr"], f"{dpm['rn']}-input", {"net": [3], "chty": [m.TY["cin"]]})
    print(f"    subscribed to inputResource ({sub}) -- each new input is inferred")


def stop(path):
    d = deployments[path]
    if not d["running"]:
        return
    d["running"] = False
    print(f"\n  STOP {path}   mds = 2 (stopped) -- no more inference")
    m.delete(f"{d['dpm']['inr']}/{d['dpm']['rn']}-input")


def infer(path, observation, source):
    d = deployments[path]
    names = list(reversed(d["names"])) if WRONG_ORDER else d["names"]
    print(f"    input ({source}): {json.dumps(observation)}")
    missing = [n for n in names if n not in observation]
    if missing:
        print(f"    [SKIP] input is missing {missing}")
        return
    features = [float(observation[n]) for n in names]
    if WRONG_ORDER:
        print(f"    !! --wrong-order: using {names} instead of {d['names']}")
    print(f"    input vector, in inputDescriptor order: {names} = {features}")
    prediction = float(d["model"].predict([features])[0])
    print(f"    prediction: {d['out']} = {prediction:.4f}")

    # The model's output is d["out"] (from the outputDescriptor). The input is
    # copied alongside so a reader can tell what produced this estimate.
    result = {d["out"]: round(prediction, 4), **observation}
    resp = m.create(d["dpm"]["our"], m.TY["cin"], {"m2m:cin": {"con": result}})
    m.must(resp, "store inference result")
    print(f"    stored: {json.dumps(result)}")
    print(f"    as {d['dpm']['our']}/{resp.body['m2m:cin']['rn']}   RSC {resp.rsc}")


# --- notifications ------------------------------------------------------------
def handle(sgn):
    sur = sgn.get("sur", "")              # which subscription this came from
    rep = (sgn.get("nev") or {}).get("rep") or {}
    if not sur or not rep:
        return                            # e.g. a subscription-deletion notice
    parent = sur.rsplit("/", 1)[0]

    if sur.endswith("/dep-sub") and "m2m:dpm" in rep:          # a new deployment
        dpm = rep["m2m:dpm"]
        print(f"\n  NOTIFY from {sur}: a new <modelDeployment> \"{dpm['rn']}\" was created")
        prepare(f"{parent}/{dpm['rn']}", dpm)

    elif sur.endswith("/run-sub") and "m2m:dpm" in rep:        # run / stop
        dpm = rep["m2m:dpm"]
        print(f"\n  NOTIFY from {sur}: mds (modelStatus) is now "
              f"{dpm['mds']} ({STATUS.get(dpm['mds'])})")
        if parent in deployments:
            deployments[parent]["dpm"] = dpm
            if dpm["mds"] == 1:
                start(parent)
            elif dpm["mds"] == 2:
                stop(parent)

    elif "m2m:cin" in rep:                                     # a new input
        for path, d in deployments.items():
            if d["running"] and sur == f"{d['dpm']['inr']}/{d['dpm']['rn']}-input":
                print(f"\n  NOTIFY from {sur}: new input")
                infer(path, rep["m2m:cin"]["con"], "new input")


def main():
    # Ctrl+C stops the device even when it was started from a shell that
    # ignores SIGINT for background jobs.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    state = m.load_state()
    deploy_list, = m.need(state, "deploy_list")

    m.banner("Step 6 - the device" + ("  (--wrong-order)" if WRONG_ORDER else ""))
    start_listener()

    print(f"\n  RETRIEVE the list on start-up: {deploy_list}")
    print("  (a notification is sent once -- anything created while the device was")
    print("   not listening is only found this way)")
    found = m.discover(deploy_list, ty=m.TY["dpm"]).uril
    print(f"  found {len(found)} deployment(s): {found}")
    for path in found:
        dpm = m.must(m.retrieve(path), f"retrieve {path}", expect="2000").body["m2m:dpm"]
        prepare(path, dpm)

    print("\n  waiting for notifications ... (Ctrl+C to stop the device)")
    try:
        while True:
            try:
                sgn = events.get(timeout=0.5)     # a timeout keeps Ctrl+C responsive
            except queue.Empty:
                continue
            handle(sgn)
    except KeyboardInterrupt:
        print("\n  device stopped.")


if __name__ == "__main__":
    main()
