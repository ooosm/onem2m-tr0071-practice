"""Remove everything the lab created, so you can start again from step 1.

The step scripts use fixed resource names (co2, model-repo, room-device, ...),
so running a step a second time on the same CSE fails with RSC 4105: the
resource already exists. Run this, then start again with 01_seed_data.py.

    python reset.py

One detail worth knowing: deleting an <mlDatasetPolicy> does NOT delete the
<dataset> it produced. The CSE created that <dataset> directly under <CSEBase>,
under a name it chose itself (dts-...). So we read each policy's hdi
(historicalDatasetID) first and delete that <dataset> explicitly.

A resource that is already gone (RSC 4004) is not an error here.
"""

import os

import onem2m as m

# Created under <CSEBase> by the step scripts, deleted in this order:
# the device first (its deployments point at the model), then the model
# repository, the access control policy, the dataset policies, and finally the
# sensor containers. Deleting a parent deletes its children with it.
DEVICE = ["room-device"]
MODELS = ["model-repo"]
ACPS = ["model-readers"]
POLICIES = ["occupancy-policy", "policy-complete", "policy-incomplete"]
SOURCES = ["co2", "temp", "people"]


def remove(path):
    resp = m.delete(path)
    if resp.rsc == "2002":
        print(f"  deleted   {path}")
    elif resp.rsc == "4004":
        print(f"  not found {path}")
    else:
        print(f"  [!] {path}: RSC {resp.rsc}  {resp.raw[:160]}")


def main():
    m.banner("Reset - remove the lab's resources")
    print(f"  CSE : {m.CSE_URL}/{m.CSE_BASE}")
    print(f"  From: {m.ORIGIN}\n")

    for rn in DEVICE + MODELS + ACPS:
        remove(f"{m.CSE_BASE}/{rn}")

    for rn in POLICIES:
        path = f"{m.CSE_BASE}/{rn}"
        dsp = m.retrieve(path)
        if dsp.rsc == "2000":
            body = (dsp.body or {}).get("m2m:dsp", {})
            for key in ("hdi", "ldi"):
                if body.get(key):
                    remove(body[key])       # the <dataset> this policy produced
        remove(path)

    for rn in SOURCES:
        remove(f"{m.CSE_BASE}/{rn}")

    if os.path.exists(m.STATE_PATH):
        os.remove(m.STATE_PATH)
        print(f"\n  removed {m.STATE_PATH}")

    m.banner("Reset done")
    print("  Next: python 01_seed_data.py")


if __name__ == "__main__":
    main()
