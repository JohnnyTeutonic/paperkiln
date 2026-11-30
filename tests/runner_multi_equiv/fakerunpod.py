#!/usr/bin/env python3
"""A stand-in for RunPod (REST v2 and GraphQL, as runpod_api._request sends them) and for ssh and rsync, over fakecolab_store.py's
one simulated VM, so that runner_multi.py --backend runpod --ckpt-store hf runs end to end on local disk
(tests/test_runpod_store.py). Nothing leaves the machine.

    request(method, url, body, timeout)   runpod_api._request's stand-in (the wrapper installs it)
    fakerunpod.py ssh ARGV...              the `ssh` on the runner's PATH: the code on stdin runs as `colab exec` on the fake VM
    fakerunpod.py rsync ARGV...            the `rsync` on the runner's PATH: `colab upload` or `colab download` on the fake VM

A pod is the fake VM: a create is `colab new` (with "keep_vm", /content outlives the pod, as a network volume does), a
terminate is `colab stop`. A pod whose VM the scenario took away (fakecolab's "reclaim_at") reads as gone, as RunPod answers a
pod a host failure ended. The account lives in FAKE_ROOT/fake.json under "rp"; every API call is one line of FAKE_ROOT/api.log.
Scenario keys: "rp_terminate_fail" (every terminate answers 500 and the pod stays up), "rp_create_lost": N (the next N
creates make their pod and answer 502), "rp_linger": N (a terminated pod stays listed as EXITED for N list reads),
"rp_balance" (default 50). The store's token, sent by put_secret on ssh's stdin, lands in PK_STORE_TOKEN_DIR (the pod's tmpfs);
FAKE_ROOT/secrets.log records where and how many bytes, never the bytes. Claude Opus 5.5, 30 Nov 2026."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse

ROOT = os.environ["FAKE_ROOT"]
FJ = os.path.join(ROOT, "fake.json")
EQ = os.path.dirname(os.path.abspath(__file__))
CLI = [sys.executable, os.path.join(EQ, "fakecolab_store.py")]
DC = "EU-RO-1"
GPU = "NVIDIA L4"


def load():
    return json.load(open(FJ))


def save(d):
    with open(FJ + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(FJ + ".tmp", FJ)


def cli(*argv, stdin=None):
    p = subprocess.run([*CLI, *argv], capture_output=True, text=True, input=stdin)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def note(entry):
    with open(os.path.join(ROOT, "api.log"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def account(d):
    return d.setdefault("rp", {"pods": {}, "volumes": {}, "n": 0})


def live(d, pid):
    """The pod is up: created, not terminated, and its VM still there (a reclaim is a host failure that ended it)."""
    p = account(d)["pods"].get(pid)
    if not p or p["status"] == "TERMINATED":
        return False
    if not d.get("alive") or d.get("rp_live") != pid:
        p["status"] = "TERMINATED"
        return False
    return True


def pod_json(pid, p):
    return {"id": pid, "name": p["name"], "status": "RUNNING", "cost": 0.69, "cloud": "SECURE", "dataCenterId": DC,
            "createdAt": p.get("createdAt"),
            "gpu": {"id": GPU, "count": 1, "vcpuCount": 8, "memory": 62},
            "mounts": {"network": [{"volumeId": p["volume"], "path": "/content"}]} if p.get("volume") else {},
            "ssh": {"direct": {"host": "203.0.113.7", "port": 40122}}}


def page(key, items):
    return {key: items, "pagination": {"hasNextPage": False, "nextCursor": None}}


def request(method, url, body=None, timeout=60):
    u = urllib.parse.urlsplit(url)
    path = u.path
    d = load()
    acct = account(d)
    note({"method": method, "path": path, "body": body,
          "live_pods": sum(1 for pid in list(acct["pods"]) if live(d, pid))})
    out = route(d, acct, method, path, body)
    save(d)
    return out


def route(d, acct, method, path, body):
    if path == "/graphql":
        q = body["query"]
        if "myself" in q:
            return 200, {"data": {"myself": {"clientBalance": float(d.get("rp_balance", 50.0)), "currentSpendPerHr": 0.0}}}
        if "lowestPrice" in q:
            return 200, {"data": {"gpuTypes": [{"lowestPrice": {"stockStatus": "High"}}]}}
        if "securePrice" in q:
            return 200, {"data": {"gpuTypes": [{"id": GPU, "securePrice": 0.69, "communityPrice": 0.44}]}}
        return 400, {"error": "unknown query"}
    if path == "/v2/catalog/datacenters":
        return 200, {"dataCenters": [{"id": DC, "networkVolumeTypes": ["STANDARD"],
                                      "gpuAvailability": [{"id": GPU, "availability": "HIGH"}]}]}
    if path == "/v2/account/ssh-keys":
        return 200, {"keys": [{"name": "runner"}]}
    if path == "/v2/pods" and method == "GET":
        out = [pod_json(pid, p) for pid, p in acct["pods"].items() if live(d, pid)]
        for pid, p in acct["pods"].items():   # "rp_linger": a terminated pod stays listed as EXITED for a few reads
            if p["status"] == "TERMINATED" and p.get("linger", 0) > 0:
                p["linger"] -= 1
                out.append(dict(pod_json(pid, p), status="EXITED", ssh={}))
        return 200, page("pods", out)
    if path == "/v2/pods" and method == "POST":
        acct["n"] += 1
        pid = f"fakepod{acct['n']}"
        vol = ((body.get("mounts") or {}).get("network") or [{}])[0].get("volumeId")
        save(d)
        rc, out = cli("new", "-s", body["name"])
        d.clear()
        d.update(load())
        acct = account(d)
        if rc != 0:
            return 500, {"error": out}
        acct["pods"][pid] = {"name": body["name"], "status": "RUNNING", "volume": vol, "body": body,
                             "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        d["rp_live"] = pid
        if d.get("rp_create_lost", 0) > 0:   # "rp_create_lost": N: RunPod makes the pod and the answer is lost (a 502)
            d["rp_create_lost"] -= 1
            return 502, {"error": "Bad Gateway"}
        return 201, pod_json(pid, acct["pods"][pid])
    m = re.fullmatch(r"/v2/pods/([^/]+)", path)
    if m:
        pid = m.group(1)
        if method == "GET":
            return (200, pod_json(pid, acct["pods"][pid])) if live(d, pid) else (404, {"error": '{"title": "Not Found"}'})
        if method == "DELETE":
            if not live(d, pid):
                return 404, {"error": '{"title": "Not Found"}'}
            if d.get("rp_terminate_fail"):
                return 500, {"error": "Internal Server Error"}
            save(d)
            cli("stop", "-s", acct["pods"][pid]["name"])
            d.clear()
            d.update(load())
            account(d)["pods"][pid]["status"] = "TERMINATED"
            account(d)["pods"][pid]["linger"] = int(d.get("rp_linger", 0))
            return 204, None
    if path == "/v2/network-volumes" and method == "GET":
        return 200, page("networkVolumes", [dict(v, id=vid) for vid, v in acct["volumes"].items() if not v.get("deleted")])
    if path == "/v2/network-volumes" and method == "POST":
        vid = f"fakevol{len(acct['volumes']) + 1}"
        acct["volumes"][vid] = {"name": body["name"], "size": body["size"], "dataCenter": body["dataCenter"], "type": body["type"]}
        return 201, dict(acct["volumes"][vid], id=vid)
    m = re.fullmatch(r"/v2/network-volumes/([^/]+)", path)
    if m and method == "DELETE":
        v = acct["volumes"].get(m.group(1))
        if not v or v.get("deleted"):
            return 404, {"error": '{"title": "Not Found"}'}
        v["deleted"] = True
        return 204, None
    return 404, {"error": f"no route {method} {path}"}


def ssh(argv):
    """`ssh OPTS root@HOST REMOTE` with the code on stdin (runpod_transport.exec): the code runs as `colab exec` on the fake VM."""
    code = sys.stdin.read()
    if argv and "SECRET_OK" in argv[-1]:
        # runpod_transport.put_secret: the bytes on stdin into the pod's tmpfs (the fake's PK_STORE_TOKEN_DIR), mode 600
        d = os.environ.get("PK_STORE_TOKEN_DIR", "/dev/shm/pk_store")
        if not load().get("alive"):
            print("ssh: connect to host: Connection refused")
            return 255
        os.makedirs(d, mode=0o700, exist_ok=True)
        fd = os.open(os.path.join(d, "token.tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(code)
        os.replace(os.path.join(d, "token.tmp"), os.path.join(d, "token"))
        with open(os.path.join(ROOT, "secrets.log"), "a") as f:   # what was sent, never the bytes
            f.write(json.dumps({"to": os.path.join(d, "token"), "bytes": len(code)}) + "\n")
        print(f"SECRET_OK {os.path.join(d, 'token')}")
        return 0
    path = os.path.join(ROOT, f"ssh_code_{os.getpid()}.py")
    with open(path, "w") as f:
        f.write(code)
    rc, out = cli("exec", "-s", "rp", "-f", path)
    os.remove(path)
    # fakecolab runs the code on the VM's local paths: what it prints is put back on the pod's own (/content/...), as a real
    # pod would print them (runpod_transport._remote_shas keys its answer by path)
    sys.stdout.write(out.replace(os.path.join(ROOT, "vm") + "/", "/content/"))
    return rc


def rsync(argv):
    """`rsync OPTS SRC DST`, one side root@HOST:PATH (runpod_transport._rsync): `colab upload` or `colab download`."""
    src, dst = argv[-2], argv[-1]
    if re.match(r"root@[^:]+:", dst):
        rc, out = cli("upload", "-s", "rp", src, dst.split(":", 1)[1])
    elif re.match(r"root@[^:]+:", src):
        rc, out = cli("download", "-s", "rp", src.split(":", 1)[1], dst)
    else:
        return 2
    sys.stdout.write(out)
    return rc


if __name__ == "__main__":
    sys.exit({"ssh": ssh, "rsync": rsync}[sys.argv[1]](sys.argv[2:]))
