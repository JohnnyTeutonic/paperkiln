#!/usr/bin/env python3
"""runner_multi.py's RunPod backend (--backend runpod; 24 Oct 2026).

The six operations of runner_multi's Transport on a RunPod pod: create (REST POST /pods behind
runpod_api's guardrails, then the boot prelude runpod_prelude.sh over ssh), listed/alive (GET
/pods/{id}), exec (`ssh pod python3` with the code on stdin), put/get (rsync --partial-dir over the
same ssh; one whole file, no 45 MB parts), stop (DELETE /pods/{id}). State lives in the runner's
state.json under "runpod": the live pod, the campaign's network volume, and a spend ledger (every
pod: id, GPU, $/h, data centre, start, stop; every volume: id, GB, data centre, created, deleted).

The volume (SECURE cloud) is created once per campaign in a data centre with the GPU in stock and
mounted at /content, so /content/chat and /content/pk are Colab's paths and outlive any pod: a
relaunch in the same data centre needs no re-upload, the build is reused (same commit), and jobs
resume from their own checkpoints on the volume (runner_multi.volume_has). When that data centre
has no stock, a used volume stays in its original data centre and the runner waits/retries.
Only a volume never referenced by a pod can move automatically. Used retired volumes remain until
all jobs are home and release() runs; a replacement pod's successful prelude is not migration proof.

The pod is terminated (never just stopped: its container disk would still bill) whenever the runner
stops it: queue empty, deadline, a fatal error, SIGTERM/SIGINT/SIGHUP, or interpreter exit (atexit).
A kill -9 leaves it to runpod_sweep.py, which terminates any pod whose runner is not alive.

The store-backed runner on RunPod (30 Nov 2026, paperkiln claude/runpod-store-port). runpod_api.py is the reviewed REST v2
client of claude/token-ladder-chat (v1 was retired on 15 Nov 2026), and from that branch's transport come: the network
volume tiers (STANDARD, then HIGH_PERFORMANCE where a data centre has no STANDARD), one catalogue read for the stock filter
and the tier, the tier and size RunPod answered saved in the ledger, a create RunPod rejects returned as a fault (2) and
never as a shortage, a pod in ERROR given up at once, a volume recorded as deleted not deleted again. This lineage's own
rules are kept as they were: a used volume never moves data centre, the volume is released only when every job is home and
no pod is recorded, transfers stop at the deadline and the cap. Two additions for the store's paths:
  absent()      positive evidence that no pod of this campaign is up (none recorded and none under its name on the
                account, or the API answers that the recorded one is gone): the store's confirmed stop and its "no
                second session beside one that is up" rule read it, as they read the Colab listing;
  cleanup(s)    a bounded window, opened by the runner once it is ending, in which the token's removal from the pod and
                the session's records coming home still run past the deadline or the cap (at most CLEANUP_S seconds).
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import time
import urllib.request

import runpod_api as api

IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"  # official RunPod, CUDA 12.4 devel (nvcc)
# No allowedCudaVersions filter on the create: with it (12.4 to 13.0) RunPod found no L4 host at all (24 Oct
# 2026, EUR-IS-2 and EU-RO-1); the prelude records the host driver's CUDA and refuses one older than 12.0.
KEY = os.path.expanduser("~/.ssh/runpod_ed25519")
REGISTRY = os.path.expanduser("~/.runpod/runners.json")
PRELUDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runpod_prelude.sh")
# An ssh session does not carry the image's environment (24 Oct 2026: no nvcc on PATH, so the VM-side cmake found
# no CUDA compiler; Colab's kernel has it). Every exec first takes PATH, the library paths and the CUDA/NVIDIA/RUNPOD
# variables from the container's own process 1, so the boot and the jobs it starts see what Colab's would.
ENV_PREAMBLE = (
    "import os as _pk_os\n"
    "try:\n"
    "    for _kv in open('/proc/1/environ', 'rb').read().split(bytes(1)):\n"
    "        _k, _s, _v = _kv.decode('utf-8', 'replace').partition('=')\n"
    "        if _s and (_k in ('PATH', 'LD_LIBRARY_PATH', 'LIBRARY_PATH') or _k.startswith(('CUDA', 'NV', 'RUNPOD_'))):\n"
    "            _pk_os.environ[_k] = _v\n"
    "except OSError:\n"
    "    pass\n"
    "if _pk_os.path.isdir('/usr/local/cuda/bin') and '/usr/local/cuda/bin' not in _pk_os.environ.get('PATH', ''):\n"
    "    _pk_os.environ['PATH'] = '/usr/local/cuda/bin:' + _pk_os.environ.get('PATH', '')\n")
UP_SECONDS = 1500  # create -> ssh answering (image pull included) before the pod is given up
DC_FAILS_MOVE = 2   # failed creates before an UNUSED volume may move
OPERATION_POLL_S = 2.0  # bound transfer overspend/deadline latency without remote calls
CLEANUP_S = 900     # the longest clean-up window past the deadline or the cap (cleanup()): about USD 0.22 at USD 0.89 an hour
MIN_RAM, MIN_VCPU = 32, 6  # per GPU: the host floor (RunPod L4 hosts: 6 vCPU/62 GB in EU-RO-1, 12/100 in EUR-IS-2)


def file_sha(path, _cache={}):
    st = os.stat(path)
    k = (path, st.st_size, st.st_mtime_ns)
    if k not in _cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        _cache[k] = h.hexdigest()
    return _cache[k]


def image_digest(image):
    """The tag's digest on Docker Hub, looked up when the pod is created ("repo:tag" only)."""
    m = re.fullmatch(r"([a-z0-9_.-]+)/([a-z0-9_.-]+):([A-Za-z0-9_.-]+)", image)
    if not m:
        return None
    url = f"https://hub.docker.com/v2/repositories/{m.group(1)}/{m.group(2)}/tags/{m.group(3)}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read()).get("digest")
    except (OSError, ValueError):
        return None


RATE_UNKNOWN_USD_PER_HR = 2.0   # a pod whose answer and price lookup give no positive rate is entered at this, never at 0
AMBIGUOUS_WAIT_S = 180          # after a create whose outcome is unknown, no new create for this long (its pod may still appear)


def _rate(x):
    """A positive finite hourly rate, else RATE_UNKNOWN_USD_PER_HR (the ledger never prices a pod at nothing)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return RATE_UNKNOWN_USD_PER_HR
    return x if x > 0 and x == x and x != float("inf") else RATE_UNKNOWN_USD_PER_HR


def _outcome_unknown(e):
    """Whether a failed pod create may still have made a pod: not when the client failed before the POST (its guardrail reads:
    the SSH keys, the pod list, the balance; or the key file) or RunPod answered with a 4xx; yes for a 5xx, no answer or an
    unreadable one."""
    if isinstance(e, OSError):
        return False
    msg = str(e)
    if msg.startswith("POST ") and "/v2/pods" in msg[:60]:   # runpod_api._request: no answer, or an unreadable one, to the POST
        return True
    m = re.match(r"create pod: HTTP (\d+)", msg)            # an answer: a 5xx (or a 2xx without a pod) may have made one
    return bool(m) and not m.group(1).startswith("4")


def _iso_epoch(s):
    """An ISO 8601 time with a zone (RunPod's createdAt) as a Unix time, else None."""
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp() if s else None
    except ValueError:
        return None


def load_registry():
    try:
        return json.load(open(REGISTRY))
    except (OSError, ValueError):
        return {}


def save_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class RunPodTransport:
    backend = "runpod"
    whole_files = True

    def __init__(self, gpu, cloud, volume_gb, datacenter, image, max_usd, commit, name, home, log):
        self.gpu, self.cloud, self.volume_gb, self.dc = gpu, cloud, volume_gb, datacenter
        self.image, self.max_usd, self.commit = image or IMAGE, max_usd, commit
        self.name, self.home, self.log = name, home, log
        self.persistent = cloud == "SECURE"  # network volumes exist in Secure Cloud only
        self.st = None
        self._last = None      # the pod as the API last returned it; None = gone; "error" = API failed
        self._in_stop = False
        self._n = 0
        self.deadline = None  # runner wall-clock deadline, also enforced inside blocking transfers
        self.cleanup_until = None  # the end of the clean-up window (cleanup()), or None

    # ------------------------------------------------------------ state
    def R(self, st=None):
        st = st or self.st
        r = st.d.setdefault("runpod", {})
        r.setdefault("pod", None)
        r.setdefault("volume", None)
        r.setdefault("retired_volumes", [])
        r.setdefault("ledger", {"pods": [], "volumes": []})
        return r

    def attach(self, st):
        self.st = st
        self.R(st)
        st.save()
        os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
        # Under a lock (GPT review, 30 Nov 2026): two runners attaching at once must not drop each other's entry, or the
        # sweep would take the dropped runner's pod for one no runner state records.
        import fcntl
        with open(REGISTRY + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reg = load_registry()
            reg[self.home] = {"name": self.name, "registered": time.time()}
            save_json(REGISTRY, reg)
        atexit.register(self._atexit)
        for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(s, self._signal)

    def _signal(self, signum, frame):
        if self._in_stop:  # never interrupt the terminate call itself
            return
        raise SystemExit(128 + signum)

    def _atexit(self):
        if self.st is not None and (self.R().get("pod") or self.R().get("ambiguous_create")):
            self.stop(self.st)

    def spent(self, st=None):
        return api.ledger_usd(self.R(st)["ledger"])

    def over_budget(self, st):
        if self.max_usd is not None and self.spent(st) >= self.max_usd:
            return f"RunPod spend ${self.spent(st):.2f} reached --max-usd {self.max_usd}; stopping"
        return None

    # ------------------------------------------------------------ ssh / rsync
    def _ssh_opts(self, pod):
        return ["-i", KEY, "-p", str(pod["port"]), "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"UserKnownHostsFile={os.path.join(self.home, 'known_hosts_' + pod['id'])}",
                "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
                "-o", "BatchMode=yes", "-o", "LogLevel=ERROR"]

    def cleanup(self, seconds=CLEANUP_S):
        """The runner is ending (its clean-up: the token off the pod, the session's records home, the stop): transfers run
        past the deadline and the cap for at most `seconds` (never more than CLEANUP_S) from the first call. A second call
        never extends the window. Without it, a store campaign that reached its deadline would stop its pod with the token
        still on it and its records not home, since every exec would be refused."""
        if getattr(self, "cleanup_until", None) is None:
            self.cleanup_until = time.time() + max(0.0, min(float(seconds), CLEANUP_S))
        return self.cleanup_until

    def _operation_limit(self):
        until, deadline = getattr(self, "cleanup_until", None), getattr(self, "deadline", None)
        if until is not None:
            return None if time.time() < until else "the clean-up window has ended"
        if deadline is not None and time.time() >= deadline:
            return "runner deadline reached during transport operation"
        st = getattr(self, "st", None)
        return self.over_budget(st) if st is not None else None

    @staticmethod
    def _kill_owned_group(process):
        """Only the process group created by this _run, never a terminal/other driver."""
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, check=False)
            if process.poll() is None:
                process.kill()
        return process.communicate()  # close pipes and reap our process, including timeout paths

    def _run(self, argv, timeout, stdin_text=None):
        why = self._operation_limit()
        if why:
            raise api.Refused(why)
        # CPython POSIX communicate(timeout) cannot reliably resume a partially written stdin:
        # a retry without input stops selecting its write pipe. A private file avoids that deadlock.
        input_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8") if stdin_text is not None else None
        if input_file is not None:
            input_file.write(stdin_text)
            input_file.seek(0)
        try:
            process = subprocess.Popen(
                argv, stdin=input_file if input_file is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        except BaseException:
            if input_file is not None:
                input_file.close()
            raise
        end = time.monotonic() + timeout
        try:
            while True:
                why = self._operation_limit()
                if why:
                    raise api.Refused(why)  # never let upload_whole retry past the cap/deadline
                remaining = end - time.monotonic()
                if remaining <= 0:
                    out, err = self._kill_owned_group(process)
                    return 124, (out or "") + (err or "") + "TIMEOUT"
                try:
                    out, err = process.communicate(timeout=min(OPERATION_POLL_S, remaining))
                    return process.returncode, (out or "") + (err or "")
                except subprocess.TimeoutExpired:
                    pass  # communicate retains captured output across retries
        except BaseException:
            self._kill_owned_group(process)
            raise
        finally:
            if input_file is not None:
                input_file.close()

    def exec(self, code, timeout=200):
        pod = self.R().get("pod")
        if not pod or not pod.get("ip"):
            return 255, "no pod"
        self._n += 1
        code = ENV_PREAMBLE + code
        f = f"/tmp/pkx/{os.getpid()}_{self._n}.py"
        limit = max(60, int(timeout) - 15)
        # The code goes to a file and python3 runs with stdin from /dev/null, so anything it starts in
        # the background (the boot) holds no handle on the ssh channel.
        remote = (f"mkdir -p /tmp/pkx && cat > {f} && {{ cd /content 2>/dev/null || cd /; }} && "
                  f"timeout {limit} python3 {f} < /dev/null; r=$?; rm -f {f}; exit $r")
        return self._run(["ssh", *self._ssh_opts(pod), f"root@{pod['ip']}", remote], timeout, stdin_text=code)

    def _rsync(self, src, dst, timeout, mkdir=None):
        pod = self.R().get("pod")
        if not pod or not pod.get("ip"):
            return 255, "no pod"
        e = " ".join(["ssh", *map(shlex.quote, self._ssh_opts(pod))])
        argv = ["rsync", "--partial-dir=.rsync-partial", "--timeout=180", "-e", e]
        if mkdir:
            argv += ["--rsync-path", f"mkdir -p {shlex.quote(mkdir)} && rsync"]
        return self._run([*argv, src, dst], timeout)

    # The store's token straight into the pod's tmpfs (GPT and Explore reviews, 30 Nov 2026): on RunPod /content is the
    # network volume, which outlives the pod, so the token never lands there. The bytes go on ssh's stdin, never in exec
    # code or on a command line; the file is made mode 600 under umask 077 and renamed into place.
    # The folder is fixed (the pod's own environment is not consulted), and the write happens only when it, and its parent,
    # are a tmpfs, it is a real folder and not a link, and the token file is not a link (GPT, round 2, 30 Nov 2026).
    TOKEN_DIR = "/dev/shm/pk_store"

    def secret_cmd(self):
        d = shlex.quote(self.TOKEN_DIR)
        p = shlex.quote(os.path.dirname(self.TOKEN_DIR))
        return (f'umask 077 && [ "$(stat -f -c %T {p})" = tmpfs ] && mkdir -p {d} && [ -d {d} ] && [ ! -L {d} ] && '
                f'[ "$(stat -f -c %T {d})" = tmpfs ] && chmod 700 {d} && [ ! -L {d}/token ] && '
                f'cat > {d}/token.tmp$$ && mv -f {d}/token.tmp$$ {d}/token && echo "SECRET_OK {self.TOKEN_DIR}/token"')

    def put_secret(self, src, timeout=120):
        """(0, path on the pod) once the file's bytes are in the pod's tmpfs at TOKEN_DIR/token, else (rc, output)."""
        pod = self.R().get("pod")
        if not pod or not pod.get("ip"):
            return 255, "no pod"
        with open(src) as f:
            data = f.read()
        rc, out = self._run(["ssh", *self._ssh_opts(pod), f"root@{pod['ip']}", self.secret_cmd()], timeout, stdin_text=data)
        want = f"{self.TOKEN_DIR}/token"
        ok = rc == 0 and re.search(r"^SECRET_OK " + re.escape(want) + r"$", out or "", re.M)
        tail = (out or "").replace(data.strip(), "[token]") if data.strip() else (out or "")
        return (0, want) if ok else (rc or 1, tail[-300:])

    def put(self, src, dst, timeout):
        pod = self.R().get("pod") or {}
        return self._rsync(src, f"root@{pod.get('ip')}:{dst}", timeout, mkdir=os.path.dirname(dst))

    def get(self, src, dst, timeout):
        pod = self.R().get("pod") or {}
        return self._rsync(f"root@{pod.get('ip')}:{src}", dst, timeout)

    def _remote_shas(self, paths):
        rc, out = self.exec("import hashlib, json, os\n"
                            f"r = {{}}\nfor p in {list(paths)!r}:\n"
                            "    if os.path.isfile(p):\n"
                            "        h = hashlib.sha256()\n"
                            "        with open(p, 'rb') as f:\n"
                            "            for b in iter(lambda: f.read(1 << 22), b''):\n"
                            "                h.update(b)\n"
                            "        r[p] = [os.path.getsize(p), h.hexdigest()]\n"
                            "print('RSHA', json.dumps(r))\n", timeout=600)
        m = re.search(r"^RSHA (.*)$", out, re.M)
        return json.loads(m.group(1)) if m else None

    def upload_whole(self, src, dst):
        """src to dst.part00 (runner_multi and jobs_vm.py reassemble parts), skipped when dst or dst.part00
        already holds the same bytes (a relaunch on the campaign's volume). RuntimeError on failure."""
        want = file_sha(src)
        have = self._remote_shas([dst, dst + ".part00"])
        if have is None:
            raise RuntimeError(f"upload of {src}: the pod did not answer")
        for p in (dst, dst + ".part00"):
            if have.get(p, [None, None])[1] == want:
                self.log(f"{os.path.basename(src)}: already on the volume ({p}); not uploaded")
                return
        for _ in range(3):
            rc, out = self.put(src, dst + ".part00", 7200)
            if rc == 0:
                return
            self.log(f"upload of {src} failed (rc {rc}: {out.strip()[-120:]}); retrying")
        raise RuntimeError(f"upload of {src} failed")

    def download_whole(self, src, dst, timeout):
        have = self._remote_shas([src])
        if not have or src not in have:
            return 1
        size, sha = have[src]
        rc, _ = self.get(src, dst + ".dltmp", timeout)
        if rc != 0 or not os.path.exists(dst + ".dltmp"):
            return 1
        if os.path.getsize(dst + ".dltmp") != size or file_sha(dst + ".dltmp") != sha:
            os.remove(dst + ".dltmp")
            self.log(f"download of {src}: sha256 mismatch; discarded")
            return 1
        os.replace(dst + ".dltmp", dst)
        return 0

    # ------------------------------------------------------------ the pod
    def _fetch(self):
        pod = self.R().get("pod")
        if not pod:
            self._last = None
            return None
        try:
            p = api.get_pod(pod["id"])
        except api.RunPodError as e:
            self.log(f"RunPod API: {e}")
            self._last = "error"
            return "error"
        self._last = p
        if p:
            ep = api.ssh_endpoint(p)
            if ep and (pod.get("ip"), pod.get("port")) != ep:
                pod["ip"], pod["port"] = ep
                self.st.save()
        return p

    def refresh(self, st):
        self._fetch()

    def listed(self):
        p = self._fetch()
        if isinstance(p, dict) and p.get("desiredStatus") == "RUNNING" and api.ssh_endpoint(p):
            return p["id"]
        return None

    def adopt(self, ep):
        return False  # a pod is ours by its recorded id; listed() already looked for it

    def gone(self, st):
        """The API says the recorded pod no longer runs (or none is recorded): proof, unlike Colab's
        listing, so the relaunch need not wait three ticks."""
        p = self._last
        return p is None or (isinstance(p, dict) and p.get("desiredStatus") in ("EXITED", "TERMINATED"))

    def _campaign_pod(self, p, R):
        """A listed pod is this campaign's: under its name, and mounting no volume or one of this campaign's own (recorded or
        retired), so that a pod of another folder that happens to share the name is never ended or charged here."""
        vols = {(R.get("volume") or {}).get("id")} | {v.get("id") for v in R.get("retired_volumes") or []} \
            | {v.get("id") for v in R["ledger"]["volumes"]}
        mounted = set(p.get("networkVolumeIds") or []) | ({p.get("networkVolumeId")} - {None})
        return p.get("name") == self.name and (not mounted or mounted <= vols)

    def stop_unrecorded(self, st):
        """Terminate every pod of this campaign that the state does not record (a create whose answer was lost: RunPod made
        the pod, this runner never heard its id; Explore and GPT reviews, 30 Nov 2026), as `colab stop -s NAME` stops by name.
        Such a pod never had the prelude, the boot or the token. A create whose outcome is unknown has a provisional ledger
        entry from its POST (create()); the pod found takes it over (its id, its rate), or, when the wait has passed and the
        list shows none, the entry is closed now and the unknown outcome is cleared. A pod whose id the ledger already holds
        (one this runner stopped, still listed as it goes) is terminated again if still running, never entered twice. Best
        effort: an API failure is logged and absent() stays False."""
        R = self.R(st)
        if R.get("creating") and not getattr(self, "_posting", False):
            # a create that a signal or a kill cut short (round 3): its outcome is unknown; charged and looked for from now on
            self._ambiguous(st, R["creating"], "a create was under way when it was cut short")
            R["creating"] = None
            st.save()
        rec = (R.get("pod") or {}).get("id")
        known = {e.get("id") for e in R["ledger"]["pods"]}
        closed = {e.get("id") for e in R["ledger"]["pods"] if e.get("stop")}
        try:
            # an EXITED pod still bills its disk: one whose entry is open is ended (again); one already ended is going
            pods = [p for p in api.list_pods() if p.get("id") != rec and self._campaign_pod(p, R)
                    and p.get("status", p.get("desiredStatus")) != "TERMINATED"
                    and not (p.get("id") in closed and p.get("status", p.get("desiredStatus")) == "EXITED")]
        except (api.RunPodError, OSError) as e:
            self.log(f"RunPod API (pods under {self.name}): {type(e).__name__}: {e}")
            return
        open_prov = [e for e in R["ledger"]["pods"] if e.get("provisional") and not e.get("stop")]
        for p in pods:
            self._in_stop = True
            try:
                ok = api.terminate_pod(p["id"])
            except api.RunPodError as e:
                self.log(f"terminate {p['id']} (unrecorded, named {self.name}): {e}")
                ok = False
            finally:
                self._in_stop = False
            if p["id"] in known:
                if ok:   # an entry an earlier, failed terminate left open is closed now (round 3)
                    for e in R["ledger"]["pods"]:
                        if e.get("id") == p["id"] and not e.get("stop"):
                            e["stop"], e["stopped_by"] = time.time(), "runner (unrecorded pod)"
                    st.save()
                    self.log(f"pod {p['id']} (known, still listed) terminated")
                continue
            if open_prov:   # the lost create's provisional entry becomes this pod's, open until the terminate holds
                e = open_prov.pop(0)
                e.update(id=p["id"], provisional=False, unrecorded=True, usd_per_hr=_rate(p.get("costPerHr") or p.get("cost")))
            else:
                start = _iso_epoch(p.get("createdAt")) or time.time() - UP_SECONDS
                e = {"id": p["id"], "name": self.name, "gpu": self.gpu, "usd_per_hr": _rate(p.get("costPerHr") or p.get("cost")),
                     "dc": p.get("dataCenterId"), "volume": p.get("networkVolumeId"), "start": start, "stop": None,
                     "unrecorded": True}
                R["ledger"]["pods"].append(e)
            known.add(p["id"])
            if ok:
                e["stop"], e["stopped_by"] = time.time(), "runner (unrecorded pod)"
            st.save()
            self.log(f"pod {p['id']} under {self.name}, unrecorded (a lost create answer): "
                     f"{'terminated' if ok else 'NOT terminated yet'}; in the ledger (RunPod ledger ${self.spent(st):.2f})")
        unknown_up = [p for p in pods if p["id"] not in {e.get("id") for e in R["ledger"]["pods"] if e.get("stop")}]
        if not unknown_up:
            # no pod of the campaign is up that the ledger has not closed: provisional entries past the wait are closed (the
            # create made none, or its pod is gone), whether or not the unknown outcome is still flagged (round 3)
            now, changed = time.time(), False
            for e in open_prov:
                if now - e.get("start", now) >= AMBIGUOUS_WAIT_S:
                    e["stop"], e["stopped_by"], changed = now, "runner (no pod appeared)", True
            amb = R.get("ambiguous_create")
            if amb and now - amb.get("at", 0) >= AMBIGUOUS_WAIT_S:
                R.pop("ambiguous_create", None)
                changed = True
            if changed:
                st.save()

    def _ambiguous(self, st, at, why):
        """A create whose outcome is unknown: recorded, with a provisional ledger entry from `at` at RATE_UNKNOWN_USD_PER_HR,
        open until stop_unrecorded() finds its pod (the entry becomes that pod's) or, the wait over, finds none (closed)."""
        R = self.R(st)
        R["ambiguous_create"] = {"at": at, "why": why}
        R["ledger"]["pods"].append({"id": f"unknown-create-{int(at)}", "name": self.name, "gpu": self.gpu,
                                    "usd_per_hr": RATE_UNKNOWN_USD_PER_HR, "dc": None, "volume": (R.get("volume") or {}).get("id"),
                                    "start": at, "stop": None, "provisional": True})

    def stop(self, st):
        """Terminate the recorded pod and close its ledger entry, and every unrecorded pod of this campaign. Idempotent."""
        R = self.R(st)
        self.stop_unrecorded(st)
        pod = R.get("pod")
        if not pod:
            return
        self._in_stop = True
        try:
            for i in range(3):
                try:
                    if api.terminate_pod(pod["id"]):
                        break
                except api.RunPodError as e:
                    self.log(f"terminate {pod['id']}: {e}")
                time.sleep(5 * (i + 1))
            else:
                self.log(f"pod {pod['id']} NOT terminated; runpod_sweep.py will retry")
                return
            now = time.time()
            for e in R["ledger"]["pods"]:
                if e["id"] == pod["id"] and not e.get("stop"):
                    e["stop"], e["stopped_by"] = now, "runner"
            R["last_stopped"] = pod["id"]   # absent() still asks this id's own GET (GPT, 30 Nov 2026)
            R["pod"] = None
            st.d["endpoint"] = None
            st.save()
            self.log(f"pod {pod['id']} terminated (RunPod ledger ${self.spent(st):.2f})")
        finally:
            self._in_stop = False

    def lose_pod(self, st):
        """The pod loss drill: the provider ends the pod and this runner's state is left as a host failure leaves it."""
        pod = self.R(st).get("pod")
        return bool(pod) and api.terminate_pod(pod["id"])

    def volume_present(self, st):
        vol = self.R(st).get("volume")
        return bool(vol) and any(v.get("id") == vol["id"] for v in api.list_volumes())

    def absent(self):
        """True only on positive evidence that no pod of this campaign is up: the account's pod list answers and holds no
        pod of this campaign (by name, or by the recorded or last stopped id) that is not TERMINATED, and the recorded pod and
        the one this runner stopped last each answer their own GET that they do not exist (or are TERMINATED). Any API
        failure, or such a pod that still exists is not absent. The store's rules
        read this where they read the Colab listing: a stop is confirmed by it, and no pod is created while it is False, so
        that two couriers never push to one branch."""
        R = self.R() if self.st is not None else {}
        ids = [i for i in ((R.get("pod") or {}).get("id"), R.get("last_stopped")) if i]
        try:
            pods = api.list_pods()
            if any(p.get("status", p.get("desiredStatus")) != "TERMINATED"
                   and (p.get("name") == self.name or p.get("id") in ids) for p in pods):
                return False
            for i in ids:
                p = api.get_pod(i)
                if p is not None and p.get("status", p.get("desiredStatus")) != "TERMINATED":
                    return False
        except (api.RunPodError, OSError) as e:
            self.log(f"RunPod API (absent): {type(e).__name__}: {e}")
            return False
        return True

    def release(self, st):
        """The campaign is home: delete its volume(s)."""
        R = self.R(st)
        jobs = st.d.get("jobs")
        if (st.d.get("campaign_home") is not True or not isinstance(jobs, dict) or not jobs
                or R.get("pod") or st.d.get("endpoint") or R.get("creating") or any(
                    not isinstance(job, dict) or job.get("home") is not True for job in jobs.values())):
            raise api.Refused("volume release requires all campaign jobs home and no active pod")
        vols = [v for v in [R.get("volume")] + R["retired_volumes"] if v]
        for v in vols:
            self._delete_volume(st, v)
        if R.get("volume") and R["volume"].get("deleted"):
            R["volume"] = None
        R["retired_volumes"] = [v for v in R["retired_volumes"] if not v.get("deleted")]
        st.save()

    def _delete_volume(self, st, v):
        if v.get("deleted"):   # deleted and recorded already (a restart between two saves): its time is never moved (21 Nov 2026)
            return True
        try:
            if api.delete_volume(v["id"]):
                v["deleted"] = time.time()
                for e in self.R(st)["ledger"]["volumes"]:
                    if e["id"] == v["id"]:
                        e["deleted"] = v["deleted"]
                st.save()
                self.log(f"volume {v['id']} ({v['dc']}) deleted")
                return True
        except api.RunPodError as e:
            self.log(f"delete volume {v['id']}: {e}")
        return False

    def _stocked(self, cat=None):
        # a campaign with a network volume runs only where one of its accepted tiers exists (17 Nov 2026), STANDARD data
        # centres first (21 Nov 2026)
        return api.stocked_dcs(self.gpu, MIN_RAM, MIN_VCPU, secure=self.cloud == "SECURE",
                               volume_type=api.VOLUME_TYPES if self.persistent else None, cat=cat)

    def _listed_tier(self, vol_id):
        """The volume's tier from RunPod's volume list when it is one the ledger prices, else None. Best effort: any failure to
        read the list is logged and gives None (the volume is already saved, priced at the dearest rate)."""
        try:
            t = next((v.get("type") for v in api.list_volumes() if isinstance(v, dict) and v.get("id") == vol_id), None)
        except Exception as e:  # noqa: BLE001
            self.log(f"volume {vol_id}: the volume list could not be read for its tier: {type(e).__name__}: {e}")
            return None
        if not api.priced(t):
            self.log(f"volume {vol_id}: the volume list gives its tier as {t!r}")
            return None
        return t

    def _volume_used(self, st, vol):
        """A pod reference means potentially irreplaceable progress, including failed boots.
        Legacy pod records without a volume binding are uncertain, hence protected too.
        """
        R = self.R(st)
        pods = R["ledger"]["pods"]
        live = R.get("pod")
        unbound_live = live and not any(p.get("id") == live.get("id") for p in pods)
        return bool(unbound_live) or any(
            p.get("volume") == vol["id"] or "volume" not in p for p in pods)

    def _retire(self, st, vol):
        """The campaign leaves this volume: deleted now when no pod ever ran on it (nothing to lose), else
        kept until the entire campaign is home (release), never just until a replacement pod is up. A volume that moves is
        already in retired_volumes, saved there with its replacement (GPT, 21 Nov 2026), and is listed there once."""
        R = self.R(st)
        if not self._volume_used(st, vol) and self._delete_volume(st, vol):
            R["retired_volumes"] = [v for v in R["retired_volumes"] if v.get("id") != vol["id"]]
            st.save()
            return
        if not any(v.get("id") == vol["id"] for v in R["retired_volumes"]):
            R["retired_volumes"].append(vol)
        st.save()

    def _volume_for_create(self, st):
        """(data centre, volume or None) for the next pod; creates the volume when needed."""
        R = self.R(st)
        vol = R.get("volume")
        if not self.persistent:
            stocked = [self.dc] if self.dc else self._stocked()
            if not stocked:
                raise api.RunPodError(f"no {self.gpu} in stock in any data centre")
            return stocked[0], None
        if self.dc:
            # a used volume never switches data centre: refused first, before any provider call or state change
            if vol and vol["dc"] != self.dc and self._volume_used(st, vol):
                raise api.Refused("used volume cannot switch data centre without operator-verified migration; "
                                  "preserve its checkpoints and resume in " + vol["dc"])
            cat = api.catalog()
            # a data centre given by hand is checked before a volume is retired or asked for there (GPT, 17 Nov 2026)
            tier = api.volume_tier(self.dc, cat)
            if tier is None:
                raise api.RunPodError(f"--datacenter {self.dc} offers no network volume of the tiers {list(api.VOLUME_TYPES)}; "
                                      "choose one that does (runpod_api.volume_dcs) or leave the choice to the stock")
            # A campaign that moves keeps its old (unused: refused above otherwise) volume as its volume until the new one is
            # created and recorded: a create that fails retires and deletes nothing (Explore and GPT reviews, 21 Nov 2026).
            old, stays = None, False
            if vol and vol["dc"] != self.dc:
                old, vol = vol, None
            dc, cands = self.dc, [self.dc]
        else:
            if vol and self._volume_used(st, vol):
                # Stock metadata and repeated create failures cannot authorize losing partial results.
                # Try the same DC; the provider's no-stock response is a safe retry, never migration.
                return vol["dc"], vol
            cat = api.catalog()   # one read for the stock filter and the tier, so that the two agree (21 Nov 2026)
            stocked = self._stocked(cat)
            if vol and vol["dc"] in stocked and R.get("dc_fails", 0) < DC_FAILS_MOVE:
                return vol["dc"], vol
            if not stocked:
                raise api.RunPodError(f"no {self.gpu} in stock in any data centre that offers a network volume of the tiers "
                                      f"{list(api.VOLUME_TYPES)}")
            old, stays = None, False
            if vol:   # unused (a used one returned above): it may move, and is retired once its replacement is recorded
                others = [d for d in stocked if d != vol["dc"]]
                if not others and vol["dc"] in stocked:
                    return vol["dc"], vol
                stays = vol["dc"] in stocked
                self.log(f"{vol['dc']}: no {self.gpu} (stock {stocked}, {R.get('dc_fails', 0)} failed creates); "
                         "moving the campaign to a new volume (full prepare)")
                old, vol = vol, None
                stocked = others
            dc, cands, tier = stocked[0], stocked, None
        if vol:
            return dc, vol
        # The volume is asked for in each candidate in turn while RunPod rejects it (a rejection creates nothing), so a data
        # centre that refuses does not hold the campaign back from the next one (GPT, 21 Nov 2026). Any other failure stops
        # here: RunPod may have created a volume this process did not hear about. The tier is the first accepted one the data
        # centre offers (STANDARD, then HIGH_PERFORMANCE), recorded in the state and the ledger, which prices it.
        # After a volume create whose outcome is unknown (its answer lost, or the runner ended during it; GPT and Explore,
        # 30 Nov 2026), volumes under this campaign's name that the state does not record are looked for in every data
        # centre: one in a candidate data centre is taken as the campaign's volume, priced from that create's time; any other
        # is entered in the ledger and retired (no pod ever ran on it, so it is deleted). A volume recorded or retired is
        # never taken. The intent is saved before every volume POST, so a runner killed during one leaves it to be found.
        v, amb = None, R.get("ambiguous_volume")
        if amb:
            known = {x.get("id") for x in R["ledger"]["volumes"]} | {x.get("id") for x in R["retired_volumes"]}
            try:
                lost = [x for x in api.list_volumes() if x.get("name") == f"{self.name}-vol" and x.get("id") not in known]
            except api.RunPodError as e:
                raise api.RunPodError(f"the volume list could not be read after a volume create of unknown outcome: {e}") from None
            for x in lost:
                xdc = x.get("dataCenterId", x.get("dataCenter"))
                if v is None and xdc in cands:
                    v, dc = x, xdc
                    tier = x.get("type") if api.priced(x.get("type")) else (tier or api.volume_tier(dc, cat))
                    self.log(f"volume {x['id']} ({self.name}-vol, {dc}) is not in the state (a create of unknown outcome): "
                             "taken as the campaign's volume")
                    continue
                stray = {"id": x["id"], "dc": xdc, "gb": x.get("size") or self.volume_gb, "type": x.get("type"),
                         "type_asked": x.get("type"), "created": amb}
                R["ledger"]["volumes"].append(dict(stray, name=x.get("name"), stray=True))
                R["retired_volumes"].append(stray)
                st.save()
                self.log(f"volume {x['id']} ({self.name}-vol, {xdc}) is not in the state and not where the campaign runs: "
                         "entered in the ledger and retired")
                self._retire(st, stray)
        rejected = None
        try:
            if v is None:
                for d in cands:
                    t = tier if self.dc else api.volume_tier(d, cat)
                    if t is None:
                        raise api.RunPodError(f"{d} offers no network volume of the tiers {list(api.VOLUME_TYPES)}")
                    R["ambiguous_volume"] = amb or time.time()   # the intent, saved before the POST
                    st.save()
                    try:
                        v = api.create_volume(f"{self.name}-vol", self.volume_gb, d, t)
                        dc, tier = d, t
                        break
                    except api.Rejected as e:   # RunPod refused it: nothing was made
                        rejected = e
                        self.log(f"volume in {d} ({t}) rejected by RunPod: {e}")
                        if not amb:
                            R.pop("ambiguous_volume", None)
                else:
                    raise rejected
        except (api.RunPodError, OSError):
            if stays:
                # a move away from a data centre that still has stock failed: its failed-create count starts again, so the
                # next attempts use the campaign's own volume there before a move is tried again (Explore, 21 Nov 2026);
                # create() saves it with the failure
                R["dc_fails"] = 0
                self.log(f"the move failed; the campaign stays on its volume in {old['dc']} for now")
            raise
        size = v.get("size")
        gb = max(self.volume_gb, size) if isinstance(size, int) and not isinstance(size, bool) else self.volume_gb
        # The size and tier RunPod answered, with the tier asked for, saved at once: the ledger prices the dearer of the two.
        adopted = bool(amb) and v.get("id") not in {x.get("id") for x in R["ledger"]["volumes"]} and "type_asked" not in v
        vol = {"id": v["id"], "dc": dc, "gb": gb, "type": v.get("type"), "type_asked": tier,
               "created": amb if adopted else time.time()}
        R["volume"] = vol
        R["dc_fails"] = 0
        R.pop("ambiguous_volume", None)
        R["ledger"]["volumes"].append(dict(vol, name=v.get("name")))
        if old:
            R["retired_volumes"].append(old)   # in the same save as its replacement (GPT, 21 Nov 2026)
        st.save()
        if not api.priced(vol["type"]):
            # An answer that names no tier the ledger prices (the v2 schema requires one) is checked once against the volume
            # list, after the volume is saved; if that names none either, it stays priced at the dearest rate
            # (runpod_api.volume_entry_rate), and the pod is not held back.
            t = self._listed_tier(vol["id"])
            if t:
                vol["type"] = t
                for e in R["ledger"]["volumes"]:
                    if e["id"] == vol["id"]:
                        e["type"] = t
                st.save()
        typ = vol["type"]
        shown = typ if api.priced(typ) else f"tier unconfirmed ({typ!r}), priced at the dearest rate"
        self.log(f"volume {vol['id']} created in {dc} ({gb} GB, {shown}" + (f", asked for {tier}" if typ != tier else "") + ")")
        if old:
            self._retire(st, old)   # unused: deleted now (a used volume never moves)
        return dc, vol

    def create(self, st):
        """(0, pod id) once the pod answers over ssh and the prelude has run; (1, why) otherwise
        (the runner logs it and retries next tick). A pod that fails to come up is terminated."""
        R = self.R(st)
        ending = getattr(self, "cleanup_until", None) is not None
        why = ("the runner is ending (clean-up): no pod is created" if ending else None) \
            or self._operation_limit() or self.over_budget(st)
        if why:
            return 1, f"refused: {why}"
        try:
            dc, vol = self._volume_for_create(st)
            pub = open(KEY + ".pub").read().strip()
            body = {"name": self.name, "imageName": self.image, "computeType": "GPU", "cloudType": self.cloud,
                    "gpuTypeIds": [api.gpu_id(self.gpu)], "gpuCount": 1, "dataCenterIds": [dc],
                    "containerDiskInGb": 30 if vol else self.volume_gb,
                    "volumeInGb": 0, "ports": ["22/tcp"], "env": {"PUBLIC_KEY": pub}, "interruptible": False,
                    "minRAMPerGPU": MIN_RAM, "minVCPUPerGPU": MIN_VCPU}
            if vol:
                body.update(networkVolumeId=vol["id"], volumeMountPath="/content")
            else:
                body["supportPublicIp"] = True
            digest = image_digest(self.image)
            # the placement takes time and may record a volume: the deadline and the cap again, before the pod (GPT, 21 Nov 2026)
            why = self._operation_limit() or self.over_budget(st)
            if why:
                st.save()
                return 1, f"refused: {why}"
            if R.get("creating"):   # a runner that ended during a create (a kill): its outcome is unknown (GPT, 30 Nov 2026)
                self._ambiguous(st, R["creating"], "a create was under way when the runner ended")
                R["creating"] = None
                st.save()
            amb = R.get("ambiguous_create") or {}
            if amb and time.time() - amb.get("at", 0) < AMBIGUOUS_WAIT_S:
                # an earlier create's outcome is unknown: its pod may still appear (stop() ends any pod under the name)
                return 1, (f"waiting {AMBIGUOUS_WAIT_S} s after a create whose outcome is unknown "
                           f"({time.time() - amb['at']:.0f} s so far)")
            R["creating"] = time.time()
            st.save()
            t_post = time.time()
            self._posting = True
            try:
                pod = api.create_pod(body)
            except (api.Refused, api.Rejected):   # neither says anything about this data centre's stock
                R["creating"] = None
                raise
            except (api.RunPodError, OSError) as e:
                R["creating"] = None
                if vol:
                    R["dc_fails"] = R.get("dc_fails", 0) + 1
                # No answer, a 5xx or an unreadable answer to the POST: RunPod may have made the pod. It is charged
                # provisionally, looked for by name at the next stop (stop_unrecorded), and no create is sent for
                # AMBIGUOUS_WAIT_S (GPT, 30 Nov 2026). A failure that made nothing (a guardrail's read before the POST, a 4xx
                # answer) is not (round 3).
                if _outcome_unknown(e):
                    self._ambiguous(st, t_post, str(e)[:300])
                raise
            finally:
                self._posting = False
            R["creating"] = None   # a signal during the POST leaves it set: the next stop takes it for an unknown outcome
            # The id first, before any further call (GPT, 30 Nov 2026): a price lookup that fails must not lose the pod.
            R["pod"] = {"id": pod["id"], "ip": None, "port": None, "dc": dc, "created": time.time()}
            entry = {"id": pod["id"], "name": self.name, "gpu": self.gpu, "usd_per_hr": RATE_UNKNOWN_USD_PER_HR,
                     "dc": dc, "volume": vol["id"] if vol else None, "start": t_post, "stop": None, "image": self.image,
                     "image_digest": digest, "vcpu": pod.get("vcpuCount"), "memory_gb": pod.get("memoryInGb")}
            R["ledger"]["pods"].append(entry)
            R["dc_fails"] = 0
            R.pop("create_rejected", None)
            R.pop("ambiguous_create", None)
            for e in R["ledger"]["pods"]:   # no pod of an earlier unknown create was up (absent() held): its charge ends
                if e.get("provisional") and not e.get("stop"):
                    e["stop"], e["stopped_by"] = t_post, "runner (no pod appeared before the next create)"
            st.d["endpoint"] = pod["id"]
            st.save()
            rate = pod.get("costPerHr") or pod.get("adjustedCostPerHr")
            if not rate:
                try:
                    rate = api.gpu_price(self.gpu, self.cloud)
                except api.RunPodError as e:
                    self.log(f"price of {self.gpu}: {e}")
            entry["usd_per_hr"] = rate = _rate(rate)   # from the POST's start; an unknown rate stays RATE_UNKNOWN_USD_PER_HR
            st.save()
            self.log(f"pod {pod['id']} created in {dc} ({self.gpu}, ${float(rate):.3f}/h, {self.cloud}); "
                     f"waiting for ssh")
            info = self._wait_up(pod["id"])
            if not info:
                self.stop(st)
                return 1, "pod did not come up (ssh) in time; terminated"
            ok, tail = self._prelude(info, digest, dc, rate)
            if not ok:
                self.log(f"prelude failed: {tail}")
                self.stop(st)
                return 1, "prelude failed; pod terminated"
            for v in list(R["retired_volumes"]):
                if not self._volume_used(st, v):
                    self._delete_volume(st, v)
            R["retired_volumes"] = [v for v in R["retired_volumes"] if not v.get("deleted")]
            st.save()
            return 0, pod["id"]
        except api.Refused as e:
            st.save()
            return 1, f"refused: {e}"
        except api.Rejected as e:   # RunPod refused the request itself: a fault to be read, not logged as a shortage
            n = (R.get("create_rejected") or {}).get("n", 0) + 1
            R["create_rejected"] = {"n": n, "last": str(e), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            st.save()
            self.log(f"CREATE REJECTED by RunPod ({n} in a row): {e}")
            return 2, f"rejected: {e}"
        except (api.RunPodError, OSError) as e:
            st.save()
            return 1, f"{type(e).__name__}: {e}"

    def _wait_up(self, pod_id):
        t0 = time.time()
        while time.time() - t0 < UP_SECONDS:
            why = self._operation_limit()
            if why:
                raise api.Refused(why)
            p = self._fetch()
            if p is None:
                self.log(f"pod {pod_id} vanished while starting")
                return None
            if isinstance(p, dict) and p.get("desiredStatus") == "ERROR":   # REST v2's actual state: it will not come up
                self.log(f"pod {pod_id} is in ERROR while starting")
                return None
            if isinstance(p, dict) and p.get("desiredStatus") == "RUNNING" and api.ssh_endpoint(p):
                rc, out = self.exec("print('SSH_OK')\n", timeout=60)
                if "SSH_OK" in out:
                    self.log(f"pod {pod_id} answers at {self.R()['pod']['ip']}:{self.R()['pod']['port']} "
                             f"after {time.time() - t0:.0f} s")
                    return p
            time.sleep(15)
        self.log(f"pod {pod_id}: no ssh after {UP_SECONDS} s")
        return None

    def _prelude(self, pod, digest, dc, rate):
        provider = {"provider": "runpod", "pod_id": pod["id"], "image": self.image, "image_digest": digest,
                    "image_digest_source": "Docker Hub tag lookup when the pod was created",
                    "datacenter": dc, "cloud": self.cloud, "gpu_type_id": api.gpu_id(self.gpu),
                    "usd_per_hr": float(rate), "volume": (self.R().get("volume") or {}).get("id"),
                    "machine": {k: (pod.get("machine") or {}).get(k) for k in
                                ("gpuTypeId", "location", "dataCenterId", "secureCloud", "diskThroughputMBps",
                                 "maxDownloadSpeedMbps", "maxUploadSpeedMbps")},
                    "memory_gb": pod.get("memoryInGb"), "vcpu": pod.get("vcpuCount")}
        script = open(PRELUDE).read()
        rc, out = self.exec(
            "import json, os, subprocess\n"
            f"open('/tmp/pk_prelude.sh', 'w').write({script!r})\n"
            f"p = subprocess.run(['bash', '/tmp/pk_prelude.sh', {self.commit!r}], capture_output=True, text=True)\n"
            "os.makedirs('/content/chat', exist_ok=True)\n"
            "open('/content/chat/prelude.log', 'a').write(p.stdout + p.stderr)\n"
            f"json.dump({provider!r}, open('/content/chat/provider.json.tmp', 'w'), indent=1)\n"
            "os.replace('/content/chat/provider.json.tmp', '/content/chat/provider.json')\n"
            "print('PRELUDE_RC', p.returncode)\n"
            "print((p.stdout + p.stderr)[-1500:])\n", timeout=1800)
        m = re.search(r"^PRELUDE_RC (-?\d+)$", out, re.M)
        ok = bool(m) and m.group(1) == "0"
        tail = " | ".join(ln for ln in out.strip().splitlines()[-12:] if ln.strip())
        self.log(f"prelude {'done' if ok else 'FAILED'}: {tail[-600:]}")
        return ok, tail
