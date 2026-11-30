"""The store-backed runner on RunPod (runner_multi.py --backend runpod --ckpt-store hf; paperkiln claude/runpod-store-port,
Claude Opus 5.5, 30 Nov 2026). Nothing here spends or talks to RunPod or the hub.

End to end: the real runner, the real RunPod transport and REST v2 client, the real store ("dir:") and the real restore and
courier drive one simulated VM. RunPod's API is tests/runner_multi_equiv/fakerunpod.py (installed as runpod_api._request); ssh
and rsync on the runner's PATH are its shims onto fakecolab_store.py's VM; the pod's prelude is the real prelude's clean-up
part. What is held:
  create, status, upload, fetch, store start-up, store release, clean-up, pod termination and watchdog registration, with a
  pod lost at the provider and the replacement pod resuming from the store on the same volume;
  no pod is ever created while another of the campaign is up;
  a folder that is home rents nothing and ends clean;
  a stop RunPod does not confirm is STOP_UNRESOLVED, exit 4, and the volume is kept;
  at the deadline the token still comes off the pod and the session's records still come home (the clean-up window);
  runpod_sweep.py, run afterwards, finds nothing of a finished campaign to act on.
Plus the transport's absent() and clean-up window, and the prelude's removal of a stale store token, on their own.
Run on ext4 (pytest's tmp_path), not OneDrive.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CC = ROOT / "tools" / "colab_chat"
EQ = ROOT / "tests" / "runner_multi_equiv"
sys.path.insert(0, str(EQ))
sys.path.insert(0, str(CC))
os.environ.setdefault("FAKE_ROOT", str(EQ))  # fakecolab reads it at import; only blob() and BIG are used here
import fakecolab  # noqa: E402
import hf_store  # noqa: E402
import runpod_transport as rt  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake ssh and rsync are POSIX shell wrappers")
TOKEN = "hf_FAKEtokenFAKEtokenFAKEtoken0123"
COMMIT = "abc123" + "0" * 34
JOBS = {"jobs": [
    {"name": "data", "cmd": ["x"], "outputs": ["out.txt"]},
    {"name": "pt", "model_name": "m", "after": "data", "snapshot_steps": [100], "store_branch": "ckpt-N",
     "env": {"MICROTORCH_CHECKPOINT_TXN": "1"}, "spec": {}},
    {"name": "rung_100", "after": "data", "rung_of": {"job": "pt", "step": 100}, "light": True, "cmd": ["r"],
     "outputs": ["rung.json"]},
]}

WRAP = """import importlib.util, json, os, sys, time, types
spec = importlib.util.spec_from_file_location("runner_multi", sys.argv[1])
rm = importlib.util.module_from_spec(spec)
sys.path.insert(0, os.path.dirname(sys.argv[1]))
sys.path.insert(0, os.environ["FAKE_EQ"])
spec.loader.exec_module(rm)
import runpod_api, runpod_transport, fakerunpod
runpod_api._request = fakerunpod.request
runpod_transport.image_digest = lambda image: "sha256:fake"
runpod_transport.KEY = os.environ["FAKE_RP_KEY"]
runpod_transport.REGISTRY = os.environ["FAKE_RP_REGISTRY"]
runpod_transport.PRELUDE = os.environ["FAKE_RP_PRELUDE"]
runpod_transport.time = types.SimpleNamespace(time=time.time, monotonic=time.monotonic, strftime=time.strftime,
                                              gmtime=time.gmtime, sleep=lambda s: None)
rm.TICK = 0
runpod_transport.RunPodTransport.TOKEN_DIR = os.environ["PK_STORE_TOKEN_DIR"]   # the fake pod's tmpfs
runpod_transport.AMBIGUOUS_WAIT_S = float(os.environ.get("FAKE_AMBIGUOUS_WAIT_S", "2"))
after = int(os.environ.get("FAKE_DEADLINE_AFTER_STATUS", "0"))
if after:   # the deadline passes while a pod is up: after that many status reads the transport's deadline is behind it
    real_status, seen = rm.vm_status, []
    def vm_status(jobs):
        seen.append(1)
        if len(seen) == after:
            rm.T.deadline = time.time() - 1
        return real_status(jobs)
    rm.vm_status = vm_status
import hf_store
real_release = hf_store.Store.release_report
def recorded(self, *a, **kw):   # every release the runner makes, with the scope it passes
    with open(os.path.join(os.environ["FAKE_ROOT"], "scopes.log"), "a") as f:
        f.write(json.dumps(kw.get("scope")) + chr(10))
    if os.environ.get("FAKE_RELEASE_UNSCOPED"):   # the control: the release as it was before 30 Nov 2026 (every ledger)
        kw.pop("scope", None)
    return real_release(self, *a, **kw)
hf_store.Store.release_report = recorded
if os.environ.get("FAKE_NO_CLEANUP_WINDOW"):   # the control: the runner as it would be without the clean-up window
    runpod_transport.RunPodTransport.cleanup = lambda self, seconds=0: None
sys.argv = ["runner_multi.py"] + sys.argv[2:]
rm.main()
"""

SWEEP = """import os, sys
sys.path.insert(0, os.environ["FAKE_EQ"])
sys.path.insert(0, os.environ["FAKE_TOOLS"])
import runpod_api, runpod_sweep, fakerunpod
runpod_api._request = fakerunpod.request
runpod_api.KEY_PATH = os.environ["FAKE_RP_KEY"]
runpod_sweep.REGISTRY = os.environ["FAKE_RP_REGISTRY"]
runpod_sweep.KEEP = os.environ["FAKE_RP_KEY"] + ".keep"
sys.exit(runpod_sweep.main(sys.argv[1:]))
"""


def fake_prelude():
    """The real prelude's clean-up part (everything before its package installs), comments left out: what a replacement pod
    does to the volume before prepare(). The rest needs a real pod (apt, pip, nvidia-smi)."""
    lines = (CC / "runpod_prelude.sh").read_text().splitlines()
    start = lines.index("set -euo pipefail")
    end = next(i for i, ln in enumerate(lines) if ln.startswith("# What boot_jobs.sh"))
    body = [ln for ln in lines[start:end] if not ln.lstrip().startswith("#")]
    return "\n".join(["#!/usr/bin/env bash", *body, 'echo "prelude done (fake: no packages, no GPU)"', ""])


def run(work, scenario=None, jobs=JOBS, extra=(), fresh=True, hours="0.2", more_env=None):
    layout, fake, bindir = work / "repo" / "tools" / "colab_chat", work / "fake", work / "bin"
    if fresh:
        layout.mkdir(parents=True)
        fake.mkdir()
        bindir.mkdir()
        (fake / "fake.json").write_text(json.dumps({"alive": False, "launches": 0, "name": None, "keep_vm": True,
                                                    **(scenario or {})}))
        for f in os.listdir(CC):
            if f.endswith(".py") or f.endswith(".sh"):
                shutil.copyfile(CC / f, layout / f)
        (layout / "eqjobs.json").write_text(json.dumps(jobs))
        for tool in ("ssh", "rsync"):
            p = bindir / tool
            p.write_text(f'#!/bin/sh\nexec {sys.executable} {EQ}/fakerunpod.py {tool} "$@"\n')
            p.chmod(0o755)
        tok = work / "token"
        tok.write_text(TOKEN + "\n")
        tok.chmod(0o600)
        (work / "key").write_text("private")
        (work / "key.pub").write_text("ssh-ed25519 AAAA runner")
        (work / "prelude.sh").write_text(fake_prelude())
        (work / "wrap.py").write_text(WRAP)
        (work / "sweep.py").write_text(SWEEP)
    env = dict(os.environ, FAKE_ROOT=str(fake), FAKE_JOBS=str(layout / "eqjobs.json"), FAKE_STORE_TOOLS=str(layout),
               FAKE_EQ=str(EQ), FAKE_RP_KEY=str(work / "key"), FAKE_RP_REGISTRY=str(work / "runners.json"),
               FAKE_RP_PRELUDE=str(work / "prelude.sh"), PATH=f"{bindir}:{os.environ['PATH']}",
               CUDA_VISIBLE_DEVICES="", PK_STORE_TOKEN_DIR=str(work / "shm"))
    env.update(more_env or {})
    args = [sys.executable, str(work / "wrap.py"), str(layout / "runner_multi.py"),
            "--commit", COMMIT, "--jobs", "tools/colab_chat/eqjobs.json", "--name", "pk-rp-store", "--art", str(work / "art"),
            "--state-dir", str(work / "state"), "--max-hours", hours, "--backend", "runpod", "--gpu", "L4",
            "--volume-gb", "20", "--max-usd", "5", "--ckpt-store", "hf", "--boot-script", "tools/colab_chat/boot_base2.sh",
            "--store-repo", f"dir:{work / 'store'}", "--store-token-file", str(work / "token"),
            "--store-release-every-min", "100000000", *extra]
    p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=900)
    return p, env


def api_calls(work):
    path = work / "fake" / "api.log"
    return [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []


def log_of(work):
    return (work / "state" / "runner.log").read_text()


def state_of(work):
    return json.loads((work / "state" / "state.json").read_text())


def lines_of(work):
    return [ln[15:] for ln in log_of(work).splitlines()]


def drill_jobs():
    jobs = json.loads(json.dumps(JOBS))
    jobs["jobs"][1]["pod_loss_drill_step"] = 200
    return jobs


def other_campaign(store_dir, tmp):
    """Another campaign in the same store: a removed generation whose ledger is a day old (30 Nov 2026 ruling: a
    campaign's release must never free it)."""
    import store_standin as S
    old = time.time() - 86400
    other = hf_store.open_store({"repo": f"dir:{store_dir}"}, clock=lambda: old)
    for step in (5100, 5200, 5300):
        out = tmp / f"o{step}"
        S.make_gen(str(out), step, 7)
        g = out / "ckpt_gen" / f"g{step}"
        (g / "events.jsonl").write_text(json.dumps({"event": "checkpoint", "step": step}) + "\n")
        other.push_generation("ckpt-OTHER", "po", step, str(g))
    assert other.prune("ckpt-OTHER", keep=2, verified=[5200, 5300]) == [5100]


def released(store_dir):
    """main's record of the ledgers a release has finished with ({branch: [steps]}), {} when there is none."""
    p = Path(store_dir) / "main" / hf_store.RELEASED
    return json.loads(p.read_text()) if p.exists() else {}


def test_the_store_runs_on_runpod_end_to_end_through_a_lost_pod(tmp_path):
    work = tmp_path
    other_campaign(work / "store", tmp_path / "other_src")
    p, env = run(work, jobs=drill_jobs(), extra=["--store-first-start", "--store-release-storage", "--store-release-grace-s", "600"],
                 more_env={"FAKE_VM_LEDGER_AGE_S": "7200"})
    log, lines = log_of(work), lines_of(work)
    assert p.returncode == 0, (p.stderr[-3000:], log[-3000:])
    state = state_of(work)
    # The store's release from home at the campaign's end ran and is recorded, after the pod's confirmed stop. It is scoped
    # to this campaign's branch: it finished this campaign's ledgers and never the other campaign's day-old one (a folder
    # store deletes no object, so the scope shows in main's record of finished ledgers; test_hf_store.py has the deletion).
    assert state.get("store_release_final_done") and not state.get("store_release_final_owed"), log[-3000:]
    rel = released(work / "store")
    assert "ckpt-OTHER" not in rel and set(rel) <= {"ckpt-N"}, rel
    scopes = [json.loads(ln) for ln in (work / "fake" / "scopes.log").read_text().splitlines()]
    assert scopes and all(s == ["ckpt-N"] for s in scopes), scopes                 # every release: exactly its own branch
    other = hf_store.open_store({"repo": f"dir:{work / 'store'}"})
    assert hf_store.ledger_steps(other.b.tree("ckpt-OTHER")) == [5100]
    # The token went straight into the pod's tmpfs on ssh's stdin, once a launch; never through the volume.
    sent = [json.loads(ln) for ln in (work / "fake" / "secrets.log").read_text().splitlines()]
    assert [s["to"] for s in sent] == [str(work / "shm" / "token")] * 2
    assert "store_token" not in (work / "fake" / "calls.log").read_text()
    R = state["runpod"]
    # Two pods on one volume: the drill ended the first at the provider, the second resumed from the store.
    assert state["launches"] == 2 and state["campaign_home"] is True
    assert all(state["jobs"][n]["home"] for n in ("data", "pt", "rung_100")) and state["pod_loss_drill"]["relayed_step"] == 200
    assert [e["id"] for e in R["ledger"]["pods"]] == ["fakepod1", "fakepod2"] and all(e["stop"] for e in R["ledger"]["pods"])
    assert {e["volume"] for e in R["ledger"]["pods"]} == {"fakevol1"} and R["pod"] is None and state["endpoint"] is None
    vm_log = (work / "fake" / "store_vm.log").read_text()
    # The replacement pod mounts the same volume: the restore reads the store's newest generation, finds the volume's own
    # equal to it, and installs nothing (on a new volume it installs the store's: tests/test_runner_store.py).
    assert "launch 1: pt store_step None placed False" in vm_log and "launch 2: pt store_step 200 placed False" in vm_log
    assert "pt: this VM holds a whole generation at step 200, the store step 200; nothing installed" in vm_log
    # The mark went to the store from the first pod and came home from the store; the final generation is in the store.
    assert "pt: mark snapshot at step 100 fetched from the store" in log
    store = hf_store.open_store({"repo": f"dir:{work / 'store'}"})
    assert store.steps("ckpt-N") == [100, 200, 300] and store.mark_steps("pt") == [100]
    # The volume: created once (STANDARD, priced), reused by the replacement, released once the campaign is home.
    assert "volume fakevol1 created in EU-RO-1 (20 GB, STANDARD)" in log and R["volume"] is None
    assert R["ledger"]["volumes"][0]["deleted"] and R["ledger"]["volumes"][0]["type"] == "STANDARD"
    calls = api_calls(work)
    assert [c["path"] for c in calls if c["method"] == "DELETE" and "network-volumes" in c["path"]] == ["/v2/network-volumes/fakevol1"]
    # No pod is created while another pod of the campaign is up; every create carries the volume and the ssh key.
    creates = [c for c in calls if c["method"] == "POST" and c["path"] == "/v2/pods"]
    assert len(creates) == 2 and all(c["live_pods"] == 0 for c in creates)
    assert all(c["body"]["mounts"]["network"][0] == {"volumeId": "fakevol1", "path": "/content"} and c["body"]["startSsh"]
               for c in creates)
    # The drill, then the confirmed stop and a relaunch; the end: the token off the pod, the records home, the stop.
    i = lines.index("pt: pod loss drill: the pod ends at the provider now; relayed 200")
    assert lines[i + 1] == "store: courier ended and token removed from the VM (before the drill's stop)"
    assert lines[-1] == "session stopped; runner exiting"
    end = lines[-12:]
    assert "store: courier ended and token removed from the VM (before the session stops)" in end
    assert any(ln.startswith("store: session files home in sessions/launch02 (before the session stops)") for ln in end)
    assert any(ln.startswith("pod fakepod2 terminated") for ln in end) and any("volume fakevol1 (EU-RO-1) deleted" in ln for ln in end)
    assert (work / "state" / "sessions" / "launch01" / "index.json").exists()
    # The watchdog's registration, and the sweep afterwards: nothing of this campaign to act on.
    assert str(work / "state") in json.loads((work / "runners.json").read_text())
    n = len(calls)
    sw = subprocess.run([sys.executable, str(work / "sweep.py"), "--dry-run"], capture_output=True, text=True,
                        env=dict(env, FAKE_TOOLS=str(work / "repo" / "tools" / "colab_chat")), timeout=120)
    assert sw.returncode == 0 and "nothing to do" in sw.stdout, sw.stdout + sw.stderr
    assert not [c for c in api_calls(work)[n:] if c["method"] != "GET"]
    # The token: in no call, log, state or the fake VM's files; the tmpfs copy gone.
    texts = [log, json.dumps(state), (work / "fake" / "api.log").read_text(), vm_log, p.stdout, p.stderr,
             (work / "fake" / "calls.log").read_text()]
    assert not [t for t in texts if TOKEN in t]
    held = [str(q) for q in [*(work / "fake" / "vm").rglob("*"), *(work / "shm").rglob("*"), *(work / "state").rglob("*"),
                             *(work / "art").rglob("*")] if q.is_file() and TOKEN.encode() in q.read_bytes()]
    assert held == []
    # The replacement pod's prelude cleared what the lost pod left on the volume (pid files, STATUS), as a real one would.
    assert "prelude done (fake: no packages, no GPU)" in log

    # A watchdog's restart of the finished folder: no pod rented, nothing to stop, nothing left to release.
    n = len(api_calls(work))
    p2, _ = run(work, fresh=False)
    assert p2.returncode == 0, (p2.stderr[-2000:], log_of(work)[-2000:])
    later = api_calls(work)[n:]
    assert not [c for c in later if c["method"] in ("POST", "DELETE") and "/v2/" in c["path"]]
    assert any("every job is home in this state folder: no session is created; the listing answers and holds no session"
               in ln for ln in lines_of(work)[-6:])
    assert lines_of(work)[-1] == "session stopped; runner exiting"


def test_control_an_unscoped_release_would_finish_another_campaigns_ledger(tmp_path):
    """The control for the end-to-end test's scope check: the same campaign with the release unscoped (as before 30 Nov
    2026) finishes the other campaign's day-old ledger, which on the hub would have deleted its objects."""
    work = tmp_path
    other_campaign(work / "store", tmp_path / "other_src")
    p, _ = run(work, jobs=drill_jobs(), extra=["--store-first-start", "--store-release-storage", "--store-release-grace-s", "600"],
               more_env={"FAKE_VM_LEDGER_AGE_S": "7200", "FAKE_RELEASE_UNSCOPED": "1"})
    assert p.returncode == 0, (p.stderr[-2000:], log_of(work)[-2000:])
    assert released(work / "store").get("ckpt-OTHER") == [5100]


def test_a_stop_runpod_does_not_confirm_is_unresolved_and_the_volume_is_kept(tmp_path):
    work = tmp_path
    p, _ = run(work, {"rp_terminate_fail": True}, extra=["--store-first-start"])
    log, lines = log_of(work), lines_of(work)
    assert p.returncode == 4, (p.stderr[-2000:], log[-2000:])
    rec = json.loads((work / "state" / "STOP_UNRESOLVED").read_text())
    assert rec["kind"] == "STOP_UNRESOLVED" and rec["tries"] == 3 and "terminate every pod named pk-rp-store" in rec["do"]
    assert "the stop is not confirmed: the volume is kept" in lines
    i = lines.index("SESSION STOP NOT CONFIRMED (STOP_UNRESOLVED); runner exiting")
    # after it, only the exit handler's last try at the terminate (three calls, then the line for the sweep)
    assert lines[-1] == "pod fakepod1 NOT terminated; runpod_sweep.py will retry"
    assert all(ln.startswith("terminate fakepod1: ") for ln in lines[i + 1:-1]) and len(lines[i + 1:-1]) == 3
    assert not [c for c in api_calls(work) if c["method"] == "DELETE" and "network-volumes" in c["path"]]
    state = state_of(work)
    assert state["runpod"]["volume"]["id"] == "fakevol1" and state["runpod"]["pod"]["id"] == "fakepod1"
    # the token was still taken off the pod before the stop was tried
    assert "store: courier ended and token removed from the VM (before the session stops)" in lines


def test_a_create_whose_answer_is_lost_leaves_no_second_pod_and_its_pod_is_ended_and_paid_for(tmp_path):
    """RunPod makes the pod and its answer is lost (a 502). The runner records no id, so the pod gets no prelude, no boot and
    no token. It is found by name: no create is sent while it is up, the next stop ends it, and it enters the ledger."""
    work = tmp_path
    p, _ = run(work, {"rp_create_lost": 1}, extra=["--store-first-start"])
    log = log_of(work)
    assert p.returncode == 0, (p.stderr[-2000:], log[-2000:])
    state = state_of(work)
    calls = api_calls(work)
    creates = [c for c in calls if c["method"] == "POST" and c["path"] == "/v2/pods"]
    assert len(creates) == 2 and all(c["live_pods"] == 0 for c in creates)      # never one beside a live pod of the campaign
    led = state["runpod"]["ledger"]["pods"]
    lost = [e for e in led if e.get("unrecorded")]
    assert [e["id"] for e in lost] == ["fakepod1"] and lost[0]["stop"] and lost[0]["usd_per_hr"] == 0.69
    assert "pod fakepod1 under pk-rp-store, unrecorded (a lost create answer): terminated; in the ledger" in log
    assert [e["id"] for e in led if not e.get("unrecorded")] == ["fakepod2"] and state["campaign_home"] is True
    assert len((work / "fake" / "secrets.log").read_text().splitlines()) == 1     # the token went to fakepod2 only
    assert "ambiguous_create" not in state["runpod"]


def test_a_terminated_pod_that_stays_listed_a_while_is_still_a_confirmed_stop(tmp_path):
    work = tmp_path
    p, _ = run(work, {"rp_linger": 2}, extra=["--store-first-start"])
    lines = lines_of(work)
    assert p.returncode == 0, (p.stderr[-2000:], log_of(work)[-2000:])
    assert not (work / "state" / "STOP_UNRESOLVED").exists() and lines[-1] == "session stopped; runner exiting"
    assert any("is still up, or the API did not answer (try 1 of 3)" in ln for ln in lines)
    state = state_of(work)
    assert state["runpod"]["volume"] is None
    ids = [e["id"] for e in state["runpod"]["ledger"]["pods"]]
    assert ids == ["fakepod1"] and not any(e.get("unrecorded") for e in state["runpod"]["ledger"]["pods"])   # entered once


@pytest.mark.parametrize("window", [True, False])
def test_at_the_deadline_the_token_comes_off_and_the_records_come_home(tmp_path, window):
    """The deadline passes while the pod trains: every transfer is refused from then on, and the runner ends. With the clean-up
    window the token still comes off the pod and the session's records come home before the stop; without it (the control)
    neither happens."""
    work = tmp_path
    env = {"FAKE_DEADLINE_AFTER_STATUS": "4"}
    if not window:
        env["FAKE_NO_CLEANUP_WINDOW"] = "1"
    p, _ = run(work, extra=["--store-first-start"], more_env=env)
    lines = lines_of(work)
    assert p.returncode == 0, (p.stderr[-2000:], log_of(work)[-2000:])
    assert any(ln.startswith("RunPod: runner deadline reached during transport operation; the runner ends here") for ln in lines)
    gone = "store: courier ended and token removed from the VM (before the session stops)" in lines
    home = any(ln.startswith("store: session files home in sessions/launch01 (before the session stops)") for ln in lines)
    assert (gone, home) == (window, window)
    assert lines[-1] == "session stopped; runner exiting"
    state = state_of(work)
    assert state["runpod"]["pod"] is None and not state.get("campaign_home")
    assert state["runpod"]["volume"]["id"] == "fakevol1"        # not home: the volume and its checkpoints stay


# ---------------------------------------------------------------- the transport's additions, on their own
def bare(tmp_path, pods, recorded=None, get=None):
    t = rt.RunPodTransport("L4", "SECURE", 20, None, None, None, "c", "pk-x", str(tmp_path), lambda m: None)
    t.st = SimpleNamespace(d={"runpod": {"pod": recorded, "volume": None, "retired_volumes": [],
                                         "ledger": {"pods": [], "volumes": []}}}, save=lambda: None)
    return t


def test_absent_is_only_positive_evidence(tmp_path, monkeypatch):
    def case(pods, recorded=None, get=None, fail=False):
        t = bare(tmp_path, pods, recorded)
        if fail:
            monkeypatch.setattr(rt.api, "list_pods", lambda: (_ for _ in ()).throw(rt.api.RunPodError("down")))
        else:
            monkeypatch.setattr(rt.api, "list_pods", lambda: pods)
        monkeypatch.setattr(rt.api, "get_pod", lambda pid: get)
        return t.absent()
    assert case([]) is True
    assert case([{"id": "a", "name": "other", "status": "RUNNING"}]) is True
    assert case([{"id": "a", "name": "pk-x", "status": "RUNNING"}]) is False                    # one of ours that was never recorded
    assert case([{"id": "a", "name": "pk-x", "status": "TERMINATED"}]) is True
    assert case([{"id": "p", "name": "renamed", "status": "EXITED"}], {"id": "p"}) is False      # the recorded one, still there
    assert case([], {"id": "p"}, get={"id": "p", "status": "RUNNING"}) is False                  # not listed, but its GET has it
    assert case([], {"id": "p"}, get=None) is True
    assert case([], {"id": "p"}, get={"id": "p", "status": "TERMINATED"}) is True
    assert case([], fail=True) is False                                                           # no answer is not absent


def test_after_a_volume_create_of_unknown_outcome_the_lost_volume_is_taken_and_a_stray_one_retired(tmp_path, monkeypatch):
    t = bare(tmp_path, [])
    R = t.st.d["runpod"]
    R["ambiguous_volume"] = 1_000_000.0
    cat = [{"id": "EU-RO-1", "networkVolumeTypes": ["STANDARD"]}, {"id": "US-X-1", "networkVolumeTypes": ["STANDARD"]}]
    monkeypatch.setattr(rt.api, "catalog", lambda: cat)
    monkeypatch.setattr(t, "_stocked", lambda cat=None: ["EU-RO-1"])
    monkeypatch.setattr(rt.api, "list_volumes", lambda: [
        {"id": "far", "name": "pk-x-vol", "dataCenterId": "US-X-1", "size": 20, "type": "STANDARD"},
        {"id": "near", "name": "pk-x-vol", "dataCenterId": "EU-RO-1", "size": 20, "type": "STANDARD"},
        {"id": "other", "name": "pk-y-vol", "dataCenterId": "EU-RO-1", "size": 20, "type": "STANDARD"}])
    deleted = []
    monkeypatch.setattr(rt.api, "delete_volume", lambda i: deleted.append(i) or True)
    monkeypatch.setattr(rt.api, "create_volume", lambda *a, **k: pytest.fail("a second volume was made"))
    dc, vol = t._volume_for_create(t.st)
    assert (dc, vol["id"], vol["created"]) == ("EU-RO-1", "near", 1_000_000.0) and "ambiguous_volume" not in R
    assert deleted == ["far"] and R["retired_volumes"] == []
    led = {e["id"]: e for e in R["ledger"]["volumes"]}
    assert set(led) == {"near", "far"} and led["far"]["deleted"] and led["far"]["created"] == 1_000_000.0


def test_a_create_of_unknown_outcome_is_provisionally_charged_and_closed_when_no_pod_appears(tmp_path, monkeypatch):
    t = bare(tmp_path, [])
    R = t.st.d["runpod"]
    t._ambiguous(t.st, time.time() - rt.AMBIGUOUS_WAIT_S - 5, "a 502")
    assert t.spent() > 0                                                            # charged from the POST at the unknown rate
    monkeypatch.setattr(rt.api, "list_pods", lambda: [{"id": "z", "name": "pk-x-other", "status": "RUNNING"}])
    t.stop_unrecorded(t.st)
    e = R["ledger"]["pods"][0]
    assert e["provisional"] and e["stop"] and "ambiguous_create" not in R and len(R["ledger"]["pods"]) == 1


def test_only_a_create_that_may_have_made_a_pod_is_taken_for_an_unknown_outcome():
    E = rt.api.RunPodError
    assert rt._outcome_unknown(E("create pod: HTTP 502: Bad Gateway"))
    assert rt._outcome_unknown(E("POST https://api.runpod.io/v2/pods: URLError: timed out"))
    assert rt._outcome_unknown(E("create pod: HTTP 201: {}"))                          # an answer without a pod
    for definite in ("create pod: HTTP 400: Bad Request: no instances available", "list pods: HTTP 503: x",
                     "balance: the account's balance or spend rate is not a number", "ssh keys: HTTP 500: x",
                     "GET https://api.runpod.io/v2/pods: URLError: down", "graphql: HTTP 502: x"):
        assert not rt._outcome_unknown(E(definite)), definite
    assert not rt._outcome_unknown(OSError("key file"))


def test_an_unrecorded_exited_pod_is_ended_and_a_failed_first_terminate_is_closed_later(tmp_path, monkeypatch):
    t = bare(tmp_path, [])
    R = t.st.d["runpod"]
    listing = [{"id": "u", "name": "pk-x", "status": "EXITED"}]
    answers = iter([False, True])
    monkeypatch.setattr(rt.api, "list_pods", lambda: listing)
    monkeypatch.setattr(rt.api, "terminate_pod", lambda pid: next(answers))
    t.stop_unrecorded(t.st)
    assert [(e["id"], e["stop"]) for e in R["ledger"]["pods"]] == [("u", None)]      # entered, still open: not yet ended
    t.stop_unrecorded(t.st)
    assert len(R["ledger"]["pods"]) == 1 and R["ledger"]["pods"][0]["stop"]          # closed once the terminate held


def test_a_create_cut_short_by_a_signal_is_taken_for_an_unknown_outcome_at_the_next_stop(tmp_path, monkeypatch):
    t = bare(tmp_path, [])
    R = t.st.d["runpod"]
    R["creating"] = time.time() - 10
    monkeypatch.setattr(rt.api, "list_pods", lambda: [])
    t.stop_unrecorded(t.st)
    assert R["creating"] is None and R["ambiguous_create"] and R["ledger"]["pods"][0]["provisional"]


def test_a_pod_under_the_name_on_another_campaigns_volume_is_never_ended_here(tmp_path, monkeypatch):
    t = bare(tmp_path, [])
    t.st.d["runpod"]["volume"] = {"id": "mine", "dc": "EU-RO-1"}
    monkeypatch.setattr(rt.api, "list_pods", lambda: [{"id": "q", "name": "pk-x", "status": "RUNNING",
                                                       "networkVolumeId": "theirs", "networkVolumeIds": ["theirs"]}])
    monkeypatch.setattr(rt.api, "terminate_pod", lambda pid: pytest.fail("another campaign's pod was ended"))
    t.stop_unrecorded(t.st)
    assert t.st.d["runpod"]["ledger"]["pods"] == []


def test_the_cleanup_window_is_bounded_never_extended_and_creates_nothing(tmp_path, monkeypatch):
    t = bare(tmp_path, [])
    t.deadline = time.time() - 5
    assert "deadline" in t._operation_limit()
    end = t.cleanup(10_000)
    assert end <= time.time() + rt.CLEANUP_S + 1 and t._operation_limit() is None
    assert t.cleanup(5) == end                                                                    # a second call keeps the first end
    monkeypatch.setattr(t, "_volume_for_create", lambda st: pytest.fail("a volume was placed in the clean-up"))
    rc, why = t.create(t.st)
    assert rc == 1 and "clean-up" in why
    t.cleanup_until = time.time() - 1
    assert t._operation_limit() == "the clean-up window has ended"


def test_the_prelude_removes_a_store_token_a_lost_pod_left_on_the_volume(tmp_path):
    vm = tmp_path / "content"
    (vm / "chat" / "upload" / "pt").mkdir(parents=True)
    for f in ("chat/upload/store_token", "chat/upload/store_token.tmp1", "chat/jobs_vm.pid", "chat/STATUS", "chat/upload/pt/x"):
        (vm / f).write_text("x")
    (vm / "chat" / "upload" / "keep.tar.gz").write_text("an input")
    script = tmp_path / "prelude.sh"
    script.write_text(fake_prelude().replace("/content", str(vm)))
    p = subprocess.run(["bash", str(script), COMMIT], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    left = sorted(str(q.relative_to(vm)) for q in vm.rglob("*") if q.is_file())
    assert left == ["chat/upload/keep.tar.gz"]
