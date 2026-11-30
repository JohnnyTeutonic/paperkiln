"""The Stage 2 pilot's jobs file (tools/colab_chat/s2_jobs.py) against b2cue's plain arm: only the registered differences.
Claude Opus 5.5, 28 Nov 2026."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools", "colab_chat")
sys.path.insert(0, TOOLS)
import b2cue_jobs as B  # noqa: E402
import s2_jobs as P  # noqa: E402

BASE = "04191f57400caaa711eac454be79e05eeaabd2b6"
ROOT = os.path.dirname(HERE)   # pathspecs are read from the repository root


def test_file_is_current():
    assert P.main(["--check"]) == 0


def test_nine_runs_seed_by_seed():
    d = json.load(open(P.OUT))
    names = [j["name"] for j in d["jobs"]]
    assert names == [f"S2P_F{f}_N250_{s}" for s in (1, 2, 3) for f in (1, 10, 100)]
    assert d["max_parallel"] == 1


def test_only_packet_seed_and_export_differ():
    d = json.load(open(P.OUT))
    for j in d["jobs"]:
        f, seed = int(j["name"].split("_")[1][1:]), int(j["name"].split("_")[-1])
        ref = B.arm_spec("D1", P.START, seed, "P", packet=f"S2F{f}.jsonl")
        got = json.loads(json.dumps(j["spec"]))
        assert got.pop("export") == {"formats": ["safetensors"]}
        assert got["train"].pop("steps") == P.STEPS[f]
        ref.pop("export", None)
        ref["train"].pop("steps")
        assert got == ref
        s = j["spec"]
        assert s["data"]["sft_examples"] == f"/content/chat/upload/S2F{f}.jsonl"
        assert s["train"]["init_from"] == "/content/chat/upload/sft_tlN250.safetensors"
        assert (s["train"]["batch"], s["train"]["lr"], s["train"]["seed"]) == (16, 0.0001, seed)
        assert 500 <= s["train"]["steps"] <= 2000
        assert "twin_loss" not in s["train"] and "twin_examples" not in s["data"]
        assert "after" not in j and "snapshot_steps" not in j


def test_launch_commit_adds_only_these_files():
    out = subprocess.run(["git", "-C", HERE, "diff", "--name-status", BASE, "HEAD"], capture_output=True, text=True,
                         check=True).stdout.split("\n")
    rows = [r.split("\t") for r in out if r.strip()]
    own = {"tools/colab_chat/s2_jobs.py", "tools/colab_chat/s2_pilot.json", "tests/test_s2_jobs.py",
           "tests/test_keep_zero_loss_rows.py", "tools/colab_chat/s2_preflight.py"} | {f"tools/colab_chat/s2_main_{c}.json" for c in P.ALL_COMPONENTS}
    # the main arms' trainer flag (30 Nov 2026) is the one modified file
    assert all((s == "A" and p in own) or (s == "M" and p == "tools/mtstudio.cpp") for s, p in rows), rows


# ---------------------------------------------------------------------- the main arms (Claude Opus 5.5, 30 Nov 2026)
def test_main_files_are_current():
    assert P.main(["--main", "--check"]) == 0


def test_main_components_cover_every_run_once():
    names = []
    for c in P.COMPONENTS:
        names += [j["name"] for j in json.load(open(P.main_out(c)))["jobs"] if "spec" in j]
    assert len(names) == len(set(names)) == 54 + 54 + 6
    for base, s1 in P.BASES.items():
        for arm in P.MAIN_ARMS:
            assert P.main_name(arm, base, s1) in names and P.main_name(arm, base, s1 + 6) in names
        assert P.main_name("CTRL", base, s1) in names
    a1 = json.load(open(P.main_out("A1")))["jobs"]
    assert [j["name"] for j in a1] == [P.PREFLIGHT] + [P.main_name(a, "N250", 1) for a in P.MAIN_ARMS]
    # the preflight first; every A1 arm after it; no other component has it
    assert a1[0] == P.PREFLIGHT_JOB and all(j["after"] == P.PREFLIGHT for j in a1[1:])
    for c in P.COMPONENTS:
        if c != "A1":
            assert all("after" not in j for j in json.load(open(P.main_out(c)))["jobs"])


def test_main_specs_differ_from_the_pilot_arm_only_as_registered():
    for c in P.COMPONENTS:
        d = json.load(open(P.main_out(c)))
        assert d["max_parallel"] == 1 and d["_trainer_commit"] == P.MAIN_TRAINER_COMMIT
        for j in d["jobs"]:
            if "spec" not in j:
                continue
            _, arm, base, s = j["name"].split("_")
            seed = int(s[1:])
            assert seed in (P.BASES[base], P.BASES[base] + 6)
            if arm == "CTRL":
                assert seed == P.BASES[base]
            ref = B.arm_spec("D1", f"{B.U}/sft_tl{base}.safetensors", seed, "P", packet=f"S2M_{arm}.jsonl")
            got = json.loads(json.dumps(j["spec"]))
            assert got.pop("export") == {"formats": ["safetensors"]}
            assert got["train"].pop("steps") == 1400
            assert got["data"].pop("keep_zero_loss_rows") is True
            ref.pop("export", None)
            ref["train"].pop("steps")
            assert got == ref
            s = j["spec"]
            assert (s["train"]["batch"], s["train"]["lr"], s["train"]["accum"]) == (16, 0.0001, 1)
            assert s["train"]["lr_schedule"] == {"warmup_steps": 64, "decay": "cosine", "min_lr_frac": 0.1}
            assert "fused_head" not in s["train"] and "twin_loss" not in s["train"]
            assert j.get("after") == (P.PREFLIGHT if c == "A1" else None) and "snapshot_steps" not in j


def test_trainer_is_c5295cd1_plus_the_flag_only():
    out = subprocess.run(["git", "-C", ROOT, "diff", "--name-only", "c5295cd1", P.MAIN_TRAINER_COMMIT, "--", "*.cpp",
                          "*.h", "*.hpp", "*.cu", "*.cuh", "CMakeLists.txt"], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["tools/mtstudio.cpp"]
    now = subprocess.run(["git", "-C", ROOT, "diff", "--name-only", P.MAIN_TRAINER_COMMIT, "HEAD", "--", "*.cpp", "*.h",
                          "*.hpp", "*.cu", "*.cuh", "CMakeLists.txt"], capture_output=True, text=True, check=True).stdout
    assert now.strip() == ""


# ---------------------------------------------------------------------- recipe 2 (Claude Opus 5.5, 30 Nov 2026)
def test_r2_components_cover_every_run_once_at_fresh_seeds():
    names, seeds = [], set()
    for c in P.R2_COMPONENTS:
        for j in json.load(open(P.main_out(c)))["jobs"]:
            if "spec" in j:
                names.append(j["name"])
                seeds.add(j["spec"]["train"]["seed"])
    assert len(names) == len(set(names)) == 54 + 54 + 6
    assert seeds == set(range(13, 25)) and not seeds & set(range(1, 13))       # no A1 seed
    for base, s1 in P.BASES.items():
        for arm in P.MAIN_ARMS:
            assert P.main_name(arm, base, s1 + 12, "S2R2") in names and P.main_name(arm, base, s1 + 18, "S2R2") in names
        assert P.main_name("CTRL", base, s1 + 12, "S2R2") in names
    w1 = json.load(open(P.main_out("W1")))["jobs"]
    assert [j["name"] for j in w1] == [P.PREFLIGHT] + [P.main_name(a, "N250", 13, "S2R2") for a in P.MAIN_ARMS]
    assert w1[0] == P.PREFLIGHT_JOB and all(j["after"] == P.PREFLIGHT for j in w1[1:])
    for c in P.R2_COMPONENTS:
        if c != "W1":
            assert all("after" not in j for j in json.load(open(P.main_out(c)))["jobs"])


def test_r2_specs_are_the_main_specs_on_the_r2_packets():
    for c in P.R2_COMPONENTS:
        d = json.load(open(P.main_out(c)))
        assert d["max_parallel"] == 1 and d["_trainer_commit"] == P.MAIN_TRAINER_COMMIT
        for j in d["jobs"]:
            if "spec" not in j:
                continue
            pre, arm, base, s = j["name"].split("_")
            seed = int(s[1:])
            assert pre == "S2R2" and seed in (P.BASES[base] + 12, P.BASES[base] + 18)
            if arm == "CTRL":
                assert seed == P.BASES[base] + 12
            main = P.main_spec(arm, base, seed)
            main["data"]["sft_examples"] = main["data"]["sft_examples"].replace("/S2M_", "/S2R2_")
            assert j["spec"] == main
            assert j["spec"]["data"]["sft_examples"].endswith(f"/S2R2_{arm}.jsonl")
