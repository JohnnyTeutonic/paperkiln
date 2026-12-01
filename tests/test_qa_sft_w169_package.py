"""W169's QA-SFT campaign is the QA-SFT arm's N250 campaign with the base's name and shape changed, and nothing else.
Claude Opus 5.5, 2 Dec 2026. CPU only."""
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "colab_chat"))
import b2cue_jobs as B  # noqa: E402
import qa_sft_chat_jobs as Q  # noqa: E402
import qa_sft_w169_jobs as W  # noqa: E402

W169 = {"preset": "llama-tiny", "rope_heads": "all", "custom": {"d": 1024, "layers": 12, "heads": 16, "d_ff": 2752},
        "state_tokens": {"k": 4, "mask": "causal"}}


def test_the_file_on_disk_is_the_rendering_and_n250s_file_is_untouched():
    assert open(W.OUT).read() == W.text()
    assert open(Q.out_path()).read() == Q.text()


def test_the_campaign_is_n250s_but_for_the_name_and_the_shape():
    got, ref = W.render(), Q.render()
    got.pop("_comment"), ref.pop("_comment")
    back = json.loads(json.dumps(got).replace("W169", "N250"))
    for j in back["jobs"]:          # scheduling only: each score job waits for both training jobs
        if j["name"].startswith("score_"):
            assert j["after"] == ["QA_N250_1", "QA_N250_2"], "a score job must wait for both training jobs"
            assert j.pop("after_terminal") is True
            j["after"] = j["name"][len("score_"):]
    changed = []
    for a, b in zip(back["jobs"], ref["jobs"]):
        if a != b:
            assert a["spec"]["arch"] == W169 and b["spec"]["arch"] == B.D1_ARCH
            assert dict(a, spec=dict(a["spec"], arch=B.D1_ARCH)) == b
            changed.append(b["name"])
    assert changed == ["QA_N250_1", "QA_N250_2"]
    assert len(back["jobs"]) == len(ref["jobs"]) and {k: got[k] for k in got if k != "jobs"} == {k: ref[k] for k in ref if k != "jobs"}
    assert [j["name"] for j in got["jobs"]] == ["repro_A", "gate", "QA_W169_1", "QA_W169_2", "score_QA_W169_1", "score_QA_W169_2"]


def test_specs_start_shape_packet_and_seeds():
    by = {j["name"]: j for j in W.render()["jobs"]}
    assert by["repro_A"]["spec"]["arch"] == B.A_ARCH
    assert W.W169_ARCH == W169
    for sd in (1, 2):
        s = by["QA_W169_%d" % sd]["spec"]
        assert s["arch"] == W169 and s["train"]["seed"] == sd and s["train"]["steps"] == 1024 and s["train"]["lr"] == 0.0001
        assert s["data"]["sft_examples"] == "/content/chat/upload/S71QA.jsonl"
        assert s["train"]["init_from"] == "/content/chat/upload/sft_tlW169.safetensors"
        assert "snapshot_steps" not in by["QA_W169_%d" % sd]
    t = W.text()
    assert t.count("N250") == 1 and "N250" not in json.dumps(W.render()["jobs"])
    for word in ("N1B", "S250", "SYMW", "COV", "PERS", "STATE", "TL_"):
        assert word not in json.dumps(W.render()["jobs"]), word


def test_a_d1_spec_left_unchanged_refuses(monkeypatch):
    real = Q.render

    def extra():
        d = real()
        d["jobs"].append({"name": "extra", "spec": {"arch": copy.deepcopy(B.D1_ARCH)}})
        return d
    monkeypatch.setattr(Q, "render", extra)
    try:
        W.render()
    except ValueError:
        return
    raise AssertionError("a third D1 spec was rendered")


def test_each_score_job_waits_for_both_training_jobs():
    by = {j["name"]: j for j in W.render()["jobs"]}
    for s in (1, 2):
        assert by["score_QA_W169_%d" % s]["after"] == ["QA_W169_1", "QA_W169_2"]
