"""W169's chat campaign is the token ladder's N250 campaign with the base's name and shape changed, and nothing else.
Claude Opus 5.5, 2 Dec 2026. CPU only."""
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "colab_chat"))
import b2cue_jobs as B  # noqa: E402
import ladder_chat_jobs as J  # noqa: E402
import w169_chat_jobs as W  # noqa: E402

W169 = {"preset": "llama-tiny", "rope_heads": "all", "custom": {"d": 1024, "layers": 12, "heads": 16, "d_ff": 2752},
        "state_tokens": {"k": 4, "mask": "causal"}}


def test_the_file_on_disk_is_the_rendering_and_the_ladders_files_are_untouched():
    assert open(W.OUT).read() == W.text()
    for b in J.BASES:
        assert open(J.out_path(b)).read() == J.text(b)
    assert "W169" not in J.BASES


def test_the_shape_is_d1s_but_for_the_four_numbers():
    assert W.W169_ARCH == W169
    d1 = copy.deepcopy(B.D1_ARCH)
    d1["custom"] = W169["custom"]
    assert d1 == W169
    assert W169["custom"]["d"] // W169["custom"]["heads"] == B.D1_ARCH["custom"]["d"] // B.D1_ARCH["custom"]["heads"] == 64


def test_the_campaign_is_n250s_but_for_the_name_and_the_shape():
    got, ref = W.render(), J.render("N250")
    got.pop("_comment"), ref.pop("_comment")
    back = json.loads(json.dumps(got).replace("W169", "N250"))
    for j in back["jobs"]:          # scheduling only: each score job waits for both training jobs
        if j["name"].startswith("score_"):
            assert j["after"] == ["TL_N250_1", "TL_N250_2"], "a score job must wait for both training jobs"
            assert j.pop("after_terminal") is True
            j["after"] = j["name"][len("score_"):]
    changed = []
    for a, b in zip(back["jobs"], ref["jobs"]):
        if a != b:
            assert a["spec"]["arch"] == W169 and b["spec"]["arch"] == B.D1_ARCH
            a = dict(a, spec=dict(a["spec"], arch=B.D1_ARCH))
            assert a == b
            changed.append(b["name"])
    assert changed == ["sft_tlN250", "TL_N250_1", "TL_N250_2"]
    assert len(back["jobs"]) == len(ref["jobs"]) and {k: got[k] for k in got if k != "jobs"} == {k: ref[k] for k in ref if k != "jobs"}
    want = ["repro_A", "gate", "sft_tlW169", "watch_sft_tlW169"]
    for sd in (1, 2):
        want += ["TL_W169_%d" % sd] + ["early_TL_W169_%d_%d" % (sd, s) for s in (128, 256, 512)]
    want += ["score_TL_W169_1", "score_TL_W169_2"]
    assert [j["name"] for j in got["jobs"]] == want


def test_specs_base_shape_packet_and_seeds():
    by = {j["name"]: j for j in W.render()["jobs"]}
    assert by["repro_A"]["spec"]["arch"] == B.A_ARCH
    sft = by["sft_tlW169"]["spec"]
    assert sft["arch"] == W169 and sft["train"]["steps"] == 1500 and sft["train"]["lr"] == 0.0003
    assert sft["train"]["init_from"] == "/content/chat/upload/base_tlW169.safetensors"
    for sd in (1, 2):
        s = by["TL_W169_%d" % sd]["spec"]
        assert s["arch"] == W169 and s["train"]["seed"] == sd and s["train"]["steps"] == 1024 and s["train"]["lr"] == 0.0001
        assert s["data"]["sft_examples"] == "/content/chat/upload/S71.jsonl"
        assert s["train"]["init_from"] == "/content/chat/sft_tlW169/sft_tlW169.safetensors"
        assert "twin_loss" not in s["train"] and "twin_examples" not in s["data"]


def test_no_other_campaigns_name_or_file_is_used():
    t = W.text()
    for word in ("N1B", "S250", "N2B", "S2B", "S1B", "TL_NT", "tlNT", "SYMW", "train_twins", "twin_loss", "answer_mask",
                 "confirmation", "selection_req", "S74", "S73", "readout_req", "base_C.safetensors"):
        assert word not in t, word
    assert t.count("N250") == 1          # the comment names the ladder base it copies, once; no job or file does
    assert "N250" not in json.dumps(W.render()["jobs"])
    ladder_names = {j["name"] for b in J.BASES for j in J.render(b)["jobs"]} - {"repro_A", "gate"}
    assert not ladder_names & {j["name"] for j in W.render()["jobs"]}


def test_a_stray_occurrence_of_the_ladder_bases_name_refuses(monkeypatch):
    real = J.render

    def bad(base):
        d = real(base)
        d["jobs"][0]["note"] = "see N250"
        return d
    monkeypatch.setattr(J, "render", bad)
    try:
        W.render()
    except ValueError:
        return
    raise AssertionError("a stray N250 was rendered")


def test_a_d1_spec_left_unchanged_refuses(monkeypatch):
    real = J.render

    def extra(base):
        d = real(base)
        d["jobs"].append({"name": "extra", "spec": {"arch": copy.deepcopy(B.D1_ARCH)}})
        return d
    monkeypatch.setattr(J, "render", extra)
    try:
        W.render()
    except ValueError:
        return
    raise AssertionError("a fourth D1 spec was rendered")


def test_each_score_job_waits_for_both_training_jobs():
    by = {j["name"]: j for j in W.render()["jobs"]}
    for s in (1, 2):
        assert by["score_TL_W169_%d" % s]["after"] == ["TL_W169_1", "TL_W169_2"]
