"""Stage 3(a)'s chat campaign is the token ladder's N1B campaign with the base's name changed, at chat seed 1, for four bases.
Claude Opus 5.5, 2 Dec 2026. CPU only."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "colab_chat"))
import b2cue_jobs as B  # noqa: E402
import ladder_chat_jobs as J  # noqa: E402
import tp_chat_jobs as T  # noqa: E402


def test_the_file_on_disk_is_the_rendering_and_the_ladders_files_are_untouched():
    assert open(T.OUT).read() == T.text()
    for b in J.BASES:
        assert open(J.out_path(b)).read() == J.text(b)


def test_each_base_is_n1bs_seed_1_campaign_but_for_the_name():
    got = T.render()
    ref = J.render("N1B")
    ref.pop("_comment")
    want_ref = [j for j in ref["jobs"] if j["name"] not in T.SHARED and "TL_N1B_2" not in j["name"]]
    by = {j["name"]: j for j in got["jobs"]}
    assert [j["name"] for j in got["jobs"][:2]] == ["repro_A", "gate"]
    assert got["jobs"][:2] == [j for j in ref["jobs"] if j["name"] in T.SHARED]
    for i, b in enumerate(T.BASES):
        mine = json.loads(json.dumps([j for j in got["jobs"] if b in j["name"]]))
        for j in mine:      # scheduling only: a later base's watch also waits for the previous base's chat stage
            if j["name"] == f"watch_sft_tl{b}" and i:
                assert j["after"] == ["gate", f"TL_{T.BASES[i - 1]}_1"] and j["after_terminal"] is True
                j["after"] = ["gate"]
        assert json.loads(json.dumps(mine).replace(b, "N1B")) == want_ref
    assert {k: got[k] for k in got if k not in ("jobs", "_comment")} == {k: ref[k] for k in ref if k != "jobs"}
    names = [j["name"] for j in got["jobs"]]
    assert len(names) == len(set(names)) == 2 + 4 * len(want_ref)
    assert not any("_2_" in n or n.endswith("_2") for n in names)
    for b in T.BASES:
        sft, tl = by[f"sft_tl{b}"]["spec"], by[f"TL_{b}_1"]["spec"]
        assert sft["arch"] == tl["arch"] == B.D1_ARCH
        assert sft["train"]["init_from"] == f"/content/chat/upload/base_tl{b}.safetensors" and sft["train"]["steps"] == 1500
        assert tl["train"]["init_from"] == f"/content/chat/sft_tl{b}/sft_tl{b}.safetensors" and tl["train"]["seed"] == 1
        assert tl["data"]["sft_examples"] == "/content/chat/upload/S71.jsonl"
        assert tl["arch"] == B.D1_ARCH


def test_no_other_campaigns_name_is_used():
    t = json.dumps(T.render()["jobs"])
    for word in ("N1B", "N250", "S250", "W169", "SYMW", "train_twins", "twin_loss", "S74", "base_C.safetensors"):
        assert word not in t, word
    ladder = {j["name"] for b in J.BASES for j in J.render(b)["jobs"]} - set(T.SHARED)
    assert not ladder & {j["name"] for j in T.render()["jobs"]}
