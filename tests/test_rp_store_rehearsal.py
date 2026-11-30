"""tools/colab_chat/rp_store_rehearsal.json: the store-backed runner's rehearsal on RunPod and the sm_89 throughput probe
(AI_ML/transfer_programme/stage3a/RUNPOD_PORT.md). Its training job is Stage 3(a)'s recipe (tp_R1A.json's pt_tp_R1A) but for the
registered differences, so the probe's steps an hour are the recipe's; its data job is base 2's rehearsal's. Claude Opus 5.5,
30 Nov 2026."""
import copy
import json
from pathlib import Path

CC = Path(__file__).resolve().parents[1] / "tools" / "colab_chat"


def load(name):
    return json.loads((CC / name).read_text())


def test_the_training_job_is_the_stage_recipe_but_for_the_registered_differences():
    reh = load("rp_store_rehearsal.json")
    pt = next(j for j in reh["jobs"] if j["name"] == "pt_rp")
    ref = copy.deepcopy(next(j for j in load("tp_R1A.json")["jobs"] if j["name"] == "pt_tp_R1A")["spec"])
    spec = copy.deepcopy(pt["spec"])
    assert spec["arch"] == ref["arch"] and spec["data"]["T"] == ref["data"]["T"] == 1024
    assert spec["data"]["vocab"] == ref["data"]["vocab"] and spec["data"]["vocab_cap"] == ref["data"]["vocab_cap"]
    for k in ("lr", "batch", "accum", "clip", "eval_windows", "gradmap_every", "seed", "optimizer", "precision", "attention_kernel"):
        assert spec["train"][k] == ref["train"][k], k
    assert spec["train"]["lr_schedule"] == dict(ref["train"]["lr_schedule"], warmup_steps=60)
    assert (spec["train"]["steps"], spec["train"]["checkpoint_every"], spec["train"]["eval_every"]) == (1200, 200, 200)
    assert spec["data"]["corpus"].endswith("rehearsal.main.ids") and spec["data"]["anneal"] == {
        "corpus": "/content/chat/data/rehearsal.tail.ids", "from_fraction": 0.5}
    assert spec["export"] == {"formats": ["safetensors"]} and spec["out_dir"] == "/content/chat/pt_rp"
    # what the rehearsal exercises: a mark pushed and fetched, the pod lost after a push, the store's resume
    assert pt["snapshot_steps"] == [200] and pt["pod_loss_drill_step"] == 400 and pt["halt_on_failure"] is True
    assert pt["env"] == {"MICROTORCH_CHECKPOINT_TXN": "1"} and pt["store_branch"] == "ckpt-RP" and pt["after"] == ["data"]
    assert spec["train"]["steps"] % spec["train"]["checkpoint_every"] == 0 and 400 % spec["train"]["checkpoint_every"] == 0


def test_the_data_job_and_inputs_are_base_2s_rehearsals_and_nothing_else_runs():
    reh, b2 = load("rp_store_rehearsal.json"), load("base2_rehearsal.json")
    assert [j["name"] for j in reh["jobs"]] == ["data", "pt_rp"]
    assert reh["jobs"][0] == b2["jobs"][0]
    assert reh["store_inputs"] == b2["store_inputs"] == [{"branch": "main", "prefix": "seed/vocab", "to": "chat/upload"}]
    assert not any(j.get("rung_of") for j in reh["jobs"])
    assert reh["store_release_grace_s"] == 600 and reh["store_stall_halt"] is True and reh["store_push_cap_gb"] == 10
