# Binding curriculum for the next Ember base

10 December 2026 · Data and evaluation preparation

## Matched prose pretraining pair

The matched pretraining comparison uses a separate natural-prose curriculum. The chat generator below remains available for follow-up experiments and evaluation. The control reproduces the archived N250 corpus bytes. The treatment replaces complete prose passages at equal token lengths while preserving the main validation slice and dialogue state-token positions.

| Verified preparation | Main | Annealing tail |
| --- | ---: | ---: |
| Planned sampled positions per arm | 3,481,600,000 | 614,400,000 |
| Inserted binding tokens in the treatment pool | 3,061,283 | 595,734 |
| Complete binding documents in the treatment pool | 22,492 | 3,135 |
| Treatment binding targets contributing to loss in sampler replay | 3,483,561 | 635,030 |

Both arms use the same seed, architecture and 4.096 billion-position budget. The full-corpus scan found zero matching 13-word passages containing a held-out name across the four sealed panels. Two added short name–value proximity flags crossed document boundaries. Training has not started.

## Chat curriculum and evaluation

Builds 18,432 synthetic training documents using the Paperkiln chat renderer. In each scene the questions cover both named people, and their values are exchanged independently of their order. The topics are clothing colours, carried items and drinks.

| Source | Documents | Mix placement |
| --- | ---: | --- |
| Foundation | 4,096 | Main mix |
| Context across turns | 8,192 | Main mix and annealing tail |
| Transfer with distractors or revisions | 6,144 | Annealing tail |

From this directory, use Python 3.11 or later to generate the corpus, seal an independent local holdout, and check the package.

```sh
python3 -B curriculum.py build
python3 -B curriculum.py seal
python3 -B curriculum.py verify
python3 -B benchmark.py self-test
```

The generator creates three document sources for `corpus/mix_pretrain.py`. The `plan` subcommand supplies the source paths and normalized ratios for a given existing mix. For example:

```sh
python3 -B curriculum.py plan --main fineweb=0.73,dialogue=0.27 --tail fineweb=0.53,dialogue=0.47 --total-bytes 4200000000
```

This uses a capped byte share based on corpus availability. Record actual tokenized exposure using the launch tokenizer and manifest. For a matched comparison, use identical architecture, tokenizer, token budget and pretraining seeds. Record what the binding data replaces. Development checkpoints may be chosen by token exposure, with a read around the main-to-tail transition.

The 128 development cases can be scored at intermediate checkpoints. A seal draws 24 independent groups, expanding to 384 cases across familiar and held-out colour words and layouts. Each complete group in a test cell requires both queried people to be correct at both colour assignments. The evaluator also scores recovery after an unhelpful reply and recall using the model's own preceding reply.

Run the evaluator against a separate native-only local Ember preview. Record the actual checkpoint identifier and choose a distinct output path per run.

```sh
python3 -B benchmark.py run --split development --url http://127.0.0.1:7864 --checkpoint CHECKPOINT_ID --output runs/development.json
```

Use `--split sealed` only after selecting and fixing the evaluation checkpoint. The report keeps case-level scores and raw replies. An interrupted run can resume with the same command. The tests accept short colour answers and common explicit-owner statements.

To check speaker-name retention, provide locally held `speaker_reference/panel.json` and `speaker_reference/analysis.json` before sealing. These use the existing 72-case speaker-name panel and its scored baseline. The seal records their digests when present. The colour evaluation works without that reference, with the combined release gate requiring the speaker-name evaluation. The dataset, holdout, model outputs and local speaker reference are generated or supplied locally and ignored by Git. The public generator uses independent holdout vocabulary and layouts. It provides no original sealed prompts, answer key, or model checkpoint.
