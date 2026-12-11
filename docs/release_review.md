# Release review: licences, weights, datasets, and the pre-release checklist (P4-licence)

Reviewed on December 9, 2026, against `origin/main` at `88faf12`; the scan and census numbers were re-measured with logs after the review fixes (sections 7 and 8 name the logs and SHAs). This is a review, not a decision. Nothing has been
published, the repository's visibility is unchanged, and **no `LICENSE` file has been added**: choosing the licence is
the owner's call (section 5 gives a recommendation). This is not legal advice. Before a public release, someone with
authority (the PI, or the university's technology-transfer office) should confirm the licence choice and the two open
permission questions in section 6.

How the facts below were gathered:

* **Python dependencies:** `scripts/tools/licence_census.py` (groups in `configs/licence_census.yaml`) reads
  `importlib.metadata` (`License-Expression`, `License`, the `License ::` classifiers, else the start of the
  `LICENSE`/`COPYING` file) in each installed environment on the GPU cluster. There were 281 distributions in `sonic`,
  156 in `trajgen` and 237 in `dreamcontrol` (cluster logs `logs/p4fix_census_{sonic,trajgen,dreamcontrol}.log`, one
  JSON row per package in the matching `.json`, branch worktree of `wave3/p4-licence-r1` at `924b206`). The installers are
  `scripts/env/install_{sonic,trajgen,dreamcontrol}_env.sh`, with pins in `scripts/env/constraints/*.txt`; the exact
  freeze is in `configs/versions.yaml` (`env_freeze`).
* **Upstream clones:** the `LICENSE` and `legal/` files in `submodules/` (at the pins in
  `scripts/remote/clifford/submodules.pins`).
* **Hosted models:** the Hugging Face model API (`license` tag) and the upstream `LICENSE`/README files, at the URLs
  cited in each row.
* **Scans:** `scripts/tools/release_scan.py` (section 7).

## 1. Summary

| Question | Answer |
|---|---|
| Can the code in this repo be published? | Yes, with one constraint: 7 files (1,570 lines) adapted from DreamControl must keep DreamControl's **non-commercial** licence (section 3.1). |
| Can the weights we use be committed to the repo? | **No.** None are committed today, and none should be. Users download each one from its upstream source (section 4). |
| Must the README tell users anything? | Yes. List the licence of every model and dataset, especially: the motion generator (DreamControl code plus an OmniControl checkpoint trained on HumanML3D/AMASS) is **research / non-commercial only**, while SONIC is under the NVIDIA Open Model License. |
| Secrets in git history? | **None found** on any branch that is on GitHub (0 hits for 9 credential rules over 2,160 blobs and 225 commits of the 32 GitHub branches; section 7, `logs/p4fix_scan_github_history.log`). |
| Large files? | One blob ≥ 1 MiB: `configs/sim/hand_collision_vertices.npz` (1,597,332 B). It is a geometry cache derived from the G1 meshes. The total pack size is 12.16 MiB. |
| Host names / paths / `internal/`? | At `origin/main` (tree): **no user names and no user home paths**. One GPU cluster's short name appears in **157 files** (mostly the `scripts/remote/clifford/` path) and the other's in **7 files**. `internal/` is referenced 201 times in 92 files. Details are in section 7. |
| Recommended licence | **Apache-2.0** for the project's own code, with the DreamControl-derived files carved out under DreamControl's licence (section 5). |

## 2. Upstream code the repo depends on (`submodules/`, never modified, not redistributed)

| Upstream | Pin | Licence (file) | Redistribution | What this repo does |
|---|---|---|---|---|
| **DreamControl** (GenRobo) | `ec28b508` | Custom **non-commercial** licence. Copyright (c) 2025-Present General Robotics Technology Inc. Source: `submodules/DreamControl/LICENSE`, https://github.com/GenRobo/DreamControl/blob/main/LICENSE | §3.1: you may redistribute only under this licence, with a complete copy of it and with every notice kept. §3.2: derivative works may add terms only if those terms keep the §3.3 use limitation and name the derivative files. §3.3: "only may be used or intended for use non-commercially" (research or evaluation). §1: works that "merely link (or bind by name) to the interfaces of" the Work are **not** derivative works. | Cloned by the user at the pin; imported at runtime (that counts as linking, which is allowed); **7 files adapted** (section 3.1). DreamControl itself adapts OmniControl (MIT), PyRoki (MIT), IsaacLab, ASAP, HumanoidVerse and unitree_rl_gym (its README, "Acknowledgement"). |
| **GR00T-WholeBodyControl** (NVIDIA, GEAR-SONIC) | `1e1ec4f5` | Dual licence: **source code Apache-2.0**; **model weights NVIDIA Open Model License**. Sources: `submodules/GR00T-WholeBodyControl/LICENSE`, `legal/`, https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/LICENSE. Its third-party notices list unitree_sdk2_python (BSD-3-Clause), XRoboToolkit (MIT), robosuite (Apache-2.0), tpm (MIT) and BeyondMimic (MIT). | Apache-2.0 §4: keep the copyright and NOTICE text, include the licence, and mark modified files. | Cloned at the pin; small pieces adapted (section 3.2); the G1 MJCF/URDF and meshes are read at runtime, and two geometry caches derived from them are committed (section 3.3). |

## 3. Third-party material inside this repository

### 3.1 DreamControl-derived code: these files must stay under DreamControl's licence

Each of these files says `ADAPTED FROM ... DreamControl commit ec28b508` in its header:

| File | Lines | Upstream source |
|---|---|---|
| `src/agentic_humanoids/motiongen/upstream_adapted/button_refine.py` | 426 | `Button_Press*/refine_motions.py` (the cost function is copied verbatim) |
| `src/agentic_humanoids/motiongen/upstream_adapted/button_retarget.py` | 254 | button-press PyRoki retarget script |
| `src/agentic_humanoids/motiongen/upstream_adapted/guided_diffusion.py` | 189 | `TrajGen/utils/model_util.py`, `TrajGen/diffusion/gaussian_diffusion.py` (the OmniControl/MDM lineage, MIT) |
| `src/agentic_humanoids/motiongen/sampler.py` | 239 | `TrajGen/sample/generate.py` |
| `src/agentic_humanoids/motiongen/hints.py` | 262 | `TrajGen/utils/text_control_example.py` |
| `src/agentic_humanoids/motiongen/pick/retarget.py` | 112 | pick retarget script |
| `src/agentic_humanoids/motiongen/pick/refine.py` | 88 | pick refine script |

DreamControl's §3.2 decides how these files can be released. They may be published, but only with a copy of
DreamControl's `LICENSE`, with its copyright notice kept, and with the non-commercial use limitation, and they must be
**identified** as the files that carry those terms. The cleanest way to satisfy this is to move the 7 files into a
single directory, such as `src/agentic_humanoids/motiongen/upstream_adapted/`, which three of them already occupy, and
put DreamControl's `LICENSE` and a short `NOTICE` in that directory. The rest of the code imports DreamControl modules
by name. That counts as linking, which is not a derivative work under DreamControl §1, so the rest of the code may carry
a different licence.

There are two other routes. One is to ask General Robotics for permission to release the adapted files under the
project licence (DreamControl's authors include members of this lab). The other is a clean-room rewrite. A rewrite does **not**
make the motion generator usable commercially, because the runtime still needs the DreamControl clone and its
non-commercial checkpoint stack.

Several other files only **reproduce numbers or prompt strings** from DreamControl, for example
`motiongen/README.md` (prompts "verbatim upstream") and `sim/motion_prep.py`. Prompt strings and numeric constants are
facts or short phrases, so the risk is low. They should still be credited in the NOTICE.

### 3.2 GR00T-WholeBodyControl-derived snippets (Apache-2.0)

* `src/agentic_humanoids/adapter/export_sonic.py`: the entry schema is adapted from
  `gear_sonic/data_process/convert_soma_csv_to_motion_lib.py`, and the per-joint axis table is copied from it.
* `src/agentic_humanoids/tracking/reference.py`: adapted from the same converter.
* `src/agentic_humanoids/schemas/g1.py`: the joint-order maps are copied from `gear_sonic/envs/manager_env/robots/g1.py`.
* `src/agentic_humanoids/schemas/g1_limits.py`: generated from `g1_29dof_rev_1_0.xml`.

Apache-2.0 allows all of this. When the repo is released, the obligations are: keep these attributions in the file
headers (they are there now), add a `NOTICE` entry naming NVIDIA GR00T-WholeBodyControl (Apache-2.0), and say in
each file that it was modified.

### 3.3 Robot geometry derived from upstream assets

`configs/sim/dex3_link_hulls.npz` (89 kB) and `configs/sim/hand_collision_vertices.npz` (1.6 MB) are built from the Dex3
hand meshes in GR00T-WholeBodyControl's `gear_sonic/data/assets/robot_description/urdf/g1/main.urdf` (Apache-2.0 repo).
Unitree publishes the original G1 descriptions under BSD-3-Clause (unitree_ros,
https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE, "Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY
CO.,LTD."). Both licences allow redistribution with attribution. Credit Unitree and NVIDIA in the NOTICE.

### 3.4 Code from a teammate repository (open question)

`src/agentic_humanoids/perception/interop/hse_schema.py` (and `interop/convert.py`, `interop/locator.py`) say they are
"Adapted from humanoid_skill_execution@c14f5de". No licence for that repository was found in this checkout. **Get
its authors' agreement, or its licence, before release.**

### 3.5 Media committed under `docs/`

Four files: `docs/results_data/057/button_press_0_tracking.png` and three mp4s of 0.21-0.55 MB each. They are renders of
our own runs in Isaac Sim / MuJoCo. Under the NVIDIA Omniverse License Agreement (shipped with the Isaac Sim wheel as
`isaacsim/LICENSE.txt`), §2 lets you "Distribute user generated content that you develop using Omniverse, such as
video, audio, stills". MuJoCo is Apache-2.0.

## 4. Model weights and datasets

None of these are in git. All of them live under the git-ignored `assets/`, `submodules/` or `${HF_HOME}`, and are
fetched by the installers or on first use. Sizes and SHA-256 hashes are in `configs/versions.yaml`.

| Item (where it is used) | Licence (source) | May we redistribute it? | How users get it | Attribution |
|---|---|---|---|---|
| **GEAR-SONIC checkpoint** `nvidia/GEAR-SONIC`: `sonic_release/last.pt`, 469,418,283 B (tracking) | **NVIDIA Open Model License** (HF tag `license_name: nvidia-open-model-license`, https://huggingface.co/nvidia/GEAR-SONIC; text at https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Commercial use is allowed. You may not bypass its guardrails without a substantially similar replacement (§2.1); doing so terminates the licence. | Allowed, with a copy of the agreement and a "Notice" file containing "Licensed by NVIDIA Corporation under the NVIDIA Open Model License". **Recommended: don't.** | `download_from_hf.py --training --no-smpl` in `scripts/env/install_sonic_env.sh` | NVIDIA notice and citation |
| SONIC's Bones-SEED SMPL motion archive (~30 GB) | Same HF repository | n/a | **Not downloaded** (`--no-smpl`) | – |
| **OmniControl checkpoint** `assets/dreamcontrol/omnicontrol_ckpt/model_humanml3d.pt`, 174,792,507 B (motiongen) | The code is MIT (https://github.com/neu-vi/OmniControl/blob/main/LICENSE, "Copyright (c) 2022 Yiming Xie"). Its README says its dependencies and datasets "each have their own respective licenses". It was trained on **HumanML3D**, which is built from **AMASS**. | **No.** AMASS (https://amass.is.tue.mpg.de/license.html) is non-commercial, and the dataset "may not be reproduced, modified and/or made available in any form to any third party". It also forbids training networks "for commercial use of any kind". The licence does not explicitly address a trained checkpoint, so treat it as research-only and do not redistribute it. | The Google Drive link in DreamControl's TrajGen README (`scripts/dreamcontrol/stage_trajgen_workspace.sh`) | Cite OmniControl, HumanML3D and AMASS |
| **HumanML3D** statistics in the DreamControl clone (`TrajGen/dataset/`) | The HumanML3D repo is MIT (https://github.com/EricGuo5513/HumanML3D/blob/main/LICENSE). Its README: "Due to the distribution policy of AMASS dataset, we are not allowed to distribute the data directly." | No (part of DreamControl; AMASS terms) | It comes with the DreamControl clone. The full dataset is not needed at runtime. | Cite HumanML3D |
| **SMPL / SMPL-X body models** | MPI licence, non-commercial, no redistribution (https://smpl.is.tue.mpg.de/modellicense.html) | No | **Not needed**: `motiongen/sampler.py` uses a parameter-free `NullSmpl` stand-in, so no SMPL file is downloaded. Note that the `smplx` **Python package** (installed in `trajgen`, `sonic` and `dreamcontrol`) ships MPI's "Software Copyright License for non-commercial scientific research purposes" (its `.dist-info/LICENSE`). Users install it themselves through pip. | Cite SMPL if it is used |
| **CLIP ViT-B/32** `~/.cache/clip/ViT-B-32.pt`, 353,976,522 B (OmniControl text encoder) | The `clip-anytorch` package is MIT ("Copyright (c) 2021 OpenAI", its `.dist-info/LICENSE`; the same as https://github.com/openai/CLIP/blob/main/LICENSE). The licence file does not mention the weights. | Don't. It is fetched automatically from OpenAI's URL. | First OmniControl load | Cite CLIP |
| **GloVe subset** `assets/dreamcontrol/glove/*` (~10 MB, T2M text features) | GloVe vectors: Open Data Commons PDDL (public domain), per the GloVe project page https://nlp.stanford.edu/projects/glove/. **That page refused the connection during this review, so this is not re-verified.** | It would be allowed, but there is no need | `scripts/dreamcontrol/stage_trajgen_workspace.sh` | Cite GloVe |
| **OWLv2** `google/owlv2-base-patch16-ensemble` (perception, `learned`/`hybrid`) | **Apache-2.0** (HF tag) | Yes, with the licence. Not needed. | HF download on first use (`${HF_HOME}`) | Cite OWLv2 |
| **Grounding DINO** `IDEA-Research/grounding-dino-tiny` | **Apache-2.0** (HF tag) | Yes. Not needed. | HF | Cite |
| **SAM 2.1** `facebook/sam2.1-hiera-small` | **Apache-2.0** (HF tag) | Yes. Not needed. | HF | Cite SAM 2 |
| **Depth Anything V2 Small** `depth-anything/Depth-Anything-V2-Small-hf` | **Apache-2.0** (HF tag; upstream README: "Depth-Anything-V2-Small model is under the Apache-2.0 license", Base/Large/Giant are CC-BY-NC-4.0) | Yes. Not needed. | HF | Cite |
| **Depth Anything V2 Metric-Indoor-Small** `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | **Unverified.** The HF card has **no licence tag**, and the upstream README states licences only for the relative-depth models. The model is fine-tuned on Hypersim; Hypersim's own licence was not checked here. | **Treat as unknown: do not redistribute.** Before release, ask the authors, or switch to the Apache-2.0 relative model plus our own metric scaling. | HF | Cite |
| **Isaac Sim 5.1 / 4.5** (pip wheels `isaacsim*`) | **NVIDIA Omniverse License Agreement**. The wheel metadata says "NVIDIA Proprietary Software", and the text is in `isaacsim/LICENSE.txt` (latest: https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html). §2 allows distributing apps you build on Kit "provided that the Kit itself is not distributed". | **No** (never ship the wheels or Kit) | `pip install isaacsim[...]` from NVIDIA's index (installer) | – |
| **Isaac Lab 2.3.2** | The source is **BSD-3-Clause** (https://github.com/isaac-sim/IsaacLab/blob/main/LICENSE, "Copyright (c) 2022-2026, The Isaac Lab Project Developers"). The pip wheel's metadata says "NVIDIA Proprietary Software". | Not needed | pip (installer) | – |
| **CUDA / cuDNN / NCCL** wheels (`nvidia-*`) | NVIDIA proprietary EULAs (wheel metadata); NCCL is BSD-3-Clause | No | pip | – |
| **Claude** (live agent provider: `agent/llm/claude.py`, `claude_cli.py`; `configs/pipeline_full.yaml`) | A hosted API under Anthropic's commercial terms; no weights. The `anthropic` SDK is MIT. | n/a | Users supply their own `ANTHROPIC_API_KEY` or `api_key_file`. The default pipeline replays recorded agent outputs and needs no key. | – |
| **Kimodo** (planned and not used yet: `docs/motion_generation_options.md`) | Code Apache-2.0 (https://github.com/nv-tlabs/kimodo). `nvidia/Kimodo-G1-RP-v1` is under the NVIDIA Open Model License and is **not** gated (HF API). The text encoder is LLM2Vec; `motion_generation_options.md` says it is on a **gated Llama-3-8B**. The **Meta Llama 3 Community License** (https://github.com/meta-llama/llama3/blob/main/LICENSE) §1.b requires a copy of the licence, the visible text "Built with Meta Llama 3", a Notice file and compliance with the Acceptable Use Policy; §2 requires a separate licence above 700 M monthly active users. Note: Kimodo's README does not name the encoder's HF ID, so the Llama-3 dependency is taken from our own notes and was not re-verified. | No (gated; users accept Meta's licence on HF) | HF, after accepting Meta's licence | "Built with Meta Llama 3" if anything derived from it is distributed |

## 5. Recommended licence for this repository

**Recommendation: Apache-2.0 for the project's own code, with the 7 DreamControl-derived files carved out under
DreamControl's licence (section 3.1). Model weights and datasets stay out of the repo.**

The constraints behind this:

1. **DreamControl's licence is non-commercial, and its §3.2 travels with the adapted files.** Those files therefore
   cannot be relicensed under any permissive licence. Its §1 linking exception does let the rest of the code carry its
   own licence.
2. **The ecosystem we build on is mostly Apache-2.0**: GR00T-WholeBodyControl code, Kimodo code, MuJoCo, the
   perception models, PyTorch-adjacent libraries, and Isaac Lab (BSD-3, which is compatible). Apache-2.0 matches the
   snippets we adapted from GR00T-WBC (section 3.2), has an explicit patent grant, which matters for robotics code, and
   has a standard `NOTICE` mechanism for the attributions listed in sections 3-4. MIT would also be compatible, but it
   has no patent grant and no NOTICE convention.
3. **No copyleft dependency is bundled.** The repo ships no environments or binaries. The copyleft packages that pip
   installs into the user's environments do not constrain the source licence: `easydict` and `frozendict`
   (LGPL-3.0), `qpsolvers` (LGPLv3, `dreamcontrol` env only), `quadprog` (GPLv2+, `dreamcontrol` env only), `hidapi`
   (BSD or GPLv3, dual) and `certifi`/`tqdm`/`orjson` (MPL-2.0 in part). If a **container or binary** is ever
   published, these and the NVIDIA proprietary wheels need their own review: Isaac Sim/Kit and CUDA may not be
   redistributed (section 4).
4. **Model weights are not redistributed**, so their licences do not bind the code licence. The README must still
   say, prominently, that the end-to-end pipeline is **for research / non-commercial use only**, because of
   DreamControl, the OmniControl checkpoint trained on AMASS/HumanML3D, and the `smplx` package. SONIC itself (NVIDIA
   Open Model License) allows commercial use.

The alternative, if one licence for the whole repo is preferred: a non-commercial licence for everything, either
DreamControl's own licence text or PolyForm Noncommercial 1.0.0. This is simpler, with no carve-out, but the
non-dependent parts (schemas, frames, adapter, eval, deploy, perception, agent) would also become non-commercial.
CC BY-NC is not suitable for code.

What a release with the recommended licence needs (do not add these until the owner decides):
`LICENSE` (Apache-2.0); `NOTICE` (GR00T-WBC Apache-2.0, Unitree BSD-3, OmniControl/MDM MIT lineage, DreamControl
credit); `src/agentic_humanoids/motiongen/upstream_adapted/LICENSE` (planned; DreamControl text) with the 7 files moved or
listed there; a "Licences of models and data" section in `README.md` (copy the table in section 4); and
`license = "Apache-2.0"` in `pyproject.toml`, which currently has no licence field.

## 6. Open questions for the owner

1. Licence choice (section 5), and whether the university's IP policy needs a sign-off.
2. Permission or licence for the code adapted from `humanoid_skill_execution` (section 3.4).
3. Optional: ask General Robotics whether the 7 adapted files may be released under the project licence (section 3.1).
4. The licence of Depth Anything V2 Metric-Indoor-Small (section 4).

## 7. Pre-release checklist and scan results

Re-run the scan with `scripts/tools/release_scan.py` (rules: `configs/release_scan.yaml`). It is read-only and never
rewrites history. It reads every blob reachable from the given revisions once and matches text blobs line by line,
then the commit messages, the author and committer names and e-mails, and annotated tag messages. It also searches
for the literal values in the git-ignored `configs/cluster.env` / `configs/real/hosts.env` (ssh aliases, user names,
checkout paths) and reports those by variable and kind only (`cluster.env:AH_CLUSTER_HOST[user]`, `[host-part1]`,
`[path-user]`, ...). The report starts with every scanned ref and its commit SHA and says which term files were
loaded and which were missing (with a warning, so a missing file cannot pass for a clean host-name scan). From a
worktree, pass the main checkout's files with `--local-files`.

```bash
git for-each-ref refs/remotes/origin --format='%(refname:short)' --exclude=refs/remotes/origin/HEAD > logs/refs.txt
python3 scripts/tools/release_scan.py --revs $(cat logs/refs.txt) --json logs/scan_history.json > logs/scan_history.log
python3 scripts/tools/release_scan.py --tree --revs origin/main --json logs/scan_tree.json > logs/scan_tree.log
```

No dedicated secret scanner (gitleaks, trufflehog, detect-secrets) was installed on the review machine. The scan uses
the regex rules in `configs/release_scan.yaml` instead: private keys, AWS, Anthropic, OpenAI, GitHub, Hugging Face,
Google and Slack tokens, and quoted `api_key`/`secret`/`token`/`password` assignments. Running gitleaks once more
before publication is cheap insurance.

Measured on December 9, 2026, on the laptop checkout (the term files exist only there), after the review fixes
(logs in the main checkout's git-ignored `logs/`: `p4fix_scan_{github_history,main_history,main_tree,head_tree}.log`
plus a `.json` each with every redacted hit; `p4fix_refs.txt` is the ref list, and each log's first lines give every
ref with its SHA). `configs/cluster.env` was loaded (8 terms); **`configs/real/hosts.env` does not exist on that
machine**, so robot host names were not searched for as literal terms (the robot IPs are still covered by the IPv4 rule).

| Scope | Blobs | Commits | Secret hits | Home paths | Private IPv4 | E-mails | `internal/` refs | Cluster-env terms | Blobs ≥ 1 MiB |
|---|---|---|---|---|---|---|---|---|---|
| All 32 GitHub branches, full history (`origin/main` = `b2a333e`) | 2,160 | 225 | **0** | 9 in 4 files | 121 in 14 files | 17 in 9 files | 538 in 112 files | 1,433 in 165 files | 1 |
| `origin/main` history only (`b2a333e`) | 1,983 | 178 | **0** | 9 in 4 files | 83 in 13 files | 11 in 9 files | 525 in 111 files | 1,274 in 163 files | 1 |
| `origin/main` tree only (`b2a333e`) | 1,244 | – | **0** | 7 in 4 files | 41 in 13 files | 6 in 4 files | 202 in 93 files | 347 in 160 files | 1 |
| Tree of this branch after merging main (`c8c30cc`) | 1,247 | – | **0** | 2 in 2 files | 41 in 13 files | 10 in 4 files | 201 in 92 files | 347 in 160 files | 1 |

`main` moved twice while this was measured (other tickets merging), so the numbers differ from the first version of
this review (`88faf12`: 1,232 blobs in the tree); the logs pin the exact SHAs. E-mail hits count file contents and
commit messages only; commit identities are counted separately as distinct sets (below). No annotated tags exist.

What the hits are, and what to do before release:

- [x] **Secrets:** 0 hits in every scope. `.gitignore` already covers `.env`, `.env.*`, `configs/cluster.env` and
  `configs/real/hosts.env`, and the Claude provider reads its key only from the environment or a key file.
- [x] **Large files:** one blob ≥ 1 MiB, `configs/sim/hand_collision_vertices.npz` (1,597,332 B, derived geometry,
  section 3.3). The largest media file is 0.55 MB. No checkpoint, `.pt` or `runs/` output is in any GitHub branch.
- [x] **Absolute home paths:** after this change the tree has 2 hits, both harmless: a one-letter fake home directory
  in a test fixture (`tests/unit/test_run_job_share.py`) and an elided example path in
  `scripts/remote/clifford/README.md`. The extra hits at `b2a333e` (7 in 4 files) and in history come from the first
  version of `scripts/tools/release_scan.py` and its test, whose fixtures are now assembled from parts so the tool no
  longer flags itself. Every cluster-env term hit is of kind `[host-part1]` (the two clusters' short names): the
  `[user]`, `[path-user]` and whole-value terms have **0 hits** in the tree and in the history of every GitHub branch.
- [ ] **Cluster host names:** the short name of the cluster behind the `scripts/remote/clifford/` path
  (`AH_CLUSTER_CLIFFORD_HOST[host-part1]`) appears in 159 files of this branch's tree, most of them that path itself.
  The other cluster's short name (`AH_CLUSTER_HOST[host-part1]`) appears in 9 files: `docs/status.md`,
  `docs/results.md`, `configs/ui.yaml`, `scripts/cluster/README.md`, `src/agentic_humanoids/common/README.md`,
  `src/agentic_humanoids/motiongen/README.md`, `src/agentic_humanoids/orchestrator/README.md`,
  `src/agentic_humanoids/orchestrator/pick/README.md` and `src/agentic_humanoids/sim/cameras/README.md`. These are
  short nicknames, not resolvable host names, and no full ssh alias appears. Before a public release, decide whether
  to rename `scripts/remote/clifford/` to a neutral name (for example `scripts/remote/gpu/`, planned) and replace the 9
  mentions with "the GPU cluster".
- [x] **Private IPv4:** every private address added anywhere in the 32 branches' history is on the G1's own robot LAN
  (`192.168.123.x`: Unitree's documented defaults for the robot PCs and the Inspire hands) or the Inspire hand's
  factory address on `192.168.11.x` (in `scripts/real/robot/inspire_hand.py`); checked with a `git log -p` grep over
  the same refs. These are not site-specific; keep them. The rule now also matches `KEY=IP` assignments (the first
  version skipped them, which hid `host=192.168.123.x` in `scripts/deploy/record_state.py` and
  `src/agentic_humanoids/deploy/config.py`); only `==` version pins such as `tensorrt==10.3.x.y` are skipped.
- [x] **E-mails in files:** the tree hits are `example.org` test fixtures (`tests/unit/test_code_snapshot.py`,
  `tests/unit/test_derive_snapshot.py`, the scanner and its test). History adds Anthropic `noreply` co-author
  trailers in 4 commit messages and in an older version of `docs/New task/GAPS_OVERNIGHT.md`.
- [ ] **Author and committer identities:** the history of the 32 branches has 5 distinct author e-mails (one GitHub
  `noreply`, two university addresses, one personal address and **one auto-generated from a laptop's hostname**),
  5 distinct committer e-mails (GitHub's web-flow `noreply` instead of the hostname one) and 6 distinct names. The
  hostname e-mail embeds a campus Wi-Fi host name with an IP address, because git was not configured with
  `user.email` on that machine. Publishing the history publishes all of them. Either accept that, or publish a squashed
  release branch. Do not rewrite `main`. Set `user.email` on every machine that commits.
- [ ] **`internal/` references:** 201 in 92 files in this branch's tree, for example `README.md` (90), `configs/demo_v1.yaml`
  (27), `configs/demo_e2e.yaml` (24), `configs/versions.yaml` (`remote_revisions` source), and the provenance lines in
  `sim/sonic_runner.py`, `sim/motion_prep.py` and `upstream_adapted/guided_diffusion.py`. `internal/` is git-ignored
  and **no `internal/` file is in any GitHub branch**. These are dangling links for outside readers, so replace them
  with public docs or remove them.
- [x] **History outside GitHub:** the review clone also has a remote-tracking branch from the cluster checkout
  (`246f985`, a snapshot of November 27 that **does** contain 109 `internal/` files, research scratch scripts with
  host paths, and personal host-transfer notes; re-checked with `git ls-tree -r --name-only 246f985`, 109 paths
  under `internal/`). Its full-history scan numbers from the first version of this review had no log and are dropped.
  It is not on GitHub (`git branch -r --contains 246f985` lists only
  that remote). **Never push that remote's branches to GitHub.**
- [ ] **`docs/New task/`:** agent run notes (`PROGRESS.md`, `GAPS_OVERNIGHT.md`, ...) with a space in the directory
  name. Review them, move them, or drop them from the public tree.
- [ ] **Licence files:** add `LICENSE`, `NOTICE`, the DreamControl carve-out and the README "Licences of models and
  data" section (section 5) once the owner chooses.
- [ ] **Open permissions:** section 6, items 2 and 4.
- [ ] **Re-run** `release_scan.py` (both commands above) on the exact commit to be published, and confirm `secrets=0`.

## 8. Python dependency licences (installed metadata, cluster environments)

The packages were grouped by their declared licence with `scripts/tools/licence_census.py` (first matching group of
`configs/licence_census.yaml`, stricter licences first, so a dual "BSD or GPL" package counts as GPL). The groups are
only a triage. Every non-permissive or unknown entry is listed by name. Source: cluster logs
`logs/p4fix_census_{sonic,trajgen,dreamcontrol}.log` and `.json` (December 9, 2026). Counts in the first version of
this review were tallied by hand without a log; the script's counts differ by at most 2 per group, and it corrected
two entries (`vhacdx` has an MIT `LICENSE` file; `smplx` is not installed in `dreamcontrol`).

| Group | `sonic` (281) | `trajgen` (156) | `dreamcontrol` (237) |
|---|---|---|---|
| Apache-2.0 | 65 | 16 | 34 |
| MIT | 82 | 72 (incl. `clip-anytorch`, `vhacdx` from their LICENSE files) | 73 (incl. `vhacdx`) |
| BSD / ISC / PSF / BSL-style | 85 | 44 | 76 (incl. `cmeel-boost`, BSL-1.0) |
| MPL-2.0 (in part) | 3: `certifi`, `orjson`, `tqdm` | 2: `certifi`, `tqdm` | 2: `certifi`, `tqdm` |
| LGPL | 2: `easydict`, `frozendict` | 1: `easydict` | 2: `easydict`, `qpsolvers` |
| GPL | 1: `hidapi` (dual BSD / GPLv3) | 0 | 2: `hidapi` (dual), `quadprog` (GPLv2+) |
| Non-commercial | 1: `smplx` (MPI licence, from its LICENSE file) | 1: `smplx` | 0 |
| NVIDIA proprietary | 41: 25 `isaacsim*` 5.1, the `isaaclab` wheel, 14 `nvidia-*` CUDA libs, and `aiohappyeyeballs` (flagged only by a stray "Other/Proprietary" classifier next to PSF-2.0) | 16: `nvidia-*` CUDA libs | 38: 25 `isaacsim*` 4.5, `omniverse-kit`, 12 `nvidia-*` |
| Other (listed) | 0 | 2: `embreex` (BSD-style copyright text) | 5: `embreex`, `cmeel-qhull` (Qhull licence, not verified), `cmeel-console-bridge`, `cmeel-tinyxml`, `cmeel-zlib` (zlib) |
| No licence metadata | 1: `agentic_humanoids` (no licence field yet) | 2: `agentic_humanoids`, `isaac_utils` (part of DreamControl, so DreamControl licence) | 5: `agentic_humanoids`, `isaac_utils`, `isaaclab_assets`/`_rl`/`_tasks` (Isaac Lab, BSD-3) |

Packages this repo declares itself (`pyproject.toml`): `pydantic` (MIT), `numpy` (BSD-3), `pyyaml` (MIT). Optional:
`anthropic` (MIT), `pytest` (MIT), `ruff` (MIT), and `pyzmq`/`scipy`/`msgpack` (deploy extra). `pyzmq` and `msgpack`
are not installed in the three scanned environments, so check their metadata when they are installed. `gear_sonic`
reports Apache-2.0, and `pyroki`, `jaxlie`, `viser`, `yourdfpy` and `trimesh` report MIT. `torch` reports BSD-3-Clause,
`jax` Apache-2.0, `transformers` Apache-2.0, `mujoco` Apache-2.0 and `warp-lang` Apache-2.0.
