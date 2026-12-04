# Isaac Sim for RoboDojo and RoboLab (A100, H100, B200)

LIBERO and LIBERO-Pro need no simulator GPU: their MuJoCo simulators render on the CPUs of the inference machines.
RoboDojo and RoboLab run in **Isaac Sim**. Each running episode is one Isaac Sim process (an "App") on a simulator GPU.
PEAR's recipe reaches the Apps through Ray nodes started with the role `robodojo` or `robolab`.

This page covers how we set these simulators up, what ran where, and the problems we had to fix. The commands in
`../README.md` assume a cluster set up like this.

## What we ran

| Simulator | Isaac Sim | GPU (driver) | Apps per GPU | GPU memory per App | Host memory per App | Used for |
|---|---|---|---|---|---|---|
| RoboDojo | 6.1.0 (RoboDojo PR 74) | A100-SXM4 40 GB (595.112.07) | 4 | 9.9 GB | 12.7 GB | every RoboDojo number on the page, both models |
| RoboDojo | 6.1.0 (same install) | H100 80 GB (580.178.04) | 7 | 10.6 GB | about 12.7 GB | post-training rollouts |
| RoboLab | 6.0.1 (RoboLab v0.3.3) | A100-SXM4 40 GB (595.112.07) | 4 | 8.9 GB | 10.8 GB | PEAR-27B's RoboLab numbers |

- **A100 machines**: ml.p4d.24xlarge, 8 × A100 40 GB. Four RoboDojo Apps use 95% of a 40 GB card; four RoboLab
  Apps use 87%.
- **FlashRobo-27B's RoboLab numbers** ran on a co-author's 8 × B200 machines.
- **Inference** ran on other GPUs: H100 or A100 machines, started as Ray `rollout` nodes. See `../README.md`, Inference.
- **Isaac Sim does not need RT cores.** Its RTX renderer ran on A100 as well as H100 and B200.

## What the renderer needs from the machine

1. **The driver's graphics user-space libraries**: `libGLX_nvidia`, `libEGL_nvidia`, the Vulkan ICD
   (`nvidia_icd.json`), the EGL vendor file (`10_nvidia.json`) and `libnvoptix`.
   - A full driver install (Ubuntu's `nvidia-driver-*` packages, DGX OS) puts them in the system paths, and nothing
     more is needed.
   - A compute-only install lacks them. Extract them from the driver's `.run` file of the **same version**: PEAR's
     `scripts/install.sh robodojo` with `NVIDIA_GRAPHICS_VERSION=<driver version>` does this.
   - Then point `VK_ICD_FILENAMES` (RoboDojo) or `ROBOLAB_VULKAN_ICD` (RoboLab), `__EGL_VENDOR_LIBRARY_DIRS` and
     `LD_LIBRARY_PATH` at that directory.
2. **In a container: the graphics capability.** The container needs `NVIDIA_DRIVER_CAPABILITIES=all`, so that
   `/dev/nvidia-modeset` exists.
   - Without it, the RTX renderer crashes right after start with a segmentation fault in `librtx.scenedb`, even when
     the libraries above are present.
   - Our own inference containers lacked this capability. That is why our Isaac Apps ran on separate A100 machines.
3. **The driver version decides the Isaac Sim version.**
   - Drivers older than 580: use PEAR's own installs (`scripts/install.sh robodojo` / `robolab`, Isaac Sim 5.1).
     **None of the fixes below apply.**
   - Drivers 580 and newer: Isaac Sim 5.1 crashes at start (`librtx.scenedb`, IsaacSim issues 677 and 912). Use Isaac
     Sim 6.x as below. Our machines ran 580.x and 595.x.

**H100 without root.** On our H100 machines (driver 580, compute-only install, no root), the RoboDojo node ran inside a
user and mount namespace (`unshare -Urm`). The graphics libraries came from the driver's `.run` file, and the GL, EGL
and Vulkan loaders from Ubuntu's packages. All of it was unpacked into a user directory, and the Ray node was started
in that namespace.

## RoboDojo on Isaac Sim 6.1

1. **Install** the environment from pinned sources: RoboDojo PR 74 head `538f838b`, Isaac Sim 6.1.0, Isaac Lab
   `afca7b09`, cuRobo `895c6517`, XPolicyLab `4a6b2847`, Python 3.12. The Assets take about 66 GB.

   ```bash
   OMNI_KIT_ACCEPT_EULA=YES bash install_robodojo61.sh $WORK_DIR
   ```

   It writes `$WORK_DIR/envs/robodojo61` and `$WORK_DIR/robodojo_runtime/RoboDojo`, and records what it built in
   `robodojo_runtime/MANIFEST.txt`. The machines that produced our numbers reported isaacsim 6.1.0.0, isaaclab 0.54.3,
   torch 2.6.0 (cu124), warp-lang 1.18.0 and numpy 1.26.4.

2. **Patch PEAR.** Use the FlashRobo checkout of PEAR (`../../1_post_training/3rdparty/checkout_pear.sh`): its patch
   0003 adds the switches for a pip-installed Isaac Sim. Then add the Fabric fix:

   ```bash
   python patch_robodojo_fabric.py $PEAR_ROOT
   ```

   Without it, **every camera frame of an episode stays the frame of its reset** while the arm moves. The model is
   then acting blind and success collapses (to about 10%). The patch sets `config.sim.use_fabric = True` under Isaac
   Sim 6.x and changes nothing on 5.1.

3. **Start the simulator nodes** with PEAR's `scripts/start_ray_node.sh robodojo <head ip>:6379`, with these variables
   set:

   | Variable | Value |
   |---|---|
   | `ROBODOJO_PYTHON` | `$WORK_DIR/envs/robodojo61/bin/python` |
   | `ROBODOJO_ROOT` | `$WORK_DIR/robodojo_runtime/RoboDojo` |
   | `ROBODOJO_KIT_EXTS_DIR` | `$WORK_DIR/robodojo_runtime/kit_exts` |
   | `ROBODOJO_EXPERIENCE` | `$ROBODOJO_ROOT/third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit` |
   | `ROBODOJO_SKIP_DENOISER_WAIT` | `1` (Isaac Sim 6.1 never writes the OptiX denoiser line that PEAR waits for) |
   | `ROBODOJO_XDG_RUNTIME_DIR` | a writable directory of your own |
   | `SETUPTOOLS_SCM_PRETEND_VERSION`, `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO` | `0.0.post1.dev101` (cuRobo asks for its version at import) |
   | `VK_ICD_FILENAMES`, `__EGL_VENDOR_LIBRARY_DIRS`, `LD_LIBRARY_PATH` | only with a compute-only driver (see above) |
   | `ROBODOJO_APPS_PER_GPU` | see "Apps per GPU" |

   The directories named by `ROBODOJO_ROOT`, `ROBODOJO_KIT_EXTS_DIR` and the host-library and omni-config paths must
   exist before Ray starts. Otherwise the simulator servers restart in a loop with no traceback in the log.

4. **Check in a smoke run** (`SMOKE=1`, two episodes) that the frames change between turns. The success rate does
   not reveal frozen frames until it collapses.

**The renderer setting matters.** On a co-author's B200 machines, switching from real-time rendering + DLSS (Isaac
Sim 6.1, our setting) to path tracing (Isaac Sim 6.2 pre-release) moved FlashRobo-27B's RoboDojo success by about 2
points. Compare models only on the same simulator setup.

## RoboLab on Isaac Sim 6.0.1

1. **PEAR's own install first.** Run `WORK_DIR=$WORK_DIR bash scripts/install.sh robolab` in the PEAR checkout. Its
   Isaac Sim 5.1 environment will not start on a driver ≥ 580, but it builds `$WORK_DIR/robolab_runtime`, which the
   6.0.1 setup reuses: scene assets, host libraries, `omni_config` and the Vulkan ICD.
2. **Isaac Sim 6.0.1 environment.** This uses RoboLab v0.3.3 (`dc338388`) with its `isaac60` extra and writes
   `$WORK_DIR/envs/robolab60`. Ours reported isaacsim 6.0.1.0, isaaclab 3.0.0b2.post1, robolab 0.3.3 and Python 3.12.

   ```bash
   PEAR_ROOT=$PEAR_ROOT WORK_DIR=$WORK_DIR bash install_robolab60.sh
   ```

3. **Gripper-width correction: required on Isaac Sim 6.x.**
   - The bug: Isaac Lab 3 orders quaternions (x, y, z, w), but PEAR's RoboLab controller reads (w, x, y, z). The
     reported gap between the finger pads is then mirrored: 8.3 cm when open and 16.6 cm when closed on nothing. The
     gripper itself moves correctly.
   - The fix: apply `../patches/robolab-gripper-width.patch` and set `ROBOLAB_MIRRORED_PAD_GAP_CM=16.62` when
     evaluating; the true width is then 16.62 − the reading.

   ```bash
   git -C $PEAR_ROOT apply $PWD/../patches/robolab-gripper-width.patch
   ```

   Without it, PEAR-27B scores 15–16% on RoboLab-120 instead of 36.7% (the PEAR paper reports 37.3%).
4. **Compute-only driver only:** run `python patch_robolab_icd.py $PEAR_ROOT`, then set `ROBOLAB_VULKAN_ICD` to the
   `nvidia_icd.json` extracted from the driver's runfile.
5. **Start the simulator nodes.**
   - `start_ray_split.sh robolab <gpus> <head ip>:6379` sets `ROBOLAB_PYTHON` (the 6.0.1 environment),
     `ROBOLAB_LOCAL_DIR`, `ROBOLAB_OMNI_CONFIG_PATH`, `ROBOLAB_HOST_LIB_DIR` and the ICD variables.
   - Or set the same variables yourself and use PEAR's `start_ray_node.sh robolab`. `ROBOLAB_APPS_PER_GPU` sets the
     Apps per GPU.
6. **Checks before a full run.**
   - Close the gripper on nothing: the state's `gripper.width` must be near 0. A reading of 16.6 means the correction
     is not active. An open gripper reads 8.3 either way, so it shows nothing.
   - PEAR-27B on RoboLab-120 at 256k should land near 37%.

## Apps per GPU

Every App holds one episode from start to end: a RoboLab episode at 256k takes 5–70 minutes. Measured cost per App:

| | A100 40 GB | H100 80 GB |
|---|---|---|
| GPU memory, RoboDojo | 9.9 GB | 10.6 GB |
| GPU memory, RoboLab | 8.9 GB | not measured |
| Host memory | 10.8–12.7 GB | about 12.7 GB |
| First App's warm-up (scene baked into Kit's cache) | about 4 min | |
| Each later App's start | 40–60 s | |
| One physics + rendering step | 1.2–1.9 s | |

- **What we used:** 4 per A100 40 GB and 7 per H100 80 GB. PEAR's defaults are, for RoboDojo, 8 per H100 and 24 per
  GB300; for RoboLab, 10 per GPU.
- **On larger cards (B200):** start at 10–12 per GPU. Raise the number only while all three of these hold:
  - more than 15% of GPU memory is free;
  - there is 13 GB of free host memory per added App;
  - the step time stays under about 2 s.
- **Total Apps.** Episodes in flight = min(inference replicas × `SESSIONS_PER_REPLICA`, total Apps). Apps beyond that
  stay idle; for more speed, add inference replicas.
- **Too many Apps.** A simulator server refuses Apps beyond its per-GPU limit, and PEAR aborts the evaluation after 3
  refusals in a row. "already runs N processes" in the log means: lower `*_APPS_PER_GPU`, or add simulator GPUs.

## Machine roles

- **Inference machines:** `scripts/start_ray_node.sh rollout`. They run the vLLM replicas, and LIBERO's CPU
  simulators.
- **Simulator machines:** `... robodojo` or `... robolab`. They run one simulator server per GPU, each with N Apps.
- **One machine in both roles:** `start_ray_split.sh` starts two Ray nodes on one machine, separated by
  `CUDA_VISIBLE_DEVICES`: for example GPUs 0–4 for inference and 5–7 for RoboLab. It is the launcher we used for this,
  with the machine-specific paths turned into variables.

## Problems we hit

| Symptom | Cause and fix |
|---|---|
| RoboDojo: all frames of an episode are identical, success around 10% | Fabric off under Isaac Sim 6.x: `patch_robodojo_fabric.py` |
| RoboDojo servers restart in a loop, no traceback | missing placeholder directories (`ROBODOJO_ROOT`, kit extensions, omni config, host libraries): create them before Ray starts |
| RoboLab: PEAR-27B at 15–16% | Isaac Sim 6.x without the gripper-width correction |
| Segfault in `librtx.scenedb` at start | Isaac Sim 5.1 on a driver ≥ 580 (use 6.x), or a container without the graphics capability |
| `EpisodeLost ... no reply within 600s` | one App hung. PEAR reruns that episode from the start (`TRAJECTORY_RESTART` in the log): rare ones are normal, many mean one simulator machine is unwell |
| Ray fails to start, socket path too long | Ray's temp dir must be short (unix socket paths < 107 bytes): set `RAY_TMPDIR=/tmp/ray_$USER` |
| Hydra: "Could not append to config: item already at ..." | an override of a key that exists needs `++`; `../scripts/_common.sh` does this |

## Files

```
install_robodojo61.sh     RoboDojo on Isaac Sim 6.1 from pinned sources (RoboDojo PR 74)
install_robolab60.sh      RoboLab v0.3.3 on Isaac Sim 6.0.1 (after PEAR's own `install.sh robolab`)
patch_robodojo_fabric.py  PEAR: RoboDojo's physics write to Fabric under Isaac Sim 6.x (frozen frames otherwise)
patch_robolab_icd.py      PEAR: ROBOLAB_VULKAN_ICD names the Vulkan ICD (compute-only driver installs)
start_ray_split.sh        one machine's GPUs split between inference (rollout) and RoboLab Apps
```

The PEAR patches and the launcher derive from mit-han-lab/pear (Apache License 2.0).

What has not been run end to end in this exact form:
- `install_robodojo61.sh` codifies the recipe of our hand-built environment.
- `start_ray_split.sh` replaces machine-specific paths with variables.

Every pin, setting and fix above is the one our runs used.
