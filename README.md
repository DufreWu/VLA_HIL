# Franka VLA-HIL: Isaac Sim 6.0 + SmolVLA + Jetson Orin NX 16GB

Hardware-in-the-loop (HIL) evaluation of Vision-Language-Action (VLA) 
policies using Franka Panda, Isaac Sim 6.0, SmolVLA, and NVIDIA 
Jetson Orin NX 16GB.

The framework supports grasping and pushing tasks. Demonstrations are 
collected in Isaac Sim 6.0, and SmolVLA policies are fine-tuned using 
LeRobot 0.4.3. Policy inference can be performed on either a GPU server 
or a Jetson Orin NX via HTTP.

**Paper:** [VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms](https://arxiv.org/abs/2612.13613)

Run all commands from the project root. For detailed evaluation 
instructions, see [simulator/README.md](simulator/README.md).

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{wu2026vla,
  title   = {VLA-HIL: Hardware-Aware Closed-Loop Evaluation of VLA Policies on Embedded Platforms},
  author  = {Wu, Chen and Nourian, Amirhossein and Wei, Yubai and Haghbayan, Hashem},
  journal = {arXiv preprint arXiv:2612.13613},
  year    = {2026}
}
```
## Files

| Stage | File | Purpose |
|---|---|---|
| 1–2 | `simulator/franka/collect_demos.py` | Camera + expert demonstrations + success filtering |
| 1–2 | `simulator/franka/scene.py` | Shared Isaac Sim 6.0 scene, stepping, state/action adapter |
| 2 | `simulator/franka/replay_episode.py` | Reproduce a demonstration using only saved targets |
| 2 | `training/preview_episode.py` | GIF and contact sheet from recorded images |
| 2 | `training/convert_dataset.py` | Raw episodes -> local LeRobot train/validation datasets |
| 3 | `training/train_smolvla.py` | Fine-tuning launcher and complete checkpoint export |
| 3 | `training/evaluate_loss.py` | Held-out offline loss; not task success |
| 4 | `jetson_orin_nx/policy_server.py` | Real SmolVLA or mock HTTP inference server |
| 4 | `simulator/franka/run_hil.py` | Host-side synchronous/continuous closed loop |
| 4 | `jetson_orin_nx/diagnose.py` | Read-only JetPack/Python/CUDA report |

## Deployment overview: simulation server + Jetson Orin NX

The HIL experiments use two machines:

| Machine | Role | Python environments |
|---|---|---|
| **Simulation server** (x86 + RTX GPU) | Isaac Sim simulation, demonstration collection, dataset conversion, SmolVLA training/export, closed-loop evaluation | `isaacsim` environment (simulation) + separate training environment (LeRobot 0.4.3) |
| **Jetson Orin NX 16GB** | HTTP inference server for the exported model (`/health`, `/infer`); DVFS latency/energy benchmark | ARM64 PyTorch with JetPack CUDA + LeRobot 0.4.3 |

Data flow: simulation (server) → RGB image + 9-D joint state → HTTP → Jetson inference →
9-D joint targets → simulation. Below, `JETSON_IP` is the Jetson's LAN address and `SERVER`
the server's SSH address. Run all commands from the project root on both machines.

### A. Simulation server

**1. Environments** (keep them separate; see "0. Environments" below):

```bash
# Simulation: Isaac Sim 6.0.0.1, Python 3.12
python3.12 -m venv .venv-isaacsim
.venv-isaacsim/bin/python -m pip install 'isaacsim[all,extscache]==6.0.0.1' \
  --index-url https://pypi.org/simple --extra-index-url https://pypi.nvidia.com

# Training: Python 3.10/3.11 + CUDA PyTorch matching the server GPU
python -m pip install -r requirements-training.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Without a display (e.g. over SSH), pass `--headless` to the simulator scripts; run long jobs in `tmux`.

**2. Collect → check → convert → train** (details in [training/README.md](training/README.md)):

```bash
# isaacsim environment
python simulator/franka/collect_demos.py --task both --episodes 5 --max-attempts 50 \
  --output data/raw_multitask --seed 42 --headless

# training environment
python training/validate_multitask_dataset.py --root data/raw_multitask --task both --strict
python training/convert_dataset.py --raw data/raw_multitask --output data/lerobot \
  --repo-id local/franka_multitask_v2 --val-fraction 0.2 --seed 7 --min-per-task 2
python training/train_smolvla.py --dataset data/lerobot/train \
  --output outputs/smolvla_multitask --export outputs/nx_multitask_v2 \
  --steps 5000 --batch-size 8 --workers 4 --seed 7
```

**3. (Optional) server-side inference baseline** for comparison with the Jetson:

```bash
# Terminal 1, training environment
python jetson_orin_nx/policy_server.py --model outputs/nx_multitask_v2 --host 127.0.0.1 --port 8080 --device cuda
# Terminal 2, isaacsim environment
python simulator/evaluate.py --task both --policy remote --server http://127.0.0.1:8080 \
  --mode sync --episodes 10 --output outputs/eval_server
```

**4. Copy the exported model to the Jetson** (the whole directory, not only the weights):

```bash
rsync -av outputs/nx_multitask_v2/ JETSON_USER@JETSON_IP:PROJECT_DIR/outputs/nx_multitask_v2/
```

**5. Closed-loop evaluation against the Jetson** (isaacsim environment, after B.5):

```bash
curl http://JETSON_IP:8080/health        # check connectivity first

python simulator/evaluate.py --task both --policy remote --server http://JETSON_IP:8080 \
  --mode sync --episodes 10 --output outputs/eval_jetson

# Several seeds
python simulator/evaluate.py --task both --policy remote --server http://JETSON_IP:8080 \
  --mode sync --episodes 10 --seeds 42 43 44 --output outputs/eval_jetson_seeds

# Continuous mode once sync works
python simulator/evaluate.py --task both --policy remote --server http://JETSON_IP:8080 \
  --mode continuous --episodes 10 --execute-steps 10 --prefetch 5 --output outputs/eval_jetson_continuous
```

Output directories must be new. If the server cannot reach the Jetson's LAN address,
open a reverse SSH tunnel on the Jetson and use `http://127.0.0.1:8080` on the server:

```bash
# On the Jetson
ssh -N -R 8080:127.0.0.1:8080 SERVER
```

A tunnel adds round-trip latency; report whether latency results were measured through one.

### B. Jetson Orin NX

**1. System setup:**

```bash
sudo nvpmodel -m 0                  # MAXN power mode (used in our experiments)
sudo nvpmodel -q
python jetson_orin_nx/diagnose.py   # read-only JetPack / Python / CUDA report
```

**2. Python environment:** first install the ARM64 CUDA `torch`/`torchvision` wheels matching
the installed JetPack (NVIDIA Jetson wheels) and check that `torch.cuda.is_available()` is
`True`. Then pin them before installing LeRobot so pip cannot replace them with CPU builds:

```bash
python -m pip freeze | grep -E '^(torch|torchvision|torchaudio)==' > jetson-torch-constraints.txt
python -m pip install -c jetson-torch-constraints.txt 'lerobot[smolvla]==0.4.3'
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**3. Code and model:** clone this repository and make sure `outputs/nx_multitask_v2/` has been
copied from the server (A.4). The first model load downloads the SmolVLA backbone and
tokenizer from Hugging Face; once cached, `HF_HUB_OFFLINE=1` allows offline use.

**4. Test the link with the mock server** (no model loaded):

```bash
python jetson_orin_nx/policy_server.py --mock --host 0.0.0.0 --port 8080
```

On the server, run one episode with `--allow-mock` (the arm holds its pose, so failure is expected):

```bash
python simulator/evaluate.py --task grasping --policy remote --server http://JETSON_IP:8080 \
  --mode sync --allow-mock --episodes 1 --output outputs/hil_mock
```

If the connection is refused, check the firewall: `sudo ufw allow 8080/tcp`.

**5. Start the real inference server** (preferably in `tmux`):

```bash
python jetson_orin_nx/policy_server.py --model outputs/nx_multitask_v2 \
  --host 0.0.0.0 --port 8080 --device cuda
```

Then run A.5 on the server. To log power and temperature on the Jetson meanwhile:

```bash
tegrastats --interval 100 --logfile nx_tegrastats.log
```

**6. DVFS latency and energy benchmark** (Jetson only, no server needed). The script writes
`/sys/.../cpufreq` and the GPU devfreq nodes, so it needs root; `sudo -E $(which python)` keeps
the interpreter with LeRobot installed. Stop the inference server first so it does not share the GPU.

```bash
sudo -E $(which python) jetson_orin_nx/benchmark/benchmark_dvfs.py \
  --model outputs/nx_multitask_v2 --output jetson_orin_nx/benchmark/results \
  --task both --samples-per-config 20 --repetitions 3 --collect-energy --seed 7
```

Frequency lists and sysfs paths are in [jetson_orin_nx/benchmark/jetson_orin_nx.yaml](jetson_orin_nx/benchmark/jetson_orin_nx.yaml).
The script restores the original DVFS settings on exit; if it is killed, run
`sudo nvpmodel -m 0` (or reboot) to restore the defaults. Plot the result CSVs with
`jetson_orin_nx/benchmark/data_analysis_*.ipynb`.

## 0. Environments

Keep THREE environments conceptually separate:

1. **Simulation host:** an Isaac Sim **6.0.0** environment with NumPy and
   Pillow. Do not install LeRobot into it. A binary installation can instead use
   `/path/to/isaac-sim/python.sh` for the simulator scripts.
2. **Training host:** a separate Python 3.10/3.11 environment with a CUDA PyTorch
   build compatible with your host GPU (including Blackwell if applicable).
3. **NX:** a separate environment with ARM64 CUDA PyTorch/torchvision matching
   its actual JetPack. Training and NX both use **LeRobot 0.4.3** for this project.

In the training environment:

```bash
python -m pip install -r requirements-training.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

LeRobot 0.4.3 is deliberately pinned; current `main` uses different APIs. The
host's CUDA/PyTorch combination still needs validation. This package does not
change system drivers or install a CPU PyTorch build onto Jetson.

For a lightweight preview/mock/test environment only:

```bash
python -m pip install -r requirements-tools.txt
```

## 1. First collect TWO episodes, inspect them, and replay

In your Isaac Sim environment:

```bash
python simulator/franka/collect_demos.py \
  --output data/smoke_raw --episodes 2 --max-attempts 6 --seed 42
```

A fixed RGB camera views the whole workspace; the viewport is also positioned
near the robot. The simulation uses a 60 Hz physics step and 20 Hz action/data
sampling. Each observation contains:

- `observation.images.camera1`: 256 x 256 RGB pixels;
- `observation.state`: nine measured joint positions;
- `action`: nine **issued absolute joint position targets**, not next states;
- timestamp, episode ID (directory), frame index, task and seed/initial position.

The order is `panda_joint1 ... panda_joint7`, then both finger joints.
Arm units are radians, finger units are meters. Joint-name mapping is checked.
The camera image and state are captured before `expert.forward()` writes the
next targets. Those targets are held for three physics steps (0.05 s).
Rendering must not advance physics; the adapter checks the actual physics-time
increment and the converter rejects irregular timestamps.

The controller is called at 20 Hz, making the demonstration slower than your
original 60 Hz example. This is intentional and must remain consistent with
training and execution. The full teacher trajectory takes about 19.5 simulation
seconds plus settling; wall time depends on rendering hardware.

**Scene correction:** NVIDIA's `target_position` is a hand-link position. This
adapter adds the controller's 0.10 m approach offset to the desired cube center.
The work surface remains at z=0. The default ground is replaced with a lower
floor, avoiding a coplanar ground collider on the tabletop.

A successful episode must have lifted the cube above 0.08 m, then leave it within
4 cm XY and 1.5 cm height of the fixed target, with both fingers open, and less
than 5 mm variation over the last second. This is a basic manipulation criterion,
not a full contact/collision safety assessment. Only successful trajectories
are saved; all attempts retain metrics in `attempts.jsonl`.

Preview (any NumPy/Pillow environment):

```bash
python training/preview_episode.py --episode data/smoke_raw/episode_000000
```

Open `preview.gif` or `contact_sheet.jpg`. Confirm the camera sees the cube,
gripper and placement, and that the saved frame sequence contains the grasp.

Replay in the Isaac Sim environment:

```bash
python simulator/franka/replay_episode.py --episode data/smoke_raw/episode_000000
```

**Do not launch a long training run unless replay reports success.** If there
are no successful episodes, inspect `latest_preview.png`, `attempts.jsonl`, and
the terminal. Check hand/cube geometry and the teacher trajectory first.

## 2. Collect a dataset and convert it

For the current two-task dataset (grasping + pushing), collect raw episodes in
Isaac Sim and validate them before conversion:

```bash
python simulator/franka/collect_demos.py \
  --output data/raw_multitask --episodes 20 --max-attempts 80 --seed 7

python training/validate_multitask_dataset.py --input data/raw_multitask
```

The validation step checks task coverage, image size, action ranges, timestamps,
metadata consistency and the expected grasp/push markers before any training data
is built. After a valid raw set is produced, convert it to the LeRobot split used
by the trainer:

```bash
python training/convert_dataset.py \
  --raw data/raw_multitask --output data/lerobot \
  --repo-id local/franka_multitask_v2 --val-fraction 0.2 --seed 7 --min-per-task 2
```

This creates separate `data/lerobot/train` and `data/lerobot/val` datasets for
both tasks. Splitting is by episode, not frame, and split provenance is saved.
Images are stored as images rather than encoded video. Nothing is uploaded to
Hugging Face.

## 3. Fine-tune, evaluate and export

The current workspace verifies the smoke-training path on CPU before any full run:

```bash
python training/train_smolvla.py \
  --dataset data/lerobot/train --device cpu \
  --output outputs/smolvla_multitask --export outputs/nx_multitask_v2 \
  --steps 20 --batch-size 8 --workers 4 --seed 7
```

This is an integration smoke test, not a usable control policy. The command above
has already been run successfully in this workspace and produces a checkpoint plus
an exported bundle under the output directories shown.

For a longer CPU-only run, keep the same device override and increase the step
count as needed:

```bash
python training/train_smolvla.py \
  --dataset data/lerobot/train --device cpu \
  --output outputs/smolvla_multitask --export outputs/nx_multitask_v2 \
  --steps 5000 --batch-size 8 --workers 4 --seed 7
```

On a compatible CUDA host, omit `--device cpu` and use the same dataset/output
paths. The first run downloads pretrained SmolVLA/VLM/tokenizer assets and
requires internet access. The launcher uses upstream LeRobot training, overrides
input/output features for this Franka scene, and disables Hub/W&B uploads.

The exported bundle includes policy weights/config, preprocessing and
postprocessing files, normalization tensors, and `scene_contract.json`. Copy the
**entire directory**, not just model weights. The actual output bundle is created
under `outputs/nx_multitask_v2` when the export step succeeds.

## DVFS latency and energy benchmark

The Jetson Orin NX benchmark is implemented in
`jetson_orin_nx/benchmark/benchmark_dvfs.py`. It reuses the deployed VLA model
and the same inference path as the server: one RGB image, the 9D robot state, and
proper preprocessing/postprocessing for the action chunk. All supported CPU/GPU
frequency pairs are evaluated, each configuration is repeated multiple times with
randomized ordering, and the benchmark restores the original DVFS settings before
exiting.

Example:

```bash
python jetson_orin_nx/benchmark/benchmark_dvfs.py \
  --model outputs/nx_multitask_v2 \
  --output jetson_orin_nx/benchmark/results \
  --task both \
  --samples-per-config 20 \
  --repetitions 3 \
  --collect-energy \
  --seed 7
```

This produces:

- `config.json`
- `inferences.csv`
- `power_samples.csv`
- `repetitions.csv`
- `summary.csv`

The power samples are timestamped and integrated over the full inference window
for energy in joules. Empty or invalid measurements are left as null values rather
than being silently estimated.

Optional held-out loss:

```bash
python training/evaluate_loss.py --model outputs/nx_multitask_v2 --dataset data/lerobot/val
```

This evaluates a configurable number of batches. Flow-matching loss is stochastic
(seed fixed by this script); it is NOT closed-loop task success. Validate using
fresh simulation seeds with the model server on your host GPU first.

## Closed-loop DVFS study (Continuous mode)

Inference-only heatmaps do not show what a DVFS point does to the *task*. This
study runs the same Continuous-mode closed loop at three Jetson configurations
(`jetson_orin_nx/benchmark/closed_loop_dvfs.yaml`, chosen from the open-loop sweep):

| Name | CPU / GPU [MHz] | Open-loop latency | VDD_IN power | vs. 2.5 s chunk horizon |
|---|---|---|---|---|
| `performance` | 1984 / 714 | 788 ms | 8.9 W | refilled before the 1.25 s execute window ends |
| `balanced` | 1036.8 / 612 | 1421 ms | 6.4 W | partially stale chunks, holds |
| `powersave` | 422.4 / 408 | 3122 ms | 5.6 W | every chunk expired on arrival |

On the Jetson (root is needed to pin frequencies; original governors and limits
are restored on exit or SIGTERM):

```bash
sudo -E python jetson_orin_nx/policy_server.py --model outputs/nx_multitask_v2 \
  --device cuda --port 8080 --dvfs-control
```

On the simulation server:

```bash
python simulator/evaluate.py --policy remote --server http://JETSON_IP:8080 \
  --mode continuous --execute-steps 25 --prefetch 20 --task both --episodes 20 \
  --seed 42 --timeout 30 --headless \
  --dvfs-configs jetson_orin_nx/benchmark/closed_loop_dvfs.yaml --energy \
  --output outputs/dvfs_closed_loop
python simulator/analyze_dvfs_closed_loop.py outputs/dvfs_closed_loop
```

Protocol:

- **Same initial state.** Cube pose is drawn once per (task, seed, episode) and
  reused for every configuration; the robot is reset to the same home pose. The
  server seeds SmolVLA's flow-matching noise per chunk index (`noise_seed`), so the
  k-th chunk of an episode uses the same noise under every configuration.
- **Order.** Configurations are rotated per episode (cyclic Latin square) to spread
  thermal drift; each DVFS switch is followed by a settle period and warm-up inferences.
- **Timing.** Control ticks are paced to wall clock. A returned chunk is released
  only after `ceil(measured capture-to-arrival delay x 20 Hz)` ticks, then replaces
  the queue with its not-yet-elapsed slots. If Isaac Sim runs slower than real
  time the action delay in simulated time is still the measured one;
  `real_time_factor` and `deadline_misses` are logged per episode.
- **No early abort.** With `--dvfs-configs` the starvation abort is disabled, so every
  failure runs to the timeout and energy windows are comparable.
- **Per-episode metrics** (`episodes.jsonl`): success, completion time (sim s), AJJ,
  collision, Jetson VDD_IN energy over the episode window (`energy_j`, Jetson clock),
  energy inside inference calls, mean power, inference latency, action delay,
  holding time, SoC temperature, actual CPU/GPU frequency.
- **Outputs.** `summary_dvfs.csv` per (config, task); `table_closed_loop.tex` with SR
  95% Wilson CIs and energy per successful task; `paired_tests.json` with exact
  McNemar tests against the first config (`performance`) on matched episodes.

Energy is whole-board VDD_IN over wall-clock time. If `real_time_factor` is well
below 1 the window is stretched; report it alongside energy.

## 4A. Test networking before loading a model

On NX (or another host), using NumPy/Pillow only:

```bash
python jetson_orin_nx/policy_server.py --mock --host 0.0.0.0 --port 8080
```

In the host Isaac Sim environment, replace `NX_IP` with its LAN IP:

```bash
python simulator/franka/run_hil.py \
  --server http://NX_IP:8080 --mode sync --allow-mock \
  --episodes 1 --seconds 5 --output outputs/mock_link
```

The mock repeats the current joint state. The robot should hold position; a
failed manipulation score is expected. This tests RGB/state upload, schema,
request IDs, response decoding and actuation only. It does not emulate VLA.

## 4B. Real model on host, then NX

On the training host, start the real server:

```bash
python jetson_orin_nx/policy_server.py --model outputs/nx_multitask_v2 --device cuda
```

In another terminal with Isaac Sim activated:

```bash
python simulator/franka/run_hil.py \
  --server http://127.0.0.1:8080 --mode sync \
  --episodes 5 --seed 10042 --output outputs/host_policy
```

Shared host GPU memory must fit both simulation and inference. If it does not,
move inference to NX once its CUDA environment is ready.

On NX, first inspect the actual installed stack:

```bash
python jetson_orin_nx/diagnose.py
```

The correct wheels depend on the installed JetPack, so no wheel URL or Docker tag
is given here. Install compatible CUDA-enabled ARM64 PyTorch
and torchvision for that JetPack first. Verify `torch.cuda.is_available()`.
To keep pip from replacing those working wheels, create constraints from their
installed versions in the NX environment:

```bash
python -m pip freeze | grep -E '^(torch|torchvision|torchaudio)==' > jetson-torch-constraints.txt
python -m pip install -c jetson-torch-constraints.txt 'lerobot[smolvla]==0.4.3'
python jetson_orin_nx/diagnose.py
```

If dependency resolution conflicts, resolve it against the actual JetPack report;
do not remove constraints and silently install different torch wheels.

Copy the project and full `outputs/nx_multitask_v2` bundle to NX. First model load may
also need Hugging Face cache/internet for the backbone/tokenizer. Then:

```bash
python jetson_orin_nx/policy_server.py --model outputs/nx_multitask_v2 --device cuda --port 8080
```

On the simulator host:

```bash
python simulator/franka/run_hil.py \
  --server http://NX_IP:8080 --mode sync \
  --episodes 5 --output outputs/nx_sync
```

After successful synchronous trials:

```bash
python simulator/franka/run_hil.py \
  --server http://NX_IP:8080 --mode continuous \
  --execute-steps 25 --prefetch 10 --episodes 10 \
  --output outputs/nx_continuous
```

### Timing and scope

- `sync`: physics waits for each response. Functional validation only.
- `continuous`: inference runs in one worker while the main thread advances
  physics and attempts to pace at real time. It keeps at most one outstanding
  observation. Returned chunks are indexed relative to the originating tick;
  expired action slots are skipped and future slots replaced, not blindly appended.
- This is a basic asynchronous baseline, **not RTC/Jetson-PI**. It does not
  condition predictions on already committed actions. Discontinuities can still
  reduce task success. The entire 50-step prediction horizon is 2.5 s at 20 Hz;
  if latency exceeds it, no action remains usable. Do not change FPS to conceal it.
- Queue exhaustion holds the measured joint position. Five simulation seconds
  without a usable action aborts. Joint limits are enforced and clipping logged.
- The server is a single-client LAN prototype using JSON and lossless PNG, not a
  production multi-robot service. HTTP is intentionally simple; no ROS 2 is required.
- Logs include action targets/state, hold/clipping events, observation IDs, skipped
  slots, request round-trip milliseconds and server processor/model milliseconds.
  Round-trip timing starts after JSON encoding; server timing excludes PNG decoding.
  These fields are not full camera-to-actuator latency. No cross-host clocks are
  subtracted. `real_time_factor` reports simulated time / measured wall time.
- A continuous run with low real-time factor is **not evidence of real-time HIL**.
  Inspect it before studying deployment delay or DVFS.
- Success is checked over the final second of a fixed-duration episode. A policy
  that completes and later moves the cube away will count as failure.
- This package controls simulation only. It does not include a physical Franka
  driver, collision-monitoring layer, battery model or power logger. On NX you can
  separately record `tegrastats --interval 100 --logfile nx_tegrastats.log`.

## Validation and troubleshooting

```bash
python -m unittest discover -s tests -v
```

Six tests cover PNG transport, joint/schema validation, stale-chunk trimming,
success criteria, raw sampling validation and a live mock-server HTTP round trip.
They do not substitute for the simulator replay, training smoke test or GPU tests.

| Symptom | Check |
|---|---|
| Experimental Franka import error | Isaac Sim must be 6.0.0 with the examples extension installed |
| No RGB / black frames | View `latest_preview.png`; check render product and GPU rendering |
| Unexpected physics increment | Inspect manual stepping in `scene.advance`; do not bypass timestamp checks |
| No successful demonstrations | Check actual grasp/lift, hand target offset and camera preview |
| Replay fails | Resolve action semantics and drive settings before training |
| Training feature mismatch | Use the converter/launcher together with LeRobot 0.4.3 |
| Missing processors in exported model | Copy/export the complete `pretrained_model` directory |
| HTTP connection refused | Check NX IP, port 8080, server process and network reachability |
| Entire returned chunk expired | Check measured inference latency against the 2.5 s horizon |

## API references used

- Isaac Sim 6.0 manipulation: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/core_api_tutorials/tutorial_core_adding_manipulator.html
- Explicit stepping: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/introduction/quickstart_isaacsim_robot.html
- RenderingManager: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.core.rendering_manager/docs/index.html
- Franka controller source (tag v6.0.0): https://github.com/isaac-sim/IsaacSim/blob/v6.0.0/source/extensions/isaacsim.robot.experimental.manipulators.examples/isaacsim/robot/experimental/manipulators/examples/franka/pick_place.py
- LeRobot SmolVLA: https://huggingface.co/docs/lerobot/v0.4.3/en/smolvla
- LeRobot code tag: https://github.com/huggingface/lerobot/tree/v0.4.3
