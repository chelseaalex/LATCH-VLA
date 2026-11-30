# LATCH-VLA

Binding historical events to closed-loop robot actions on a frozen SimpleMemVLA / RoboMME stack.

> Anonymous code release for review. No model weights, datasets, or trained checkpoints are included.

## Method

| Component | Location |
| --- | --- |
| Historical evidence → current object binding (VideoJev + track/physical checks) | `src/latch_vla/action_readers.py`, `binding.py`, `verified_repick_reader.py` |
| 24-d goal encoding and dual-stream goal tokens | `src/latch_vla/action_model.py`, `binding_model.py`, `goal_interface.py` |
| LoRA-adapted action expert with BC + ranking + preservation | `src/latch_vla/binding_train.py`, `backbones/.../memory_consistency.py` |
| Execution-grounded object ledger (causal GRU + contact/release) | `src/latch_vla/event_audit.py`, `integrated_memory.py`, `motor_memory.py`, `contact_release.py` |
| Object-constrained closed-loop refinement Γ | `src/latch_vla/motor_guard.py`, `motor_geometry.py` |
| Frozen VideoJev judge service | `src/latch_vla/focus_server.py`, `external/videojev/` |

## Setup

```bash
conda create -n latch-action python=3.10 pip -y
conda run -n latch-action python -m pip install -r environments/action.txt
conda create -n latch-reader python=3.11 pip -y
conda run -n latch-reader python -m pip install -r environments/reader.txt
export PYTHONPATH=$PWD/src/latch_vla:$PWD/src/latch_vla/backbones/simplememvla
python scripts/download_weights.py --list
python scripts/download_weights.py simplememvla
python scripts/download_weights.py videojev
```

Override paths with `LATCH_WEIGHTS`, `LATCH_SIMPLEMEMVLA`, `LATCH_VIDEOJEV`, `LATCH_DATA`, and `LATCH_WORK` (`src/latch_vla/settings.py`).
RoboMME / simulator assets are installed separately.

Frozen calibration used by the ledger and motor refinement lives under `configs/calibration/`.
Point `configs/calibration/event.json` `path` to your trained event checkpoint under `$LATCH_WEIGHTS`.

## Training (main route)

```bash
# optional stage-1 single-stream warm start
python -m action_train --work $LATCH_WORK/training
# dual-stream binding + LoRA (main paper objective)
python -m binding_train --work $LATCH_WORK/training --init $LATCH_WORK/training/models/jev.pt
```

## License

Original code: Apache-2.0 (`LICENSE`). Third-party notices: `THIRD_PARTY_NOTICES.md`, `licenses/`.
