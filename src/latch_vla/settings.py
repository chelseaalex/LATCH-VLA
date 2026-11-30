"""Repository locations, interpreters and frozen calibration; every path can be overridden."""

import json
import os
from pathlib import Path
import sys

CODE=Path(__file__).resolve().parent
REPO=CODE.parents[1]
BACKBONE=CODE/'backbones/simplememvla'
for _path in (str(BACKBONE),str(CODE)):
    if _path not in sys.path:sys.path.insert(0,_path)

CONFIGS=REPO/'configs'


def _location(name,default):
    return Path(os.environ.get(name,default)).expanduser().resolve()


CHECKPOINT=_location('LATCH_SIMPLEMEMVLA',REPO/'external/simplememvla')
READER=_location('LATCH_VIDEOJEV',REPO/'external/videojev')
WEIGHTS=_location('LATCH_WEIGHTS',REPO/'weights')
READERS=_location('LATCH_READERS',WEIGHTS/'readers')
DATA=_location('LATCH_DATA',REPO/'data/robomme_lerobot')
WORK=_location('LATCH_WORK',REPO/'runs')
URDF=CONFIGS/'robot/panda_v2.urdf'

# Policy, simulator and reader may live in separate environments.
PY=os.environ.get('LATCH_PYTHON',sys.executable)
SIMPY=os.environ.get('LATCH_SIM_PYTHON',PY)
JEVPY=os.environ.get('LATCH_READER_PYTHON',PY)


def config(name):
    return json.loads((CONFIGS/name).read_text())


def calibration(name):
    return config(f'calibration/{name}.json')


def weight(name):
    path=Path(name)
    return path if path.is_absolute() else WEIGHTS/path
