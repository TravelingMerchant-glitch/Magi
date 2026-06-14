"""
Brain compartment experts — 8 specialized sub-networks + MotorBus fusion.

Adapted from legacy/src_000/magi/human_cognitive_template.py and
src/magi/variants/brain_moe.py.

Each compartment is a distinct nn.Module subclass — NOT an interchangeable FFN.
"""

from magi.model.compartments.base import BaseCompartment, CompartmentOutput
from magi.model.compartments.brainstem import BrainstemExpert
from magi.model.compartments.occipital import OccipitalExpert
from magi.model.compartments.thalamus import ThalamicRelay
from magi.model.compartments.parietal import ParietalExpert
from magi.model.compartments.temporal import TemporalExpert
from magi.model.compartments.limbic import LimbicExpert
from magi.model.compartments.frontal import FrontalRouter
from magi.model.compartments.cerebellar import CerebellarExpert
from magi.model.compartments.motor import MotorSignalBus

__all__ = [
    "BaseCompartment",
    "CompartmentOutput",
    "BrainstemExpert",
    "OccipitalExpert",
    "ThalamicRelay",
    "ParietalExpert",
    "TemporalExpert",
    "LimbicExpert",
    "FrontalRouter",
    "CerebellarExpert",
    "MotorSignalBus",
]
