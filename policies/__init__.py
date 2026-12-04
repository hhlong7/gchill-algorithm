"""
policy name -> class. runs pass a policy by name, because a simulation runs in its own process
(backend/fresh.py) and builds its policy there
"""

from policies.fifo import Fifo
from policies.gchill import Gchill
from policies.heft import Heft
from policies.multiheft import MultiHeft
from policies.variants import FairDram, NoBytes, NoRank, NoSwitch, OneCore

POLICIES = {
    "fifo": Fifo,
    "heft": Heft,
    "multiheft": MultiHeft,
    "gchill": Gchill,
    "gchill_norank": NoRank,
    "gchill_noswitch": NoSwitch,
    "gchill_nobytes": NoBytes,
    "gchill_onecore": OneCore,
    "gchill_fairdram": FairDram,
}


def make_policy(name):
    return POLICIES[name]()