"""Default receptor, cell system and reference ligand per assay.

These are starting picks, chosen so each assay has a well-known, commercially
available system and a full reference agonist. Change them in one place here.
The cAMP workflow (Gs or Gi kit) follows the receptor's coupling.

Potency and efficacy in this bench are FUNCTIONAL: EC50 and Emax relative to
the reference agonist. None of these assays measures binding affinity; that
needs a separate binding experiment.
"""
from __future__ import annotations

TARGETS = {
    "ip1": {
        "receptor": "muscarinic M1 (CHRM1), Gq-coupled",
        "cells": "CHO-K1 stably expressing human M1",
        "reference": "carbachol",
        "why": "Gq receptor -> IP3 -> IP1 accumulates when LiCl blocks its breakdown",
    },
    "camp_gs": {
        "receptor": "beta2-adrenergic (ADRB2), Gs-coupled",
        "cells": "HEK293 (endogenous ADRB2) or a stable ADRB2 line",
        "reference": "isoproterenol",
        "why": "Gs receptor raises cAMP, so the Gs Dynamic kit applies",
    },
    "camp_gi": {
        "receptor": "muscarinic M2 (CHRM2), Gi-coupled",
        "cells": "CHO-K1 stably expressing human M2",
        "reference": "carbachol",
        "why": "Gi receptor lowers forskolin-raised cAMP, so the Gi kit applies",
    },
    "barr": {
        "receptor": "beta2-adrenergic (ADRB2)",
        "cells": "PathHunter eXpress ADRB2 beta-arrestin cells (DiscoverX)",
        "reference": "isoproterenol",
        "why": "same receptor as the Gs cAMP assay, so G protein and arrestin efficacy compare",
    },
    "dye": {
        "receptor": "none",
        "cells": "none",
        "reference": "dye stock",
        "why": "checks volumes, timing and dilution before any biology",
    },
}


def target(assay: str) -> dict:
    return TARGETS[assay]
