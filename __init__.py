"""SMO-CGM: Scarlet Macaw Optimizer with Cauchy-Gaussian hybrid Mutation."""
from .smo_cgm import smo_cgm
from .competitors import ALGORITHMS as _COMP, YEARS

ALGORITHMS = {"SMO-CGM": smo_cgm, **_COMP}
YEARS = {"SMO-CGM": "proposed", **YEARS}
