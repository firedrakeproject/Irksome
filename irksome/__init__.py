from .tableaux.ButcherTableaux import (
    Alexander,
    BackwardEuler,
    GaussLegendre,
    LobattoIIIA,
    LobattoIIIC,
    PareschiRusso,
    QinZhang,
    RadauIIA,
)
from .tableaux.multistep_tableaux import (
    BDF,
    AdamsBashforth,
    AdamsMoulton,
)
from .tableaux.nprk_tableaux import NPRKTableau, IMEXNPRKTableau, IMIMNPRKTableau
from .tableaux.pep_explicit_rk import PEPRK
from .ufl.deriv import Dt, expand_time_derivatives, check_irksome_import_order
from .ufl.lag import lag

check_irksome_import_order()

from .tableaux.dirk_imex_tableaux import DIRK_IMEX
from .tableaux.ars_dirk_imex_tableaux import ARS_DIRK_IMEX
from .tableaux.sspk_tableau import SSPK_DIRK_IMEX, SSPButcherTableau
from .tableaux.multistep_tableaux import MultistepTableau

from .constant import MeshConstant
from .tableaux.wso_dirk_tableaux import WSODIRK
from .scheme import create_time_quadrature
from .scheme import ContinuousPetrovGalerkinScheme, DiscontinuousGalerkinScheme
from .scheme import GalerkinCollocationScheme, DiscontinuousGalerkinCollocationScheme
from .bcs import BoundsConstrainedDirichletBC
from .dirk_stepper import DIRKTimeStepper
from .imex import RadauIIAIMEXMethod, DIRKIMEXMethod
from .stage_derivative import getForm
from .nystrom_dirk_stepper import DIRKNystromTimeStepper, ExplicitNystromTimeStepper
from .nystrom_stepper import (
    StageDerivativeNystromTimeStepper,
    ClassicNystrom4Tableau,
)
from .stage_value import StageValueTimeStepper

from .multistep import MultistepTimeStepper

__all__ = [
    "AdamsBashforth",
    "AdamsMoulton",
    "Alexander",
    "ARS_DIRK_IMEX",
    "BackwardEuler",
    "BDF",
    "create_time_quadrature",
    "DIRK_IMEX",
    "DiscontinuousGalerkinCollocationScheme",
    "Dt",
    "expand_time_derivatives",
    "GalerkinCollocationScheme",
    "GaussLegendre",
    "lag",
    "LobattoIIIA",
    "LobattoIIIC",
    "MeshConstant",
    "MultistepTableau",
    "PareschiRusso",
    "PEPRK",
    "QinZhang",
    "RadauIIA",
    "SSPButcherTableau",
    "SSPK_DIRK_IMEX",
    "WSODIRK",
    "DIRKTimeStepper",
    "BoundsConstrainedDirichletBC",
    "getForm",
    "RadauIIAIMEXMethod",
    "DIRKIMEXMethod",
    "DIRKNystromTimeStepper",
    "ExplicitNystromTimeStepper",
    "StageDerivativeNystromTimeStepper",
    "ClassicNystrom4Tableau",
    "StageValueTimeStepper",
    "ContinuousPetrovGalerkinTimeStepper",
    "DiscontinuousGalerkinTimeStepper",
    "MultistepTimeStepper",
    "NPRKTableau",
    "IMEXNPRKTableau",
    "IMIMNPRKTableau",
]


try:
    import importlib

    importlib.import_module("firedrake")
    from .labeling import TimeQuadratureLabel
    from .discontinuous_galerkin_stepper import DiscontinuousGalerkinTimeStepper
    from .galerkin_stepper import ContinuousPetrovGalerkinTimeStepper
    from .nprk import NonlinearlyPartitionedRKTimeStepper

    from .pc import (
        ClinesBase,
        ClinesLD,
        NystromAuxiliaryOperatorPC,
        RanaBase,
        RanaDU,
        RanaDUScheme,
        RanaLD,
        RanaLDScheme,
        IRKAuxiliaryOperatorPC,
        IRKAuxiliaryOperatorSNES,
        as_butcher_tableau,
    )
    from .stepper import TimeStepper

    __all__ += [
        "TimeQuadratureLabel",
        "NonlinearlyPartitionedRKTimeStepper",
        "DiscontinuousGalerkinScheme",
        "ContinuousPetrovGalerkinScheme",
        "ClinesBase",
        "ClinesLD",
        "NystromAuxiliaryOperatorPC",
        "RanaBase",
        "RanaDU",
        "RanaLD",
        "IRKAuxiliaryOperatorPC",
        "IRKAuxiliaryOperatorSNES",
        "TimeStepper",
        "RanaDUScheme",
        "RanaLDScheme",
        "as_butcher_tableau",
    ]

except ModuleNotFoundError:
    pass
