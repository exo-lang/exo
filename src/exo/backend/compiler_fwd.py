from dataclasses import dataclass
from typing import List, Dict, Type, Optional

from ..core.cir import CIR_Wrapper
from ..core.memory import MemWin
from ..core.prelude import Sym
from ..core.LoopIR import LoopIR, T, BaseCompilerDebugLog


@dataclass(slots=True)
class BackendChecks:
    debug_log: BaseCompilerDebugLog
    original: LoopIR.proc
    after_mem_analysis: LoopIR.proc
    analyzed: LoopIR.proc
    mem_env: Dict[Sym, Type[MemWin]]


def dataptr_name(wname):
    """C variable name used to store the separate dataptr of a window

    We prepend the (reserved) exo_data_ prefix, but this is
    complicated by the fact that sometimes C variables are stored in
    structs and we need to avoid modifying the struct name.

    """
    fragments = wname.split(".")
    fragments[-1] = "exo_data_" + fragments[-1]
    return ".".join(fragments)
