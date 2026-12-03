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
