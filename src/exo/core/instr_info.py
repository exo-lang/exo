from dataclasses import dataclass
from typing import Dict, List, Type, Optional
from .prelude import ScalarInfo
from .memory import (
    DRAM,
    MemWin,
    Memory,
    SpecialWindow,
)


@dataclass(slots=True)
class AccessInfo:
    mem: Type[MemWin] = DRAM

    # Set automatically, don't edit.
    const: bool = False
    scalar_info: ScalarInfo = None

    # UNSTABLE: for experiments on figuring out how to model TMA's
    # zero-pad behavior (reading GMEM) and implied predication (writing GMEM)
    # when out-of-bounds coordinates are given.
    allow_out_of_bounds: bool = False


@dataclass(init=False, slots=True)
class InstrInfo:
    # instr_format split by lines; strongly suggest InstrInfo.codegen(...) instead.
    instr_format: Optional[List[str]]

    # Duplicate utils or includes will be removed during codegen,
    # even if the duplicates are from different instructions.
    c_utils: List[str]  # Added into .c files before compiled procs
    c_includes: List[str]  # Included into .c files before utils and procs

    # For each runtime parameter x not of control type,
    # the InstrInfo.instance function must initialize the attributes of
    # access_info[str(x)]: AccessInfo.
    access_info: Dict[str, AccessInfo]

    # For internal use
    _tparam_dict: dict
    _formatted_tparam_kwargs: str
