"""Testing only: the sync_check trace request (see SyncCheckTraceRequest).

Kept apart from sync_check.py, which compiles camspork's C++ on import: tests
can import this at module level, before the pytest compiler fixture sets up the
camspork JIT directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..core.prelude import Sym


@dataclass(slots=True)
class SyncCheckTraceRequest:
    """Testing only: Procedure.sync_check(_sync_check_trace=...) traces the sync env
    of the probed array elements to a JSONL file (schema: camspork_ref.py).

    probes: (variable name, index) pairs. A variable name is str(Sym), and must
    name exactly one variable of the proc, unless var_cursors maps it to the
    AllocCursor / ArgCursor of the intended variable (e.g. one of several
    unrolled copies of an alloc; the trace still only names it by str(Sym)).

    Output: sync_check sets stmt_srcinfo (camspork stmt_id -> Exo source location).

    Below sync_check, this is distilled into (filename, [(Sym, index)]).
    """

    filename: str
    probes: List[Tuple[str, Tuple[int, ...]]]
    var_cursors: Dict[str, "AllocCursor | ArgCursor"] = field(default_factory=dict)
    stmt_srcinfo: Optional[Callable[[int], str]] = None

    def resolve_syms(self, mem_env) -> Dict[str, Sym]:
        """Probed variable name -> Sym (mem_env: the proc's variables)."""
        probed_names = {name for name, _ in self.probes}
        syms = {}
        for name, cursor in self.var_cursors.items():
            sym = cursor._sym()
            assert (
                str(sym) == name
            ), f"trace var_cursors: {name!r} maps to a cursor of variable {sym}"
            assert (
                sym in mem_env
            ), f"trace var_cursors: {sym} is not a variable of the proc"
            assert name in probed_names, f"trace var_cursors: {name} is not probed"
            syms[name] = sym
        for sym in mem_env:
            name = str(sym)
            if name in probed_names and name not in self.var_cursors:
                assert (
                    name not in syms
                ), f"trace probe name {name} is ambiguous: several declarations in the proc text (e.g. duplicated by unrolling) are named {name}; give its cursor in var_cursors"
                syms[name] = sym
        return syms
