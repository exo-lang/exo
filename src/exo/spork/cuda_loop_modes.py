"""GPU loop modes (cuda_tasks, cuda_threads) and internal codegen loop modes.

Importing this module registers these loop mode names in
exo.core.loop_modes.loop_mode_dict.
"""

from typing import Optional, Tuple

from ..core.loop_modes import LoopMode, loop_mode_class
from .coll_algebra import CollUnit, cuda_thread


@loop_mode_class("cuda_tasks", True)
class CudaTasks:
    def validate_loop(self, s) -> bool:
        """Inspect stmt as cuda_tasks loop and give tri-state result.

        Invalid/not a cuda_tasks loop: raise
        cuda_tasks loop whose body is device task: True
        cuda_tasks loop otherwise: False
        """
        if not s.is_loop() or not isinstance(s.loop_mode, CudaTasks):
            raise ValueError(
                f"{s.srcinfo}: Invalid cuda_tasks loop, not a cuda_tasks loop"
            )
        n_stmts = len(s.body)

        assert n_stmts > 0

        child = s.body[0]
        if child.is_loop() and isinstance(child.loop_mode, CudaTasks):
            if n_stmts > 1:
                raise ValueError(
                    f"{child.srcinfo}: Invalid cuda_tasks loop, unexpected stmt after"
                )
            return False

        return True


cuda_tasks = CudaTasks()


@loop_mode_class("cuda_threads", True)
class CudaThreads(LoopMode):
    unit: CollUnit = cuda_thread

    def __post_init__(self, unit=cuda_thread):
        assert isinstance(self.unit, CollUnit)


cuda_threads = CudaThreads()


@loop_mode_class("_codegen_par", True)
class _CodegenPar:
    """Internal use loop mode for use in code generation of parallel loops"""

    # C expr giving iterator value, plus optional comment.
    c_index: str
    comment: Optional[str]

    # Test static_bounds[0] <= iter && iter < static_bounds[1]
    # Omit test if a None bound is given.
    static_bounds: Optional[Tuple[int, int]]

    domain: Tuple[int]

    # Arguments for camspork ThreadsFor
    # am_dim_idx=None when the ThreadsFor should be omitted
    # due to no actual change to the CollTiling.
    am_dim_idx: Optional[int]
    am_offset: int
    am_box: int

    def __post_init__(self):
        # Compiled C string giving index of parallel loop "iteration"
        assert isinstance(self.c_index, str)

        # Pair of optional ints, giving [lo, hi) for c_index to test against.
        # None means no test needed.
        # This is intentionally separate from the lo, hi of the loop itself
        # since this may be used for underhanded purposes in codegen.
        lo, hi = self.static_bounds
        assert lo is None or isinstance(lo, int)
        assert hi is None or isinstance(hi, int)


@loop_mode_class("_codegen_named_warps", True)
class _CodegenNamedWarps:
    """Internal use loop mode: subtree executed only by warps named warp_name.

    The CUDA backend needs no thread index test (the deviceMainLoop is
    unswitched per warp name, and the subtree is removed for other names),
    but sync_check needs the am_* values since it doesn't do that unswitching.
    """

    warp_name: str

    domain: Tuple[int]

    # Arguments for camspork ThreadsFor (see _CodegenPar)
    am_dim_idx: Optional[int]
    am_offset: int
    am_box: int

    def __post_init__(self):
        assert isinstance(self.warp_name, str)
