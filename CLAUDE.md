# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

TODO consider moving random factoids into `endgame_exo` documentation.

## Overview

Exo is a domain-specific language for writing high-performance hardware-accelerated code. It uses a scheduling language approach where you write high-level Exo code using the `@proc` decorator and apply scheduling transformations to generate optimized C code.

## Build and Development Commands

### Installation
```bash
python -m pip install -r requirements.txt
python -m build .
pip install dist/*.whl
```

### Compiling Exo Files
```bash
exocc exo_file.py              # Generates exo_file/exo_file.c and .h
exocc -o outdir exo_file.py    # Custom output directory
exocc --stem name exo_file.py  # Custom output file names
```

### Running Tests

The full suite takes a long time, so **never** run it in a way that can lose the results.
Save the whole log to a file plus a junit report, then read the report:
```bash
python3 -m pytest -q -rfE tests/ --junitxml=$OUT/junit.xml > $OUT/pytest_full.log 2>&1
```
* Don't pipe pytest into `tail`/`head`. Failing compiles make the debug log print "Debug output:" lines at exit,
  which can bury pytest's summary line, so the run has to be repeated.
  (The CUDA tests on the Exo-GPU branches printed lots of these; the risk is latent here.)
  Piping into `tail` also hides pytest's exit code.
* `pytest-xdist` is not installed, so don't use `-n`.
* Use `--update-golden` to regenerate goldens, then review the golden diff.

### Derived Window Prototype

On the `akeley98/derived_window` prototype, the window version of `test_merge_writes_different_lhs_arrays_error`
must use pattern `x[i, 1] = y; x[i + 1, 1] += y` (patterns can't name a derived window anymore).

### Formatting (black)

`.pre-commit-config.yaml` runs `black` 25.1.0 through `pre-commit` (system package `/usr/bin/pre-commit`, 2.17.0).
`pre-commit` installs black into its own cached virtualenv under `~/.cache/pre-commit/`; `black` itself is not on `PATH`.
The hook is installed (`.git/hooks/pre-commit`, via `pre-commit install`), so `git commit` runs black on staged Python files.
If black reformats anything, the commit **fails**; re-stage the reformatted files and commit again.
To format before staging (e.g. before regenerating goldens):
```bash
pre-commit run black --files path/to/changed_file.py ...
```
Code inside `# fmt: off` / `# fmt: on` (e.g. long `@proc` bodies) is left alone.
Reformatting can shift source line numbers that appear in goldens,
so the few tests that have this issue disable the auto-formatter.

## Architecture

### Compiler Pipeline
```
Python Source (@proc) → Parser (pyparser) → UAST → Type Checker → LoopIR
    → Scheduling Transformations → Code Generation → C
```

### Source Structure (`src/exo/`)

**Core Components:**
- `core/LoopIR.py`: The intermediate representation (IR) - procedures, statements, expressions, types.
   `ADT` compiles a grammar into a Python module of strongly-typed nodes, which enforce the types of node members.
   `@extclass(LoopIR.typename) def fname...` injects a member function `fname` into the `LoopIR.typename` class.
   NOTE: ADT nodes (and loop modes) support a `node.update(foo=bar)` member function.
   This returns a **copy** of `node` modified so its `foo` attribute has value `bar`.
- `core/memory.py`: Memory abstraction framework (`Memory`, DRAM, `memory_template`)
- `core/instr_class.py`: Instruction template framework with `@instr` decorator
- `core/configs.py`: Configuration objects for parameterizing generated code
- `core/loop_modes.py`: `LoopMode` base class machinery, `loop_mode_dict` registry, seq, par.

**Frontend:**
- `frontend/pyparser.py`: Converts Python `@proc` functions to UAST
- `frontend/typecheck.py`: Type inference and validation, UAST → LoopIR
- `frontend/pattern_match.py`: Pattern matching for cursor navigation
- `frontend/boundscheck.py`: Array bounds checking

**Scheduling System:**
- `rewrite/LoopIR_scheduling.py`: All scheduling primitives (split, tile, parallelize, fuse, reorder, etc.)
- `rewrite/new_eff.py`: Effect-based legality analysis using SMT solver
- `rewrite/range_analysis.py`: Index range analysis for bounds
- `rewrite/LoopIR_unification.py`: Equivalence checking

**Backend:**
- `backend/LoopIR_compiler.py`: C code generation

**Platform Targets:**
- `platforms/x86.py`: AVX2/AVX512 intrinsics
- `platforms/neon.py`: ARM NEON SIMD
- `platforms/rvv.py`: RISC-V Vector Extension
- `platforms/gemmini.py`: Gemmini accelerator

**User API:**
- `API.py`, `API_*.py`: User-facing decorators (`@proc`, `@instr`, `@config`)
- `API_cursors.py`: High-level cursor API for program navigation
- `main.py`: CLI entry point (`exocc`)

### Test Structure (`tests/`)

- `test_schedules.py`: Scheduling operations
- `test_typecheck.py`: Type checking
- `test_codegen.py`: Code generation
- `test_cursors.py`: Cursor navigation
- `test_x86.py`, `test_neon.py`, `test_rvv.py`: Platform-specific tests
- `amx/`: Intel AMX tests
- `golden/`: Expected outputs for golden tests

**Monkeypatching**

David Zhao Akeley:
Tests may use pytest's `monkeypatch` only for process state (`setenv`, `delenv`, `chdir`, `syspath_prepend`).
Never use `monkeypatch.setattr`, `delattr`, or `setitem`/`delitem` on `sys.modules` or module/class dicts,
and never use `unittest.mock.patch` to replace functions.
Tests must exercise the real code paths, so that reading the codebase tells you what the tests actually run.
Existing exception: `tests/test_exocc.py` wraps imports in `mock.patch.dict(sys.modules)`, which only undoes module imports and does not inject fake code.
Future maintainers may change this rule.

### Key Patterns

**Writing a Procedure** (must be in a source file; the parser reads the function's source):
```python
from __future__ import annotations
from exo import *
from exo.stdlib.scheduling import *

@proc
def my_kernel(n: size, A: f32[n], B: f32[n]):
    assert n % 8 == 0
    for i in seq(0, n):
        B[i] = A[i] * 2.0
```

**Scheduling:** scheduling operations are free functions that return a new `Procedure`.
```python
p = my_kernel
p = divide_loop(p, "i", 8, ["io", "ii"], perfect=True)
p = reorder_loops(p, "io ii")  # now ii is the outer loop
```

**Cursor Navigation:**
```python
cursor = p.find_loop("ii")  # or p.find("for ii in _: _")
p = parallelize_loop(p, cursor)
```

## Dependencies

- Python 3.9+
- CMake 3.21+ (for test harness)
- Ninja (default) or Make
- PySMT with Z3 solver (for scheduling legality checks)
