import contextlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

import exo
from exo.main import exocc

TEST_ROOT = Path(__file__).parent.resolve()


@contextlib.contextmanager
def chdir(new_cwd):
    old_cwd = os.getcwd()
    try:
        os.chdir(new_cwd)
        yield
    finally:
        os.chdir(old_cwd)


def test_build_only_foo(tmp_path):
    with mock.patch.dict(sys.modules):
        exocc("-o", str(tmp_path / "foo"), str(TEST_ROOT / "exocc_test" / "foo.py"))
        with open(tmp_path / "foo" / "foo.h") as header:
            contents = header.read()
            assert "foo" in contents and "bar" not in contents


def test_build_only_bar(tmp_path):
    with mock.patch.dict(sys.modules):
        exocc("-o", str(tmp_path / "bar"), str(TEST_ROOT / "exocc_test" / "bar.py"))
        with open(tmp_path / "bar" / "bar.h") as header:
            contents = header.read()
            assert "bar" in contents and "foo" not in contents


def test_build_both_explicit(tmp_path):
    with mock.patch.dict(sys.modules):
        exocc(
            "-o",
            str(tmp_path / "exocc_test"),
            "--stem",
            "exocc_test",
            "-p",
            str(TEST_ROOT / "exocc_test"),
            str(TEST_ROOT / "exocc_test" / "foo.py"),
            str(TEST_ROOT / "exocc_test" / "bar.py"),
        )
        with open(tmp_path / "exocc_test" / "exocc_test.h") as header:
            contents = header.read()
            assert "foo" in contents and "bar" in contents


def test_build_both_chdir(tmp_path):
    with (
        chdir(TEST_ROOT / "exocc_test"),
        mock.patch.dict(sys.modules),
    ):
        exocc(
            "-o",
            str(tmp_path / "exocc_test"),
            "--stem",
            "exocc_test",
            str(TEST_ROOT / "exocc_test" / "foo.py"),
            str(TEST_ROOT / "exocc_test" / "bar.py"),
        )
        with open(tmp_path / "exocc_test" / "exocc_test.h") as header:
            contents = header.read()
            assert "foo" in contents and "bar" in contents


def test_build_both_needs_pythonpath(tmp_path):
    with (
        pytest.raises(ImportError, match="No module named 'common'"),
        mock.patch.dict(sys.modules),
    ):
        exocc(
            "-o",
            str(tmp_path / "exocc_test"),
            "--stem",
            "exocc_test",
            str(TEST_ROOT / "exocc_test" / "foo.py"),
            str(TEST_ROOT / "exocc_test" / "bar.py"),
        )


def _build_and_run_c(workdir: Path, stem: str, main_c: str):
    (workdir / "main.c").write_text(main_c)
    (workdir / "CMakeLists.txt").write_text(
        textwrap.dedent(
            f"""
            cmake_minimum_required(VERSION 3.21)
            project({stem}_test LANGUAGES C)
            add_executable(main main.c "{stem}.c")
            target_include_directories(main PRIVATE "{workdir.as_posix()}")
            file(GENERATE OUTPUT "$<CONFIG>/artifact_path.txt"
                 CONTENT "$<TARGET_FILE:main>")
            """
        )
    )
    subprocess.run(
        [
            "ctest",
            "-C",
            "Release",
            "--build-and-test",
            str(workdir),
            str(workdir / "build"),
            "--build-generator",
            os.getenv("CMAKE_GENERATOR", default="Ninja"),
        ],
        check=True,
    )
    executable = Path(
        (workdir / "build" / "Release" / "artifact_path.txt").read_text()
    ).resolve(strict=True)
    subprocess.run([executable], check=True)


def test_compile_config_and_run_c(tmp_path):
    src = tmp_path / "tmp.py"
    src.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *

            @config
            class Test:
                a: f32

            @proc
            def foo(x: f32):
                Test.a = 32.0
                x = Test.a

            @proc
            def read_cfg(y: f32):
                y = Test.a
            """
        )
    )

    outdir = tmp_path / "out"
    with mock.patch.dict(sys.modules):
        exocc("-o", str(outdir), str(src))

    h_contents = (outdir / "tmp.h").read_text()
    c_contents = (outdir / "tmp.c").read_text()
    d_contents = (outdir / "tmp.d").read_text()

    assert "typedef struct tmp_Context" in h_contents
    assert "struct Test" in h_contents
    assert "float a;" in h_contents
    assert "ctxt->Test.a = 32.0f;" in c_contents
    assert "*x = ctxt->Test.a;" in c_contents
    assert str(src.resolve()) in d_contents

    _build_and_run_c(
        outdir,
        "tmp",
        textwrap.dedent(
            """
            #include "tmp.h"

            int main(void) {
                tmp_Context ctxt = {0};
                float x = 0.0f;
                float y = 0.0f;
                foo(&ctxt, &x);
                if (ctxt.Test.a != 32.0f || x != 32.0f) {
                    return 1;
                }
                ctxt.Test.a = 12.5f;
                read_cfg(&ctxt, &y);
                if (y != 12.5f) {
                    return 2;
                }
                return 0;
            }
            """
        ),
    )


def test_compile_config_stdlib_colliding_filenames(tmp_path):
    import inspect as stdlib_inspect
    import types as stdlib_types
    import unittest as stdlib_unittest

    fake_test_mod = stdlib_types.ModuleType("test")

    for name in ("test", "types", "inspect", "unittest", "config", "exo"):
        src = tmp_path / f"{name}.py"
        src.write_text(
            textwrap.dedent(
                """
                from __future__ import annotations
                from exo import *

                @config
                class Cfg:
                    a: f32

                @proc
                def set_a(x: f32):
                    Cfg.a = 7.0
                    x = Cfg.a
                """
            )
        )
        outdir = tmp_path / f"{name}_out"
        with mock.patch.dict(sys.modules):
            sys.modules["test"] = fake_test_mod
            sys.modules.pop("config", None)
            exocc("-o", str(outdir), str(src))
            assert sys.modules["test"] is fake_test_mod
            assert sys.modules["types"] is stdlib_types
            assert sys.modules["inspect"] is stdlib_inspect
            assert sys.modules["unittest"] is stdlib_unittest
            assert sys.modules["exo"] is exo
            assert "config" not in sys.modules

        assert f"typedef struct {name}_Context" in (outdir / f"{name}.h").read_text()


def test_compile_imported_config_across_modules(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "shared_cfg.py").write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *

            @config
            class SharedCfg:
                scale: f32
            """
        )
    )
    writer = pkg / "writer.py"
    writer.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *
            from shared_cfg import SharedCfg

            @proc
            def set_scale(s: f32):
                SharedCfg.scale = s
            """
        )
    )
    reader = pkg / "reader.py"
    reader.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *
            from shared_cfg import SharedCfg

            @proc
            def apply_scale(x: f32):
                x = x * SharedCfg.scale
            """
        )
    )

    outdir = tmp_path / "out"
    with mock.patch.dict(sys.modules):
        exocc(
            "-o",
            str(outdir),
            "--stem",
            "scaled",
            "-p",
            str(pkg),
            str(writer),
            str(reader),
        )

    d_contents = (outdir / "scaled.d").read_text()
    assert str((pkg / "shared_cfg.py").resolve()) in d_contents
    assert str(writer.resolve()) in d_contents
    assert str(reader.resolve()) in d_contents

    _build_and_run_c(
        outdir,
        "scaled",
        textwrap.dedent(
            """
            #include "scaled.h"

            int main(void) {
                scaled_Context ctxt = {0};
                float s = 3.5f;
                float x = 4.0f;
                set_scale(&ctxt, &s);
                apply_scale(&ctxt, &x);
                return (ctxt.SharedCfg.scale == 3.5f && x == 14.0f) ? 0 : 1;
            }
            """
        ),
    )


def test_compile_same_stem_multiple_sources_with_configs(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    src_a = dir_a / "kern.py"
    src_a.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *

            @config
            class CfgA:
                a: i32

            @proc
            def proc_a():
                CfgA.a = 10
            """
        )
    )
    src_b = dir_b / "kern.py"
    src_b.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *

            @config
            class CfgB:
                b: i32

            @proc
            def proc_b():
                CfgB.b = 20
            """
        )
    )

    outdir = tmp_path / "out"
    with mock.patch.dict(sys.modules):
        exocc("-o", str(outdir), "--stem", "multi", str(src_a), str(src_b))

    h_contents = (outdir / "multi.h").read_text()
    d_contents = (outdir / "multi.d").read_text()
    assert "struct CfgA" in h_contents and "struct CfgB" in h_contents
    assert "proc_a" in h_contents and "proc_b" in h_contents
    assert str(src_a.resolve()) in d_contents
    assert str(src_b.resolve()) in d_contents


def test_failed_user_code_load_cleans_up_sys_modules(tmp_path):
    bad = tmp_path / "bad_cfg.py"
    bad.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from exo import *

            @config
            class Bad:
                arr: f32[4]
            """
        )
    )

    before_keys = set(sys.modules.keys())
    with pytest.raises(Exception, match="expected one of the following types"):
        exocc("-o", str(tmp_path / "out"), str(bad))
    new_user_mods = [
        k
        for k in (set(sys.modules.keys()) - before_keys)
        if k.startswith("__exo_user_code_")
    ]
    assert new_user_mods == []
