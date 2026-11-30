"""install.sh on a Mac, and a plain ``cargo build`` there (report of 2026-11-16: an Apple Silicon Mac,
macOS 15, a pack copied to it by AirDrop).

The install ran to step 3 and then failed, and two more faults showed after it:

* ``cargo build --bin ...`` builds the crate's cdylib, the Python extension, as well. On macOS that link
  needs ``-undefined dynamic_lookup``, which maturin passes and plain cargo does not, so step 4 stopped
  with "symbol(s) not found for architecture arm64". ``build.rs`` now asks PyO3 for the flag, for the
  cdylib and on macOS only.
* install.sh copied the new binaries into the pack's Linux files, which carried the quarantine mark of an
  AirDrop transfer; the mark stayed and macOS killed the binaries (exit 137). They are now placed as new
  files, and each one is run before the script reports it.
* ``--no-rust`` reported the pack's Linux binaries "OK" on the Mac.
* the linker check found ``/usr/bin/cc``, which is a stub on a Mac without the Command Line Tools.

install.sh and SETUP.md are not in the public tree, so their tests skip there; the build-script test runs
in both. The scenario tests run the real script against a folder of stand-in tools (``uname`` answering
for a Mac, ``pip`` and ``python`` doing nothing), so they need no Mac. The two tests that do need one, or
need Linux, say so.

**No test here may reach the real conda, pip, python, cargo or curl.** install.sh is an installer: its first
step is ``conda create -n NAME -y``, which deletes an environment of that name if there is one. On
2026-11-16 an earlier form of this file sourced a copy of install.sh that had no functions-only mode, with
the developer's own PATH, and the installer ran: it deleted and recreated a working conda environment
six times. Every run of the script below therefore gets a PATH that starts with stand-ins for those tools
and a HOME of its own, and a script is sourced only after its text has been checked for the functions-only
guard (``test_the_harness_cannot_reach_the_real_tools`` and
``test_a_script_without_the_functions_only_mode_is_never_sourced``).
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

held = pytest.mark.skipif(not (REPO / "install.sh").exists() or BASH is None,
                          reason="install.sh is not in the public tree (or there is no bash)")

# The first 20 bytes of a compiled file, by the system it was built for.
HEADERS = {
    "Linux x86_64": b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8 + b"\x03\x00\x3e\x00",
    "Linux aarch64": b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8 + b"\x03\x00\xb7\x00",
    "Linux (another CPU)": b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 8 + b"\x02\x00\xf3\x00",     # RISC-V
    "macOS arm64": b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01" + b"\x00" * 12,
    "macOS x86_64": b"\xcf\xfa\xed\xfe\x07\x00\x00\x01" + b"\x03" + b"\x00" * 11,
    "macOS universal": b"\xca\xfe\xba\xbe\x00\x00\x00\x02" + b"\x01\x00\x00\x07" + b"\x00" * 8,
    "unknown": b"#!/bin/sh\necho hello\n",
}


def _read(rel):
    return (REPO / rel).read_text()


def _code(text):
    """A script's lines without its comment lines."""
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))


# ── the build script (both trees) ────────────────────────────────────────────────────────────────

def test_the_build_script_asks_pyo3_for_the_macos_link_flags():
    """PyO3's helper emits ``cargo:rustc-cdylib-link-arg`` on macOS and nothing elsewhere; the
    build-dependency is pyo3's own companion crate at pyo3's version, so the lock holds one copy."""
    build = _read("build.rs")
    assert "pyo3_build_config::add_extension_module_link_args()" in _code(build.replace("//", "#"))
    assert "cargo:rerun-if-changed=build.rs" in build
    cargo = _read("Cargo.toml")
    pyo3 = re.search(r'^pyo3 = \{ version = "([^"]+)"', cargo, re.M).group(1)
    section = cargo.split("[build-dependencies]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'^pyo3-build-config = "%s"$' % re.escape(pyo3), section, re.M), section
    assert 'crate-type = ["cdylib", "rlib"]' in cargo            # the reason a plain build links the extension
    lock = REPO / "Cargo.lock"
    if lock.exists():
        text = lock.read_text()
        root = text.split('name = "piaso-rust"', 1)[1].split("[[package]]", 1)[0]
        assert '"pyo3-build-config"' in root, "Cargo.lock does not record the build-dependency (--locked fails)"
        assert text.count('name = "pyo3-build-config"') == 1


@pytest.mark.skipif(not (REPO / "publish.sh").exists(), reason="publish.sh is not in the public tree")
def test_the_public_tree_gets_the_build_script_with_cargo_toml():
    include = _read("publish.sh").split("INCLUDE_PATHS=(", 1)[1].split("\n)\n", 1)[0]
    assert re.search(r"^\s*build\.rs\s*$", include, re.M)


# ── install.sh's functions ───────────────────────────────────────────────────────────────────────

GUARD = 'if [ "${PIASO_INSTALL_FUNCTIONS_ONLY:-}" = "1" ]; then\n    return 0 2>/dev/null || exit 0\nfi\n'

# Tools with effects outside the test's folder. Each stand-in does nothing and succeeds unless a test says otherwise.
STAND_INS = {
    "conda": "exit 0", "mamba": "exit 0", "pip": "exit 0", "pip3": "exit 0", "maturin": "exit 0",
    # The script installs with `python -m pip`. The stand-in hands that call to the `pip` stand-in beside it,
    # so a test's ``pip=`` body still stands for the script's package step.
    "python": ('case "$1" in --version) echo "Python 3.10.14";; '
               '-m) if [ "$2" = "pip" ]; then shift 2; exec "$(dirname "$0")/pip" "$@"; fi;; esac'),
    "python3": "exit 0",
    "rustc": 'case "$1" in -vV) echo "host: aarch64-apple-darwin";; *) echo "rustc 1.100.0";; esac',
    "cargo": 'echo "cargo 1.100.0"', "rustup": "exit 0", "curl": "exit 97", "wget": "exit 97",
    "xcode-select": "echo /Library/Developer/CommandLineTools", "cc": 'echo "Apple clang version 17.0.0"',
    "xattr": "exit 0", "sudo": "exit 96",
}


def _stand_ins(box, **tools):
    """A folder of stand-in tools; a tool given as None is left to the system (``uname`` in the function tests)."""
    box.mkdir(parents=True, exist_ok=True)
    for name, body in {**STAND_INS, **tools}.items():
        if body is None:
            continue
        f = box / name
        f.write_text("#!/bin/sh\n" + body + "\n")
        f.chmod(0o755)
    return box


def _safe_env(box, home):
    home.mkdir(parents=True, exist_ok=True)
    return {"PATH": f"{box}:/usr/bin:/bin", "HOME": str(home), "LC_ALL": "C"}


def _functions(script, cwd):
    """Run bash code after loading install.sh's functions alone. The script sets -e, so a function that
    fails ends the shell: its status is asked for inside an ``if``, as install.sh itself does.

    Sourcing a script runs it. A copy without the functions-only guard would run the whole installer, so
    its text is checked first, and the shell gets the stand-in tools and its own HOME whatever the text says."""
    cwd = Path(cwd)
    text = (cwd / "install.sh").read_text()
    assert GUARD in text, "this install.sh has no functions-only mode: sourcing it would run the installer"
    assert text.index(GUARD) < text.index("conda create"), "the guard must come before the installer's first step"
    env = _safe_env(_stand_ins(cwd.parent / "stand_ins_for_functions"), cwd.parent / "home_for_functions")
    return subprocess.run([BASH, "-c", "PIASO_INSTALL_FUNCTIONS_ONLY=1 source ./install.sh\n" + script],
                          cwd=cwd, capture_output=True, text=True, timeout=120, env=env)


def _workdir(tmp_path):
    d = tmp_path / "pack"
    (d / "bin").mkdir(parents=True)
    shutil.copy(REPO / "install.sh", d / "install.sh")
    return d


def _host():
    return ("macOS " if sys.platform == "darwin" else "Linux ") + {
        "arm64": "arm64" if sys.platform == "darwin" else "aarch64", "aarch64": "aarch64",
        "x86_64": "x86_64", "amd64": "x86_64", "AMD64": "x86_64"}.get(os.uname().machine, os.uname().machine)


@held
def test_loading_the_functions_does_nothing_else(tmp_path):
    d = _workdir(tmp_path)
    r = _functions("echo loaded", d)
    assert r.returncode == 0 and r.stdout == "loaded\n", r.stdout + r.stderr
    assert sorted(p.name for p in d.iterdir()) == ["bin", "install.sh"]


@held
def test_the_harness_cannot_reach_the_real_tools(tmp_path):
    """Whatever install.sh calls from a test resolves to a stand-in, in the function tests and in the scenarios."""
    d = _workdir(tmp_path)
    tools = "conda pip python python3 cargo rustc curl maturin"
    r = _functions(f"for t in {tools}; do command -v $t; done; echo $HOME", d)
    lines = r.stdout.split()
    box, home = str(tmp_path / "stand_ins_for_functions"), str(tmp_path / "home_for_functions")
    assert lines[:-1] == [f"{box}/{t}" for t in tools.split()] and lines[-1] == home, r.stdout + r.stderr
    d2, run = _toolbox(tmp_path / "scenario", pip='for t in conda pip python cargo curl; do command -v $t; done; '
                                                 'echo $HOME; exit 42')
    r = run("--no-env")
    assert r.returncode == 42, r.stdout + r.stderr
    got = [l for l in r.stdout.splitlines() if l.startswith(str(tmp_path))]
    assert got[:5] == [str(tmp_path / "scenario" / "toolbox" / t) for t in "conda pip python cargo curl".split()]
    assert got[5] == str(tmp_path / "scenario" / "home")


@held
def test_a_script_without_the_functions_only_mode_is_never_sourced(tmp_path):
    """The mistake of 2026-11-16: the same tests, pointed at an install.sh from before the guard, ran it."""
    d = _workdir(tmp_path)
    (d / "install.sh").write_text("#!/bin/bash\ntouch it_ran\nconda create -n piaso_atac python=3.10 -y\n")
    with pytest.raises(AssertionError, match="no functions-only mode"):
        _functions("echo loaded", d)
    assert not (d / "it_ran").exists()
    late = _read("install.sh").replace(GUARD, "") + "\n" + GUARD          # a guard after the installer's steps
    (d / "install.sh").write_text(late)
    with pytest.raises(AssertionError, match="before the installer's first step"):
        _functions("echo loaded", d)


@held
def test_the_system_of_a_binary_is_read_from_its_first_bytes(tmp_path):
    d = _workdir(tmp_path)
    for i, (kind, header) in enumerate(HEADERS.items()):
        (d / f"f{i}").write_bytes(header + b"\x00" * 64)
    (d / "empty").write_bytes(b"")
    calls = "\n".join(f'echo "{kind}|$(binary_kind f{i})"' for i, kind in enumerate(HEADERS))
    r = _functions(calls + '\necho "unknown|$(binary_kind empty)"\necho "unknown|$(binary_kind no_such_file)"'
                   '\necho "host|$(host_kind)"', d)
    assert r.returncode == 0, r.stderr
    lines = [l.split("|") for l in r.stdout.splitlines()]
    assert len(lines) == len(HEADERS) + 3
    for want, got in lines[:-1]:
        assert got == want
    assert lines[-1][1] == _host()
    # and a real one: the Python running this test was built for this system
    shutil.copy(os.path.realpath(sys.executable), d / "python_here")
    r = _functions('binary_kind python_here', d)
    assert r.stdout.strip().split(" ")[0] == _host().split(" ")[0], r.stdout


@held
def test_a_binary_of_another_system_is_refused_without_being_started(tmp_path):
    d = _workdir(tmp_path)
    foreign = "macOS arm64" if sys.platform != "darwin" else "Linux x86_64"
    f = d / "bin" / "tool"
    f.write_bytes(HEADERS[foreign] + b"\x00" * 64)
    f.chmod(0o644)                    # not executable: an attempt to start it would be "Permission denied"
    for how in ("prebuilt", "built"):
        r = _functions(f'if check_binary tool {how}; then echo rc=0; else echo rc=1; fi', d)
        assert "rc=1" in r.stdout
        assert f"bin/tool is a {foreign} build, and this machine is {_host()}: it cannot run here." in r.stderr
        assert "exit status" not in r.stderr and "Permission denied" not in r.stderr
        assert ("Re-run without --no-rust" in r.stderr) == (how == "prebuilt")


@held
def test_a_binary_is_run_before_it_is_called_ok(tmp_path):
    d = _workdir(tmp_path)
    good, bad = d / "bin" / "good", d / "bin" / "bad"
    good.write_text('#!/bin/sh\n[ "$1" = "--version" ] && echo "good 1.2.8"\n')
    bad.write_text('#!/bin/sh\necho "bad: version GLIBC_2.99 not found" >&2\nexit 3\n')
    good.chmod(0o755); bad.chmod(0o755)
    r = _functions('if check_binary good built; then echo rc=0; else echo rc=1; fi', d)
    assert "rc=0" in r.stdout and "bin/good: OK (good 1.2.8, unknown)" in r.stdout
    r = _functions('if check_binary bad prebuilt; then echo rc=0; else echo rc=1; fi', d)
    assert "rc=1" in r.stdout and "OK" not in r.stdout
    assert "bin/bad (unknown) does not run on this machine" in r.stderr and "exit status 3" in r.stderr
    assert "GLIBC_2.99 not found" in r.stderr and "Re-run without --no-rust" in r.stderr
    r = _functions('if check_binary bad built; then echo rc=0; else echo rc=1; fi', d)
    assert "rc=1" in r.stdout and "cargo build --release --locked --features internal --bin bad" in r.stderr
    r = _functions('if check_binary absent built; then echo rc=0; else echo rc=1; fi', d)
    assert "rc=1" in r.stdout and "does not run" in r.stderr


@held
def test_a_binary_goes_into_bin_as_a_new_file(tmp_path):
    """Not written into the file that is there: that file keeps its marks (the quarantine of a Mac) and,
    while it runs, cannot be written at all on Linux."""
    d = _workdir(tmp_path)
    old = d / "bin" / "tool"
    old.write_text("old build\n")
    old.chmod(0o644)
    os.link(old, d / "bin" / "tool.kept")                      # a second name for the old file
    inode = old.stat().st_ino
    (d / "new_build").write_text("new build\n")
    r = _functions("place_binary new_build tool", d)
    assert r.returncode == 0, r.stderr
    assert old.read_text() == "new build\n" and old.stat().st_ino != inode
    assert (d / "bin" / "tool.kept").read_text() == "old build\n"       # the old file was not written
    assert stat.S_IMODE(old.stat().st_mode) == 0o755                   # as the pack's file was, whatever the umask
    assert sorted(p.name for p in (d / "bin").iterdir()) == ["tool", "tool.kept"]
    shutil.rmtree(d / "bin")                                            # a clone has no bin/
    r = _functions("place_binary new_build tool", d)
    assert r.returncode == 0 and (d / "bin" / "tool").read_text() == "new build\n", r.stderr


@held
@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("sleep") is None,
                    reason="Linux: a running binary cannot be written (ETXTBSY)")
def test_a_running_binary_can_be_replaced(tmp_path):
    d = _workdir(tmp_path)
    shutil.copy(shutil.which("sleep"), d / "bin" / "tool")
    proc = subprocess.Popen([str(d / "bin" / "tool"), "60"])
    try:
        time.sleep(0.2)
        with pytest.raises(OSError):                                    # what `cp` into the file meets
            open(d / "bin" / "tool", "wb")
        (d / "new_build").write_text("#!/bin/sh\necho new\n")
        r = _functions("place_binary new_build tool", d)
        assert r.returncode == 0, r.stderr
        assert (d / "bin" / "tool").read_text() == "#!/bin/sh\necho new\n"
        assert proc.poll() is None                                      # the old one still runs
    finally:
        proc.kill(); proc.wait()


@held
@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("xattr") is None, reason="needs a Mac")
def test_the_new_file_has_no_quarantine_mark(tmp_path):
    d = _workdir(tmp_path)
    old = d / "bin" / "tool"
    old.write_text("old build\n")
    subprocess.run(["xattr", "-w", "com.apple.quarantine", "0081;00000000;AirDrop;", str(old)], check=True)
    (d / "new_build").write_text("#!/bin/sh\necho new\n")
    r = _functions("place_binary new_build tool", d)
    assert r.returncode == 0, r.stderr
    marks = subprocess.run(["xattr", str(old)], capture_output=True, text=True).stdout
    assert "com.apple.quarantine" not in marks


# ── the script itself ────────────────────────────────────────────────────────────────────────────

@held
def test_the_script_needs_nothing_newer_than_the_macs_bash():
    """/bin/bash on macOS is 3.2: no associative arrays, mapfile, case conversion, |& or &>>."""
    r = subprocess.run([BASH, "-n", str(REPO / "install.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    code = _code(_read("install.sh"))
    newer = re.findall(r"declare -A|local -A|\bmapfile\b|\breadarray\b|\bcoproc\b|\|&|&>>"
                       r"|\$\{[A-Za-z_][A-Za-z0-9_]*(?:\^\^?|,,?|@[A-Za-z])\}|\$\{[A-Za-z_][A-Za-z0-9_]*: ?-[0-9]", code)
    assert not newer, newer
    assert _read("install.sh").startswith("#!/bin/bash\n")


@held
def test_help_lists_every_option(tmp_path):
    text = _read("install.sh")
    parsed = set(re.findall(r"^\s+(--[a-z-]+)\)$", text, re.M))
    assert parsed == {"--no-env", "--no-rust", "--env-name", "--replace-env", "--python", "--help"}
    d, run = _toolbox(tmp_path, conda="echo conda-must-not-run; exit 95", pip="echo pip-must-not-run; exit 95")
    r = run("--help")
    assert "must-not-run" not in r.stdout + r.stderr
    assert r.returncode == 0
    shown = r.stdout.splitlines()
    assert shown[0] == "# PIASO ATAC Installation Script" and shown[-1].startswith("#   --help")
    assert {m for l in shown for m in re.findall(r"^#   (--[a-z-]+)", l)} == parsed


@held
def test_binaries_are_never_copied_into_the_file_that_is_there():
    code = _code(_read("install.sh"))
    assert not re.search(r"^\s*cp [^\n]*\bbin/\s*$", code, re.M), "cp ... bin/ writes into the old file"
    assert 'place_binary "$_TARGET_DIR/release/$_b" "$_b"' in code
    assert code.count("check_binary \"$_b\"") == 2                      # the prebuilt ones and the built ones
    setup = _read("SETUP.md")
    manual = setup.split("**Manual build**", 1)[1].split("```", 2)[1]
    assert manual.index("rm -f bin/piaso-atac bin/cytome-import-fragments") < manual.index("cp target/release/")


def _toolbox(tmp_path, system="Darwin", machine="arm64", **tools):
    """A copy of the script beside an empty pack, and a runner whose PATH starts with the stand-in tools
    (``uname`` answering for the given system). A tool is given as the body of a shell script."""
    uname = f'case "$1" in -s) echo {system};; -m) echo {machine};; *) echo {system};; esac'
    box = _stand_ins(tmp_path / "toolbox", **{"uname": uname, **tools})
    d = _workdir(tmp_path)
    for pkg in ("external/COSG", "external/cytome"):
        (d / pkg).mkdir(parents=True)
        (d / pkg / "pyproject.toml").write_text("[project]\nname='x'\n")
    env = _safe_env(box, tmp_path / "home")

    def run(*args):
        return subprocess.run([BASH, str(d / "install.sh"), *args], capture_output=True, text=True,
                              env=env, timeout=120)
    return d, run


@held
def test_a_mac_without_the_command_line_tools_is_told_so_before_cargo_runs(tmp_path):
    d, run = _toolbox(tmp_path, **{"xcode-select": "echo 'xcode-select: error: unable to get active developer "
                                                   "directory' >&2; exit 2",
                                   "pip": "echo pip-must-not-run; exit 98"})
    r = run("--no-env")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "the Xcode Command Line Tools are not installed" in r.stdout and "xcode-select --install" in r.stdout
    assert "Linker:" not in r.stdout and "[3/6]" not in r.stdout and "pip-must-not-run" not in r.stdout


@held
def test_a_mac_whose_compiler_does_not_run_is_told_so(tmp_path):
    d, run = _toolbox(tmp_path, cc="echo 'You have not agreed to the Xcode license agreements.' >&2; exit 69",
                      pip="echo pip-must-not-run; exit 98")
    r = run("--no-env")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "the C compiler is installed but does not run" in r.stdout
    assert "You have not agreed to the Xcode license" in r.stdout and "xcodebuild -license" in r.stdout
    assert "[3/6]" not in r.stdout


@held
def test_a_mac_with_its_tools_goes_on_and_linux_is_not_asked_for_them(tmp_path):
    d, run = _toolbox(tmp_path, pip="echo reached-step-3; exit 42")
    r = run("--no-env")
    assert r.returncode == 42 and "Linker: cc" in r.stdout and "reached-step-3" in r.stdout, r.stdout + r.stderr
    d2, run2 = _toolbox(tmp_path / "linux", system="Linux", machine="x86_64",
                        **{"xcode-select": "echo xcode-select-must-not-run; exit 96",
                           "pip": "echo reached-step-3; exit 42",
                           "rustc": 'case "$1" in -vV) echo "host: x86_64-unknown-linux-gnu";; *) echo rustc;; esac'})
    r = run2("--no-env")
    assert r.returncode == 42 and "xcode-select-must-not-run" not in r.stdout + r.stderr, r.stdout + r.stderr


@held
def test_no_rust_on_a_mac_refuses_the_packs_linux_binaries(tmp_path):
    """The reported case: ``install.sh --no-rust`` on a Mac printed "OK" for two Linux x86_64 files."""
    d, run = _toolbox(tmp_path)
    for name in ("piaso-atac", "cytome-import-fragments"):
        (d / "bin" / name).write_bytes(HEADERS["Linux x86_64"] + b"\x00" * 64)
    r = run("--no-env", "--no-rust")
    assert r.returncode == 1, r.stdout + r.stderr
    assert ("bin/cytome-import-fragments is a Linux x86_64 build, and this machine is macOS arm64: "
            "it cannot run here.") in r.stderr
    assert "Re-run without --no-rust" in r.stderr
    assert ": OK" not in r.stdout and "[5/6]" not in r.stdout and "Installation complete" not in r.stdout


@held
def test_no_rust_accepts_binaries_that_run_here_and_still_only_warns_when_there_are_none(tmp_path):
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64")
    for name in ("piaso-atac", "cytome-import-fragments"):
        f = d / "bin" / name
        f.write_text(f'#!/bin/sh\necho "{name} 1.2.8"\n')
        f.chmod(0o644)                                             # the script makes them executable
    r = run("--no-env", "--no-rust")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "bin/piaso-atac: OK (piaso-atac 1.2.8, unknown)" in r.stdout and "Installation complete" in r.stdout
    shutil.rmtree(d / "bin")
    r = run("--no-env", "--no-rust")
    assert r.returncode == 0 and "WARNING: Prebuilt binaries not found in bin/" in r.stdout


@held
def test_conda_refusing_names_both_ways_out_and_nothing_is_accepted_for_the_user(tmp_path):
    d, run = _toolbox(tmp_path, conda='if [ "$1 $2" = "env list" ]; then exit 0; fi\n'       # the list still works
                                      "echo 'CondaToSNonInteractiveError: Terms of Service have not been "
                                      "accepted for the following channels.' >&2; exit 1",
                      pip="echo pip-must-not-run; exit 98")
    r = run("--env-name", "tryout", "--python", "3.12")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "conda did not create the environment" in r.stdout
    assert "conda create -n tryout -c conda-forge --override-channels python=3.12 -y" in r.stdout
    assert "./install.sh --no-env --env-name tryout" in r.stdout
    assert "[2/6]" not in r.stdout and "pip-must-not-run" not in r.stdout
    assert "tos accept" not in _code(_read("install.sh"))


@held
def test_the_python_of_the_environment_is_one_the_wheels_are_tested_on(tmp_path):
    d, run = _toolbox(tmp_path, conda='if [ "$1 $2" = "env list" ]; then exit 0; fi\necho "conda $*"; exit 1')
    r = run("--python", "3.9")
    assert r.returncode == 1 and "Unsupported --python '3.9'" in r.stdout and "Installation" not in r.stdout
    r = run()
    assert "conda create -n piaso_atac python=3.10 -y" in r.stdout                  # the default, as before
    r = run("--python", "3.12")
    assert "conda create -n piaso_atac python=3.12 -y" in r.stdout
    import yaml
    wf = REPO / ".github/workflows/publish.yml"
    if wf.exists():
        tested = yaml.safe_load(wf.read_text())["jobs"]["build-wheels"]["strategy"]["matrix"]["python-version"]
        assert tested == ["3.10", "3.11", "3.12"]


# What `conda env list` prints, with an environment named piaso_atac.
ENV_LIST = ("# conda environments:\\n#\\nbase                     /opt/miniconda3\\n"
            "piaso_atac            *  /opt/miniconda3/envs/piaso_atac\\nother_env                /opt/miniconda3/envs/other_env\\n")


def _conda_with_environments(log):
    """A stand-in conda that lists the environments above and writes every other call to a file."""
    return (f'if [ "$1 $2" = "env list" ]; then printf "{ENV_LIST}"; exit 0; fi\n'
            f'echo "conda $*" >> {log}\nif [ "$1" = "create" ]; then exit 3; fi')


@held
def test_an_environment_that_exists_is_not_replaced_without_being_asked(tmp_path):
    """``conda create -n NAME -y`` deletes an environment of that name first. On 2026-11-16 that deleted a
    working environment six times within four minutes, through a test that ran this script by mistake."""
    log = tmp_path / "conda_calls.txt"
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64", conda=_conda_with_environments(log),
                      pip="echo pip-must-not-run; exit 98")
    r = run()                                                      # the default name, which exists
    assert r.returncode == 1, r.stdout + r.stderr
    assert "A conda environment named 'piaso_atac' exists." in r.stdout and "Nothing was changed." in r.stdout
    assert "./install.sh --env-name piaso_atac --replace-env" in r.stdout
    assert "conda activate piaso_atac && ./install.sh --no-env --env-name piaso_atac" in r.stdout
    assert not log.exists(), log.read_text()                       # conda was asked for its list and nothing else
    assert "[2/6]" not in r.stdout and "pip-must-not-run" not in r.stdout
    r = run("--env-name", "other_env")
    assert r.returncode == 1 and not log.exists()
    r = run("--replace-env")                                       # asked for: the script goes on to conda create
    assert "conda create -n piaso_atac python=3.10 -y" in log.read_text()
    log.unlink()
    r = run("--env-name", "piaso_new")                             # a name that is free
    assert "conda create -n piaso_new python=3.10 -y" in log.read_text()
    log.unlink()
    r = run("--env-name", "piaso")                                 # part of a name is not the name
    assert "conda create -n piaso python=3.10 -y" in log.read_text()


@held
def test_no_env_does_not_ask_conda_about_environments(tmp_path):
    log = tmp_path / "conda_calls.txt"
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64",
                      conda=f'echo "conda $*" >> {log}; exit 0', pip="echo reached-step-3; exit 42")
    r = run("--no-env")
    assert r.returncode == 42 and "reached-step-3" in r.stdout and not log.exists(), r.stdout + r.stderr


def _python_logging_its_pip(log, extra=""):
    """A stand-in python that writes what its own pip is asked for to a file (``python -m pip ...``)."""
    return ('case "$1" in --version) echo "Python 3.10.14";; ' + extra +
            f'-m) if [ "$2" = "pip" ]; then shift 2; echo "$*" >> {log}; fi;; esac')


@held
def test_packages_go_in_with_the_pythons_own_pip_and_a_bare_pip_is_never_called(tmp_path):
    """A bare ``pip`` is whichever ``pip`` comes first on PATH. On a cluster (2026-11-21) a loaded Python
    module stood before the conda environment on PATH and had a ``pip`` but no ``python``: ``python`` was the
    new environment's, ``pip`` the module's. PIASO, cytome and COSG went into the module's Python, nothing into
    the environment, and the script stopped at ``python -m ipykernel``, one line after ``pip install
    ipykernel``, with "No module named ipykernel"."""
    log = tmp_path / "pip_calls.txt"
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64", python=_python_logging_its_pip(log),
                      pip="echo bare-pip-must-not-run; exit 97")
    r = run("--no-env", "--no-rust")
    assert "bare-pip-must-not-run" not in r.stdout + r.stderr, r.stdout + r.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == "install maturin -q", calls
    assert "install -e external/cytome -e external/COSG -e .[atac] -q" in calls, calls
    assert "install ipykernel -q" in calls and "install snakemake>=7.25,<8 -q" in calls, calls
    assert len(calls) == 4, calls                                   # every package step, and no other pip call
    code = _code(_read("install.sh"))
    bare = [l for l in code.splitlines() if re.search(r"(^|[;&|]\s*|\s)pip3?\s+(install|uninstall|download)\b", l)
            and "python -m pip" not in l and not l.lstrip().startswith(("echo", "print("))]
    assert not bare, bare                                           # no line of the script calls a bare pip


@held
def test_a_bare_pip_of_another_python_is_named(tmp_path):
    """The note that tells the user which pip NOT to use by hand in that shell."""
    log = tmp_path / "pip_calls.txt"
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64", python=_python_logging_its_pip(log), pip=None)
    other = tmp_path / "module_python" / "bin"
    other.mkdir(parents=True)
    (other / "pip").write_text("#!/bin/sh\necho bare-pip-must-not-run\nexit 97\n")
    (other / "pip").chmod(0o755)
    box = tmp_path / "toolbox"
    (box / "pip").unlink(missing_ok=True)
    env = {"PATH": f"{other}:{box}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "LC_ALL": "C"}
    assert not (other / "python").exists()                          # as on the cluster: a pip, and no python
    r = subprocess.run([BASH, str(d / "install.sh"), "--no-env", "--no-rust"], capture_output=True, text=True, env=env, timeout=120)
    assert f"`pip` on PATH is {other / 'pip'}, which is not this Python's" in r.stdout, r.stdout + r.stderr
    assert "bare-pip-must-not-run" not in r.stdout + r.stderr and len(log.read_text().splitlines()) == 4


@held
def test_a_python_without_pip_stops_before_anything_is_installed(tmp_path):
    log = tmp_path / "pip_calls.txt"
    no_pip = '-c) case "$2" in "import pip") exit 1;; esac;; '
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64", python=_python_logging_its_pip(log, no_pip))
    r = run("--no-env")
    assert r.returncode == 1 and "has no pip. No package was installed." in r.stdout, r.stdout + r.stderr
    assert not log.exists() and "Installing PIASO" not in r.stdout


@held
def test_a_python_that_is_not_the_new_environments_stops_before_anything_is_installed(tmp_path):
    """``conda activate`` puts the environment where the previous one stood on PATH. A Python that came onto
    PATH later is still found first, and the packages would go into it."""
    log = tmp_path / "pip_calls.txt"
    env_dir, other = tmp_path / "envs" / "piaso_atac", tmp_path / "module_python"
    env_dir.mkdir(parents=True)
    other.mkdir()
    # `conda shell.bash hook` prints a function whose `activate` sets CONDA_PREFIX, as the real hook's does
    conda = ('if [ "$1 $2" = "shell.bash hook" ]; then\n'
             f"  echo 'conda() {{ if [ \"$1\" = activate ]; then export CONDA_PREFIX={env_dir}; fi; }}'\nfi\nexit 0")
    for prefix, stops in ((other, True), (env_dir, False)):
        if log.exists():
            log.unlink()
        says = f'-c) case "$2" in *sys.prefix*) echo {prefix};; esac;; '
        d, run = _toolbox(tmp_path / ("stops" if stops else "goes_on"), system="Linux", machine="x86_64", conda=conda,
                          python=_python_logging_its_pip(log, says))
        r = run("--no-rust")
        if stops:
            assert r.returncode == 1 and "is not the new environment's" in r.stdout, r.stdout + r.stderr
            assert "./install.sh --no-env --env-name piaso_atac" in r.stdout and 'export PATH="$CONDA_PREFIX/bin:$PATH"' in r.stdout
            assert not log.exists() and "[2/6]" not in r.stdout
        else:
            assert "is not the new environment's" not in r.stdout and len(log.read_text().splitlines()) == 4, r.stdout + r.stderr


@held
def test_two_paths_to_one_folder_are_the_same_folder(tmp_path):
    d = _workdir(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    r = _functions(f'same_folder "{tmp_path}/real" "{tmp_path}/link" && echo same\n'
                   f'same_folder "{tmp_path}/real" "{tmp_path}" || echo different\n'
                   'same_folder /no/such/a /no/such/a && echo same-text\n'
                   'same_folder /no/such/a /no/such/b || echo different-text', d)
    assert r.stdout.split() == ["same", "different", "same-text", "different-text"], r.stdout + r.stderr


def _only_these_tools(folder, *names):
    """A folder with links to the named system tools and nothing else. A PATH made of it and of a toolbox
    without a conda stand-in cannot reach a real conda, wherever one is installed (the rule at the top of
    this file), which a PATH holding /usr/bin could."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = shutil.which(name, path="/usr/bin:/bin")
        assert src, f"{name} is not in /usr/bin or /bin"
        os.symlink(src, folder / name)
    return folder


@held
def test_without_a_conda_command_the_script_stops_before_the_environment_step(tmp_path):
    """Reported from the Mac on 2026-11-16: in a shell where ``conda`` was only a shell function, which a script
    does not inherit, ``conda env list`` failed without a word and the question "does this environment exist"
    read as "no". The script went on to ``conda create`` ("command not found"), and then printed the hint about
    Terms of Service, which did not apply. It now stops first and names the folder to add to PATH."""
    d, run = _toolbox(tmp_path, pip="echo pip-must-not-run; exit 98")
    box = tmp_path / "toolbox"
    (box / "conda").unlink()
    (box / "mamba").unlink()
    tools = _only_these_tools(tmp_path / "system_tools", "dirname")        # all the script needs up to its stop
    env = {"PATH": f"{box}:{tools}", "HOME": str(tmp_path / "home"), "LC_ALL": "C"}

    def run_without_conda(*args, **more):
        return subprocess.run([BASH, str(d / "install.sh"), *args], capture_output=True, text=True,
                              env={**env, **more}, timeout=120)

    for args in ((), ("--env-name", "tryout"), ("--replace-env",)):
        r = run_without_conda(*args)
        out = r.stdout + r.stderr
        assert r.returncode == 1, out
        assert "conda is not on PATH (it may be only a shell function): add <conda base>/condabin to PATH" in r.stdout
        assert "Nothing was changed." in r.stdout and "./install.sh --no-env" in r.stdout
        assert "command not found" not in out and "Terms of Service" not in out
        assert "Creating conda environment" not in out and "conda did not create" not in out
        assert "[2/6]" not in out and "pip-must-not-run" not in out
    # the shell function exports CONDA_EXE, so the folder can be named
    r = run_without_conda(CONDA_EXE="/opt/miniconda3/bin/conda")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "add /opt/miniconda3/condabin to PATH" in r.stdout
    assert 'export PATH="/opt/miniconda3/condabin:$PATH"' in r.stdout and "<conda base>" not in r.stdout


@held
@pytest.mark.skipif(shutil.which("conda", path="/usr/bin:/bin") is not None,
                    reason="a real conda in /usr/bin or /bin could be reached once the stand-in is taken away")
def test_without_a_conda_command_no_env_still_installs(tmp_path):
    """--no-env needs no conda: the check for the command belongs to the step that makes an environment."""
    d, run = _toolbox(tmp_path, pip="echo reached-step-3; exit 42")
    (tmp_path / "toolbox" / "conda").unlink()
    (tmp_path / "toolbox" / "mamba").unlink()
    r = run("--no-env")
    assert r.returncode == 42 and "reached-step-3" in r.stdout, r.stdout + r.stderr
    assert "conda is not on PATH" not in r.stdout + r.stderr


@held
def test_env_exists_says_when_conda_could_not_be_asked(tmp_path):
    """Three answers: the environment exists (0), it does not (1), conda could not be asked (2). Only the second
    may lead to ``conda create``, which deletes an environment of that name."""
    d = _workdir(tmp_path)
    lists, fails = d / "conda_that_lists", d / "conda_that_fails"
    _stand_ins(lists, conda=f'if [ "$1 $2" = "env list" ]; then printf "{ENV_LIST}"; exit 0; fi\nexit 9')
    _stand_ins(fails, conda="echo 'CondaError: cannot read the environments' >&2; exit 1")
    _only_these_tools(d / "no_conda", "awk", "grep")
    ask = 'if env_exists {name}; then echo "{tag}=0"; else echo "{tag}=$?"; fi\n'
    r = _functions(f'PATH="{lists}:$PATH"\n' + ask.format(name="piaso_atac", tag="there")
                   + ask.format(name="other_env", tag="other") + ask.format(name="piaso", tag="part_of_a_name")
                   + ask.format(name="nothing_like_it", tag="absent")
                   + f'PATH="{fails}:$PATH"\n' + ask.format(name="piaso_atac", tag="list_failed")
                   + f'PATH="{d / "no_conda"}"\n' + ask.format(name="piaso_atac", tag="no_command"), d)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.split() == ["there=0", "other=0", "part_of_a_name=1", "absent=1", "list_failed=2",
                                "no_command=2"], r.stdout + r.stderr


def _a_long_list_of_environments(path, top):
    """What `conda env list` prints for 4,003 environments: ``top`` first, then 4,000 others, ``py3x12`` and
    ``last_one``. The names alone are more than twice what a pipe holds."""
    path.write_text("# conda environments:\n#\nbase                     /opt/miniconda3\n"
                    f"{top}                /opt/miniconda3/envs/{top}\n"
                    + "".join(f"environment_number_{i:04d}_of_a_long_list   /opt/miniconda3/envs/e{i:04d}\n"
                              for i in range(4000))
                    + "py3x12                   /opt/miniconda3/envs/py3x12\n"
                    "last_one              *  /opt/miniconda3/envs/last_one\n")
    assert path.stat().st_size > 2 * 65536
    return path


@held
def test_env_exists_reads_the_whole_list_and_compares_the_name_as_text(tmp_path):
    """The answer must not depend on how long conda's list is or on where the name stands in it. The check was
    ``conda env list | awk ... | grep -qx NAME`` under ``set -o pipefail``: grep leaves at its first match, the
    writer that still has names to print is killed for it, and the pipeline answers with the writer's status
    (141). On the workstation an environment at the top of the list read as "not there" in every try with
    4,000 environments and in 2 tries of 10 with 150; before the three answers of 2026-11-16 the script then
    went on to the command that deletes it. grep also took the name as a pattern: ``py3.12`` matched an
    environment named ``py3x12``."""
    d = _workdir(tmp_path)
    listing = _a_long_list_of_environments(d / "many_environments.txt", "first_one")
    many = _stand_ins(d / "conda_with_many",
                      conda=f'if [ "$1 $2" = "env list" ]; then cat {listing}; exit 0; fi\nexit 9')
    ask = 'if env_exists {name}; then echo "{tag}=0"; else echo "{tag}=$?"; fi\n'
    r = _functions(f'PATH="{many}:$PATH"\n' + "".join(ask.format(name="first_one", tag=f"first{i}") for i in range(5))
                   + ask.format(name="last_one", tag="last") + ask.format(name="py3x12", tag="named")
                   + ask.format(name="py3.12", tag="pattern") + ask.format(name="environment_number", tag="part")
                   + ask.format(name="no_such_one", tag="absent"), d)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.split() == [f"first{i}=0" for i in range(5)] + ["last=0", "named=0", "pattern=1", "part=1",
                                                                  "absent=1"], r.stdout + r.stderr


@held
def test_an_environment_at_the_top_of_a_long_list_is_found_by_the_script(tmp_path):
    """The whole script on the list above: it names the environment that exists and asks conda for nothing else."""
    log = tmp_path / "conda_calls.txt"
    listing = _a_long_list_of_environments(tmp_path / "many_environments.txt", "piaso_atac")
    conda = (f'if [ "$1 $2" = "env list" ]; then cat {listing}; exit 0; fi\n'
             f'echo "conda $*" >> {log}\nif [ "$1" = "create" ]; then exit 3; fi')
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64", conda=conda, pip="echo pip-must-not-run; exit 98")
    for _ in range(3):
        r = run()
        assert r.returncode == 1, r.stdout + r.stderr
        assert "A conda environment named 'piaso_atac' exists." in r.stdout and "Nothing was changed." in r.stdout
        assert "could not list" not in r.stdout and not log.exists()
        assert "[2/6]" not in r.stdout and "pip-must-not-run" not in r.stdout
    r = run("--env-name", "py3.12")                                # a free name, though a pattern for py3x12
    assert "conda create -n py3.12 python=3.10 -y" in log.read_text()


@held
def test_a_conda_that_cannot_list_its_environments_stops_the_script(tmp_path):
    """Without the list the script cannot know that the name is free, so it does not create."""
    log = tmp_path / "conda_calls.txt"
    conda = ("if [ \"$1 $2\" = \"env list\" ]; then echo 'CondaError: cannot read the environments' >&2; exit 1; fi\n"
             f'echo "conda $*" >> {log}\nif [ "$1" = "create" ]; then exit 3; fi')
    d, run = _toolbox(tmp_path, system="Linux", machine="x86_64", conda=conda, pip="echo pip-must-not-run; exit 98")
    r = run()
    assert r.returncode == 1, r.stdout + r.stderr
    assert "conda could not list its environments" in r.stdout and "Nothing was changed." in r.stdout
    assert "cannot tell whether 'piaso_atac' exists" in r.stdout
    assert not log.exists() and "[2/6]" not in r.stdout and "pip-must-not-run" not in r.stdout
    r = run("--replace-env")                                       # asked for: the list is not needed
    assert "conda create -n piaso_atac python=3.10 -y" in log.read_text()


@held
def test_setup_names_the_macos_prerequisites():
    setup = _read("SETUP.md")
    mac = setup.split("\n## macOS\n", 1)[1].split("\n## ", 1)[0]
    assert "xcode-select --install" in mac and "Terms of Service" in mac and "--no-rust" in mac
    assert "com.apple.quarantine" in mac and "build.rs" in mac
    assert "statically linked (only need glibc)" not in setup
    assert "# Prebuilt Linux x86_64 binaries" not in setup
    assert "CondaToSNonInteractiveError" in setup and "--override-channels" in setup
    assert "conda is not on PATH (it may be only a shell function)" in setup and "/condabin" in setup
