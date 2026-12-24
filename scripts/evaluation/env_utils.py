"""Find the RetakeBench conda environments and switch to them, so no script needs a manual `conda activate`.

    retakebench        main environment: data, inputs, SAM 3 masks, recognition judge, object metrics, viewer
    retakebench-recon  ViPE camera recovery and building new cases

Only the standard library is used here: these helpers run before a script imports anything else.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

MAIN_ENV = "retakebench"
RECON_ENV = "retakebench-recon"
CREATE_HINT = "Create the environments with: bash scripts/env/create_all_envs.sh"
_SWITCHED = "RETAKEBENCH_ENV_SWITCHED"


def _python_in_env(env_root: Path) -> Path | None:
    exe = env_root / ("python.exe" if os.name == "nt" else "bin/python")
    return exe if exe.exists() else None


def conda_env_python(env_name: str) -> Path | None:
    """Python of conda env `env_name`: first in the conda installation this Python (or $CONDA_EXE)
    belongs to, then in any environment `conda env list` shows."""
    current = Path(sys.executable).resolve()
    roots: list[Path] = []
    if "envs" in current.parts[:-1]:
        i = len(current.parts) - 1 - current.parts[::-1].index("envs")
        roots.append(Path(*current.parts[:i]))
    roots.append(current.parents[1])
    if os.environ.get("CONDA_EXE"):
        roots.append(Path(os.environ["CONDA_EXE"]).resolve().parents[1])
    for root in roots:
        exe = _python_in_env(root / "envs" / env_name)
        if exe is not None:
            return exe

    conda = shutil.which("conda")
    if conda:
        try:
            result = subprocess.run([conda, "env", "list", "--json"], check=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True)
            for env in json.loads(result.stdout).get("envs", []):
                if Path(env).name == env_name and _python_in_env(Path(env)) is not None:
                    return _python_in_env(Path(env))
        except Exception:
            pass
    return None


def use_env(modules: Iterable[str], env_name: str = MAIN_ENV) -> None:
    """Re-run the calling script in conda env `env_name` if the current Python lacks any of `modules`.

    Call it before importing those modules. Nothing happens when they are all importable here.
    """
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if not missing:
        os.environ.pop(_SWITCHED, None)  # in the right environment: let child scripts switch on their own again
        return
    target = conda_env_python(env_name)
    here = Path(sys.executable).resolve()
    if target is None:
        sys.exit(f"[env] this Python ({here}) lacks {', '.join(missing)}, and no '{env_name}' conda environment "
                 f"was found.\n      {CREATE_HINT}")
    if os.environ.get(_SWITCHED) or target.resolve() == here:
        sys.exit(f"[env] the '{env_name}' environment ({target}) lacks {', '.join(missing)}; it may be from an "
                 f"older RetakeBench.\n      Update it with: bash scripts/env/create_all_envs.sh")
    print(f"[env] switching to the '{env_name}' environment ({target}); this Python lacks {', '.join(missing)}",
          flush=True)
    os.environ[_SWITCHED] = "1"
    os.environ["PATH"] = f"{target.parent}{os.pathsep}{os.environ.get('PATH', '')}"  # its ffmpeg and tools
    script = str(Path(sys.argv[0]).resolve())
    os.execv(str(target), [str(target), script, *sys.argv[1:]])


def tool_python(explicit: str | None, *, env_var: str, env_name: str, needs: Iterable[str], purpose: str) -> str:
    """Python of the environment that runs one tool, checked once up front so a missing or broken
    environment stops the run before any GPU work instead of hours into it."""
    py = explicit or os.environ.get(env_var) or conda_env_python(env_name)
    if py is None:
        sys.exit(f"[env] {purpose} runs in the '{env_name}' conda environment, which was not found.\n"
                 f"      {CREATE_HINT} (or pass its python with ${env_var})")
    py = str(Path(py).expanduser())
    check_imports([py], needs, purpose)
    return py


def check_imports(python_cmd: list[str], needs: Iterable[str], purpose: str, *, find_only: bool = False) -> None:
    """Stop with a clear message if `python_cmd -c 'import <needs>'` fails (with find_only, if any of them
    is not installed, which takes a second instead of importing them)."""
    needs = list(needs)
    code = "import " + ", ".join(needs)
    if find_only:
        code = f"import importlib.util as u, sys; sys.exit([m for m in {needs!r} if u.find_spec(m) is None] or 0)"
    probe = subprocess.run([*python_cmd, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if probe.returncode != 0:
        tail = "\n      ".join(probe.stderr.strip().splitlines()[-3:])
        sys.exit(f"[env] {purpose}: the check of {', '.join(needs)} failed in {' '.join(python_cmd)}:\n      {tail}\n"
                 f"      {CREATE_HINT}")
