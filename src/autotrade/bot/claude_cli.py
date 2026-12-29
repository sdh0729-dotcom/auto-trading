"""One tool-less, setting-less call of the `claude` CLI, shared by pick.py and plan.py.

The security properties live here once: only HOME/USER/PATH reach the child (no keys of ours),
no tools/MCP/settings/sessions/slash commands, and an empty folder outside the repository as cwd.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


class ClaudeError(Exception):
    """The call failed; `cost_usd` is what the failed try cost, if known."""

    def __init__(self, message: str, cost_usd: float | None = None):
        super().__init__(message)
        self.cost_usd = cost_usd


def binary() -> str:
    own = Path.home() / ".local" / "bin" / "claude"
    return str(own) if own.exists() else (shutil.which("claude") or str(own))


def run(prompt: str, runner=subprocess.run, *, binary_path: str, model: str, system: str,
        schema: dict, timeout: int, prefix: str, budget: float | None = None) -> dict:
    """{reply, models, cost_usd}; raises ClaudeError. `budget` (dollars) adds --max-budget-usd."""
    args = [binary_path, "-p", "--safe-mode", "--tools", "", "--strict-mcp-config",
            "--setting-sources", "", "--no-session-persistence", "--disable-slash-commands",
            "--model", model]
    if budget is not None:
        args += ["--max-budget-usd", f"{budget:.2f}"]
    args += ["--system-prompt", system, "--output-format", "json",
             "--json-schema", json.dumps(schema)]
    env = {"HOME": str(Path.home()), "USER": os.environ.get("USER", ""),
           "PATH": "/usr/bin:/bin"}             # no keys of ours reach it
    cost = None
    try:
        # an empty folder outside this repository: no git state or CLAUDE.md to attach
        with tempfile.TemporaryDirectory(prefix=prefix) as cwd:
            done = runner(args, input=prompt, capture_output=True, text=True,
                          encoding="utf-8", env=env, cwd=cwd, timeout=timeout)
        if done.returncode != 0:
            raise ClaudeError(f"claude 종료 코드 {done.returncode}")
        body = json.loads(done.stdout)
        cost = body.get("total_cost_usd")
        models = sorted(body["modelUsage"])
        if body.get("is_error"):
            raise ClaudeError("claude가 오류를 돌려주었습니다")
        if model not in models:
            raise ClaudeError("정한 모델이 답하지 않았습니다")
        reply = body["structured_output"]
        if not isinstance(reply, dict):
            raise ClaudeError("claude의 답이 형식에 맞지 않습니다")
    except ClaudeError as e:
        raise ClaudeError(str(e), cost) from None
    except Exception as e:                      # timeout, missing binary, unreadable reply
        raise ClaudeError(f"claude 호출 실패({type(e).__name__})", cost) from None
    return {"reply": reply, "models": models, "cost_usd": cost}
