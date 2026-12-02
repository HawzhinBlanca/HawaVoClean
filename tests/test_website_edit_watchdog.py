"""Exercise the actual detached SAM watchdog without loading model libraries."""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from hawavoclean.separation import worker as sam_worker


@pytest.mark.skipif(os.name != "posix", reason="POSIX detached-process parent-death boundary")
def test_detached_sam_watchdog_exits_after_wrapper_sigkill_before_any_model_import(
    tmp_path: Path,
) -> None:
    child_script = tmp_path / "controlled-sam.py"
    child_script.write_text(
        """import importlib.util,json,os,sys,time
from pathlib import Path
spec=importlib.util.spec_from_file_location('controlled_sam',sys.argv[1])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def hold(_request):
 assert 'torch' not in sys.modules and 'transformers' not in sys.modules and 'numpy' not in sys.modules
 Path(sys.argv[2]).write_text(json.dumps({'pid':os.getpid(),'parent':os.getppid(),'model_imported':False}))
 while True: time.sleep(.1)
module.run=hold
raise SystemExit(module.main())
"""
    )
    parent_script = tmp_path / "controlled-wrapper.py"
    parent_script.write_text(
        """import json,os,subprocess,sys,time
from pathlib import Path
env=dict(os.environ)
env['HAWAVOCLEAN_SEPARATION_PARENT_PID']=str(os.getpid())
child=subprocess.Popen([sys.executable,'-I','-B',sys.argv[1],sys.argv[2],sys.argv[3]],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,start_new_session=True,pass_fds=(int(sys.argv[5]),))
os.close(int(sys.argv[5]))
Path(sys.argv[4]).write_text(json.dumps({'pid':child.pid,'parent':os.getpid()}))
child.stdin.write(b'{"action":"probe"}\\n');child.stdin.close()
while True: time.sleep(.1)
"""
    )
    ready, started = tmp_path / "ready.json", tmp_path / "started.json"
    read_fd, write_fd = os.pipe()
    parent = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            str(parent_script),
            str(child_script),
            str(Path(sam_worker.__file__).resolve()),
            str(ready),
            str(started),
            str(write_fd),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        pass_fds=(write_fd,),
    )
    os.close(write_fd)
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert parent.poll() is None, "Controlled wrapper exited before SAM entry"
            if time.monotonic() >= deadline:
                pytest.fail("Controlled SAM did not enter its protected inference function")
            time.sleep(0.02)
        observed = json.loads(ready.read_text())
        declared = json.loads(started.read_text())
        child_pid = observed["pid"]
        assert observed == {"pid": child_pid, "parent": parent.pid, "model_imported": False}
        assert declared == {"pid": child_pid, "parent": parent.pid}
        assert os.getpgid(child_pid) == child_pid
        assert os.getpgid(parent.pid) == parent.pid
        assert select.select([read_fd], [], [], 0)[0] == []
        # The SAM process has a different session/group: killing this group
        # cannot kill SAM directly, so its actual worker watchdog must act.
        os.killpg(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5)
        assert parent.returncode == -signal.SIGKILL
        # Only the detached child retains the write end. EOF proves that
        # actual worker exit closed its descriptors, without a privileged ps
        # call or misclassifying an already-dead zombie as a running process.
        assert select.select([read_fd], [], [], 5)[0], (
            "Detached SAM survived the loss of its website wrapper"
        )
        assert os.read(read_fd, 1) == b""
    finally:
        if parent.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(parent.pid, signal.SIGKILL)
            parent.wait(timeout=5)
        if child_pid is None and started.exists():
            child_pid = json.loads(started.read_text())["pid"]
        if child_pid is not None and not select.select([read_fd], [], [], 0)[0]:
            with suppress(ProcessLookupError):
                os.killpg(child_pid, signal.SIGKILL)
        os.close(read_fd)
