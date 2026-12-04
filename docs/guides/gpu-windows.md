# GPU windows

`scripts/gpu-window.sh` stops the GLM unit, runs the inference-bench server on the freed cards, asks it a few questions, then brings GLM back.

```bash
WINDOW_MEM=56G WINDOW_DIR=~/scratch/ib1864 scripts/gpu-window.sh
```

- `WINDOW_MEM` is required (no default). It is the `MemoryMax` of the server's own unit. The script exits with status 2 when it is unset.
- The server runs as `systemd-run --user --scope --unit=ib-window-<pid>`, so the small memory cap of a worker slice does not apply to it. It is stopped with `systemctl --user stop` by unit name, then `ss -ltnp 'sport = :PORT'` must show the port free. `WINDOW_PORT` (default 8199) names the port.
- Before GLM is stopped, a watchdog (`systemd-run --user --unit=ib-window-glm-guard-<pid>`) starts and waits for the script's pid. If the script is killed, the watchdog stops only the window's own unit, waits for the cards, starts GLM, verifies it and resets a failed unit once. A clean finish cancels the watchdog.
- `GLM_START`, `GLM_ACTIVE`, `GLM_CHECK`, `GLM_RESET`, `SERVER_CMD`, `SERVER_UP` and `ASK` override the commands.

`scripts/gpu-window-dry.sh` runs the same script with no GPU and stand-in commands. It checks the normal order, a forced first GLM start failure, a SIGKILL of the script followed by the watchdog restoring GLM, and the required `WINDOW_MEM`. It never touches the real GLM unit.
