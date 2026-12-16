# Command Execution & Anti-Hang Safeguard Rules

1. **Mandatory `NotificationTimeoutSeconds`**: Every non-daemon `run_command` call MUST explicitly set `NotificationTimeoutSeconds` (`15`–`30` for local tests/scripts, `60`–`120` for heavy API batches).
2. **Project Root `Set-Location`**: Always `Set-Location` to this project root before running commands; never run `pytest` from `C:\Users\86138` without `-c pytest.ini`.
3. **Sandbox Thread & Cache Guards**: Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`, `PYTHONUNBUFFERED=1`, and `MPLCONFIGDIR` inside `.cache/matplotlib` when invoking scientific Python libraries.
