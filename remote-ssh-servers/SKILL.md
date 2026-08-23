---
name: remote-ssh-servers
description: "Use for GaoLongfei's local-Codex and remote-GPU workflow: synchronize a local project to the 4090x4 SSH server, inspect its CUDA/Python environment, run commands on selected GPUs, or download results. Keep Git and GitHub operations local unless the user explicitly requests otherwise."
---

# Remote SSH GPU Workflow

Keep the editable project on the local Windows computer so Codex can modify it. Treat the remote server as an execution mirror for GPU work. Keep Git commits and GitHub pushes local; do not require the server to access GitHub for this workflow.

## Server

| Alias | Host | User | Port | Default remote project |
|---|---:|---|---:|---|
| `4090x4` | `10.184.17.29` | `GaoLF` | `22` | `/home/GaoLF/projects/budgetrag-rl` |

Use the dedicated local identity `~/.ssh/id_ed25519_gpu_4090x4`. Never read, display, copy, or commit its private-key contents. If authentication fails, do not fall back to storing a password; ask the user to install the matching public key or type their password in their own terminal.

## Project Workflow

1. Modify and test ordinary code in the local project opened by Codex.
2. Before remote execution, use `scripts/remote_ssh.ps1 sync` to upload a snapshot over SSH.
3. Inspect the environment before selecting a Python/Conda command. Use `inspect` when the environment is not yet known.
4. Use `run` or `sync-run` with `-Gpu` to execute on the requested GPU indexes.
5. Download only requested logs or results. Data, environments, checkpoints, and outputs remain remote by default.
6. Use local Git for `status`, commits, pulls, and pushes. Never commit or push automatically merely because files were synchronized or executed.

The sync deliberately excludes `.git`, virtual environments, secrets, datasets, training outputs, checkpoints, caches, and this skill folder. It is additive: it overwrites matching files but does not delete stale remote files. Warn the user if stale files could affect a run.

## Helper

From a local project directory:

```powershell
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 install-key
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 status
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 inspect
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 sync -LocalPath <local-project>
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 run -Command "python train.py" -Gpu 0
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 sync-run -LocalPath <local-project> -Command "python train.py" -Gpu 0
powershell -ExecutionPolicy Bypass -File <skill-dir>\scripts\remote_ssh.ps1 download -RemoteItem outputs/result.json -LocalDestination <local-output-dir>
```

Use `-RemotePath` when a project uses a different remote directory. Validate local and remote paths before synchronization or download. Do not delete or clean remote directories unless the user explicitly requests it and the exact target has been verified.

For long-running training, first confirm whether the host uses Slurm. If it does not, prefer a named `tmux` session or another user-approved detached process strategy so an SSH disconnect does not terminate training.

## Local GitHub Boundary

The local project may use an HTTPS remote with Git Credential Manager or a local GitHub SSH key. These credentials are independent from the key used to connect to `4090x4`. Never copy a local GitHub private key to the server. Check `git status` and the configured remote before any user-requested commit or push.
