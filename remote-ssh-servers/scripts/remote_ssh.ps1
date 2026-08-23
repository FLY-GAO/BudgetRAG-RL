param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("install-key", "status", "inspect", "sync", "run", "sync-run", "shell", "sftp", "download")]
    [string]$Action,

    [Parameter(Position = 1)]
    [string]$Server = "4090x4",

    [string]$LocalPath = (Get-Location).Path,
    [string]$RemotePath = "/home/GaoLF/projects/budgetrag-rl",
    [string]$Command = "",
    [string]$Gpu = "",
    [string]$RemoteItem = "",
    [string]$LocalDestination = (Get-Location).Path
)

$ErrorActionPreference = "Stop"

$servers = @{
    "4090x4" = @{
        Host = "10.184.17.29"
        User = "GaoLF"
        Port = 22
        IdentityFile = (Join-Path $env:USERPROFILE ".ssh\id_ed25519_gpu_4090x4")
    }
    "10.184.17.29" = @{
        Host = "10.184.17.29"
        User = "GaoLF"
        Port = 22
        IdentityFile = (Join-Path $env:USERPROFILE ".ssh\id_ed25519_gpu_4090x4")
    }
}

if (-not $servers.ContainsKey($Server)) {
    $known = ($servers.Keys | Sort-Object) -join ", "
    throw "Unknown server '$Server'. Known servers: $known"
}

$entry = $servers[$Server]
$target = "$($entry.User)@$($entry.Host)"
$port = [string]$entry.Port
$identityFile = [System.IO.Path]::GetFullPath([string]$entry.IdentityFile)

if (-not (Test-Path -LiteralPath $identityFile -PathType Leaf)) {
    throw "SSH identity file not found: $identityFile"
}

if ($RemotePath -notmatch '^/[A-Za-z0-9._/-]+$' -or $RemotePath -in @("/", "/home", "/home/GaoLF")) {
    throw "RemotePath must be a specific absolute Linux path without spaces. Received: $RemotePath"
}

if ($Gpu -and $Gpu -notmatch '^\d+(,\d+)*$') {
    throw "Gpu must be a GPU index or comma-separated indexes, for example 0 or 0,1."
}

$sshBaseArgs = @(
    "-p", $port,
    "-i", $identityFile,
    "-o", "IdentitiesOnly=yes",
    "-o", "ClearAllForwardings=yes",
    "-o", "ConnectTimeout=10"
)

$scpBaseArgs = @(
    "-P", $port,
    "-i", $identityFile,
    "-o", "IdentitiesOnly=yes",
    "-o", "ClearAllForwardings=yes",
    "-o", "ConnectTimeout=10"
)

function ConvertTo-ShellSingleQuoted {
    param([Parameter(Mandatory = $true)][string]$Value)
    return "'" + $Value.Replace("'", "'`"'`"'") + "'"
}

function Invoke-NativeCommand {
    param(
        [Parameter(Mandatory = $true)][string]$Program,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

function Invoke-SshCommand {
    param([Parameter(Mandatory = $true)][string]$RemoteCommand)
    # Windows native argument parsing can strip quotes that the Linux shell
    # needs. Transfer the complete command as Base64 and decode it remotely.
    $remoteCommandBase64 = [Convert]::ToBase64String(
        [System.Text.Encoding]::UTF8.GetBytes($RemoteCommand)
    )
    $encodedCommand = "printf %s $remoteCommandBase64 | base64 -d | bash"
    Invoke-NativeCommand -Program "ssh.exe" -Arguments ($sshBaseArgs + @("-o", "BatchMode=yes", $target, $encodedCommand))
}

function Invoke-ProjectSync {
    $resolvedLocalPath = [System.IO.Path]::GetFullPath($LocalPath)
    if (-not (Test-Path -LiteralPath $resolvedLocalPath -PathType Container)) {
        throw "Local project directory not found: $resolvedLocalPath"
    }

    $localRoot = [System.IO.Path]::GetPathRoot($resolvedLocalPath)
    if ($resolvedLocalPath.TrimEnd('\') -eq $localRoot.TrimEnd('\')) {
        throw "Refusing to synchronize a filesystem root: $resolvedLocalPath"
    }

    $syncId = [Guid]::NewGuid().ToString("N")
    $tempDirectory = Join-Path ([System.IO.Path]::GetTempPath()) "codex-remote-sync-$syncId"
    $archivePath = Join-Path $tempDirectory "project.tar.gz"
    $remoteArchive = "/tmp/codex-remote-sync-$syncId.tar.gz"

    [void](New-Item -ItemType Directory -Path $tempDirectory)
    try {
        $tarArgs = @(
            "-czf", $archivePath,
            "--exclude=.git",
            "--exclude=.venv",
            "--exclude=venv",
            "--exclude=__pycache__",
            "--exclude=*.pyc",
            "--exclude=.env",
            "--exclude=^./data",
            "--exclude=^./datasets",
            "--exclude=^./outputs",
            "--exclude=^./checkpoints",
            "--exclude=^./runs",
            "--exclude=^./wandb",
            "--exclude=^./remote-ssh-servers",
            "-C", $resolvedLocalPath,
            "."
        )
        Invoke-NativeCommand -Program "tar.exe" -Arguments $tarArgs

        Invoke-NativeCommand -Program "scp.exe" -Arguments ($scpBaseArgs + @($archivePath, "${target}:$remoteArchive"))

        $quotedRemotePath = ConvertTo-ShellSingleQuoted $RemotePath
        $quotedRemoteArchive = ConvertTo-ShellSingleQuoted $remoteArchive
        $extractCommand = "mkdir -p -- $quotedRemotePath && tar -xzf $quotedRemoteArchive -C $quotedRemotePath && rm -f -- $quotedRemoteArchive"
        Invoke-SshCommand -RemoteCommand $extractCommand
        Write-Output "Synchronized '$resolvedLocalPath' to '$target`:$RemotePath'."
        Write-Output "The sync is additive: excluded data/output directories are preserved, and stale remote files are not deleted."
    }
    finally {
        if (Test-Path -LiteralPath $tempDirectory) {
            Remove-Item -LiteralPath $tempDirectory -Recurse -Force
        }
    }
}

function Invoke-ProjectRun {
    if (-not $Command) {
        throw "Missing -Command. Example: -Command 'python train.py'"
    }

    $quotedRemotePath = ConvertTo-ShellSingleQuoted $RemotePath
    $quotedCommand = ConvertTo-ShellSingleQuoted $Command
    $gpuExport = if ($Gpu) { "export CUDA_VISIBLE_DEVICES=$(ConvertTo-ShellSingleQuoted $Gpu); " } else { "" }
    $remoteCommand = "cd -- $quotedRemotePath && $gpuExport" + "exec bash -lc $quotedCommand"
    Invoke-SshCommand -RemoteCommand $remoteCommand
}

switch ($Action) {
    "install-key" {
        $publicKeyFile = $identityFile + ".pub"
        if (-not (Test-Path -LiteralPath $publicKeyFile -PathType Leaf)) {
            throw "SSH public key file not found: $publicKeyFile"
        }
        $publicKey = (Get-Content -LiteralPath $publicKeyFile -Raw).Trim()
        if ($publicKey -notmatch '^ssh-ed25519 [A-Za-z0-9+/=]+(?: .*)?$') {
            throw "The public key file is not a valid ssh-ed25519 public key: $publicKeyFile"
        }
        # Encode the key so Windows native-argument quoting cannot split its
        # space-containing comment before the command reaches the remote shell.
        $publicKeyBase64 = [Convert]::ToBase64String(
            [System.Text.Encoding]::UTF8.GetBytes($publicKey + "`n")
        )
        $remoteKeyFile = "/tmp/codex-public-key-$([Guid]::NewGuid().ToString('N'))"
        $installCommand = "umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; printf %s $publicKeyBase64 | base64 -d > $remoteKeyFile; grep -qxF -f $remoteKeyFile ~/.ssh/authorized_keys || cat $remoteKeyFile >> ~/.ssh/authorized_keys; rm -f $remoteKeyFile"
        $installArgs = @(
            "-p", $port,
            "-o", "PubkeyAuthentication=no",
            "-o", "PreferredAuthentications=keyboard-interactive,password",
            "-o", "ClearAllForwardings=yes",
            "-o", "ConnectTimeout=10",
            $target,
            $installCommand
        )
        Invoke-NativeCommand -Program "ssh.exe" -Arguments $installArgs
        Write-Output "Public key installed for $target."
    }
    "status" {
        Invoke-SshCommand -RemoteCommand "hostname; whoami; pwd; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader"
    }
    "inspect" {
        $inspectCommand = @'
printf 'HOST=%s\nUSER=%s\nHOME=%s\nSHELL=%s\n' "$(hostname)" "$(whoami)" "$HOME" "${SHELL:-unknown}"
printf '\n[GPU]\n'
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv,noheader; else printf 'nvidia-smi: not found\n'; fi
printf '\n[PYTHON]\n'
for cmd in python python3; do if command -v "$cmd" >/dev/null 2>&1; then printf '%s=%s | ' "$cmd" "$(command -v "$cmd")"; "$cmd" --version 2>&1; else printf '%s=not found\n' "$cmd"; fi; done
printf '\n[CONDA]\n'
conda_path=''
if command -v conda >/dev/null 2>&1; then conda_path="$(command -v conda)"; fi
for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/.conda/bin/conda"; do if [ -z "$conda_path" ] && [ -x "$candidate" ]; then conda_path="$candidate"; fi; done
if [ -n "$conda_path" ]; then printf 'conda=%s\n' "$conda_path"; "$conda_path" --version; "$conda_path" env list; else printf 'conda=not found\n'; fi
printf '\n[SCHEDULER]\n'
for cmd in srun sbatch squeue tmux screen; do if command -v "$cmd" >/dev/null 2>&1; then printf '%s=%s\n' "$cmd" "$(command -v "$cmd")"; else printf '%s=not found\n' "$cmd"; fi; done
'@
        Invoke-SshCommand -RemoteCommand $inspectCommand
    }
    "sync" {
        Invoke-ProjectSync
    }
    "run" {
        Invoke-ProjectRun
    }
    "sync-run" {
        Invoke-ProjectSync
        Invoke-ProjectRun
    }
    "shell" {
        $quotedRemotePath = ConvertTo-ShellSingleQuoted $RemotePath
        Invoke-NativeCommand -Program "ssh.exe" -Arguments ($sshBaseArgs + @("-t", $target, "cd -- $quotedRemotePath && exec bash -l"))
    }
    "sftp" {
        Invoke-NativeCommand -Program "sftp.exe" -Arguments (@("-P", $port, "-i", $identityFile, "-o", "IdentitiesOnly=yes", $target))
    }
    "download" {
        if (-not $RemoteItem) {
            throw "Missing -RemoteItem. Provide a file or directory relative to RemotePath, or a specific absolute Linux path."
        }
        if ($RemoteItem -notmatch '^/?[A-Za-z0-9._/-]+$' -or $RemoteItem -in @("/", ".", "..")) {
            throw "RemoteItem must be a specific Linux path without spaces. Received: $RemoteItem"
        }
        $resolvedDestination = [System.IO.Path]::GetFullPath($LocalDestination)
        if (-not (Test-Path -LiteralPath $resolvedDestination -PathType Container)) {
            [void](New-Item -ItemType Directory -Path $resolvedDestination)
        }
        $remoteSource = if ($RemoteItem.StartsWith("/")) { $RemoteItem } else { "$RemotePath/$RemoteItem" }
        Invoke-NativeCommand -Program "scp.exe" -Arguments ($scpBaseArgs + @("-r", "${target}:$remoteSource", $resolvedDestination))
    }
}
