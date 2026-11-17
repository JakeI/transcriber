param()

# Input is JSON on stdin, never interpolated into PowerShell source.
# Verified permanent deletion for recordings on devices that have no
# Recycle Bin (Windows never recycles removable media).  Mirrors the
# verification rigor of recycle_windows.ps1: hash, size and age are
# re-checked natively immediately before the delete, and the deletion is
# confirmed before success is reported.
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)

try {
    $request = [Console]::In.ReadToEnd() | ConvertFrom-Json
    $path = [string]$request.path
    if ($path -notmatch '^[A-Za-z]:\\') {
        throw [System.IO.IOException]::new("Not a local Windows drive path.")
    }
    $drive = New-Object System.IO.DriveInfo($path.Substring(0, 3))
    if ($drive.DriveType -ne [System.IO.DriveType]::Fixed -and
            $drive.DriveType -ne [System.IO.DriveType]::Removable) {
        throw [System.IO.IOException]::new("Only local fixed or removable Windows drives are eligible.")
    }
    $file = Get-Item -LiteralPath $path -Force -ErrorAction Stop
    if (($file.Attributes -band [System.IO.FileAttributes]::Directory) -ne 0 -or
            ($file.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw [System.IO.IOException]::new("Recording is missing, a directory or a reparse point.")
    }
    $parent = $file.Directory
    for (; $parent -ne $null; $parent = $parent.Parent) {
        if (($parent.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw [System.IO.IOException]::new("Recording path contains a junction/symlink; operation refused.")
        }
    }
    $cutoff = [datetime]$request.cutoff_utc
    if ($file.Length -ne [long]$request.size_bytes -or
            $file.LastWriteTimeUtc -ge $cutoff.ToUniversalTime()) {
        throw [System.IO.IOException]::new("Recording size/age changed; operation refused.")
    }
    $modified = $file.LastWriteTimeUtc.Ticks
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    $file.Refresh()
    if ($actual -ne [string]$request.sha256 -or
            -not $file.Exists -or $file.Length -ne [long]$request.size_bytes -or
            $file.LastWriteTimeUtc.Ticks -ne $modified) {
        throw [System.IO.IOException]::new("Recording SHA-256 changed; operation refused.")
    }
    Remove-Item -LiteralPath $path -Force
    if (Test-Path -LiteralPath $path) {
        throw [System.IO.IOException]::new("Deletion was not confirmed; the file still exists.")
    }
    '{"deleted":true,"method":"PowerShell Remove-Item"}'
    exit 0
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
