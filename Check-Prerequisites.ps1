# Read-only preflight. No network, downloads, package changes, or service starts.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike '*\WindowsApps\*') { $Python = $cmd.Source }
}
if (Test-Path -LiteralPath $Python) {
    & $Python --version
    & $Python -B run.py --check
    & $Python -B -c "import importlib.util as u; print('Optional modules:', {s:bool(u.find_spec(s)) for s in ('httpx','pytest','psycopg','faiss')})"
} else {
    Write-Output 'No local Python executable found on PATH or in .venv.'
}
foreach ($item in 'docker', 'psql', 'node', 'ollama') {
    $tool = Get-Command $item -ErrorAction SilentlyContinue
    if ($tool) { Write-Output "$item available at $($tool.Source)" }
    else { Write-Output "$item missing from PATH (optional)" }
}
