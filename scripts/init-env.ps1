# Генерирует .env со случайными секретами (Windows PowerShell).
$ErrorActionPreference = "Stop"
function RandB64([int]$n) {
  $b = New-Object byte[] $n
  [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
  return [Convert]::ToBase64String($b)
}
function RandHex([int]$n) {
  $b = New-Object byte[] $n
  [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
  return ($b | ForEach-Object { $_.ToString("x2") }) -join ""
}
$path = Join-Path (Split-Path $PSScriptRoot -Parent) ".env"
if (Test-Path $path) { Write-Host ".env уже существует, не перезаписываю: $path"; exit 0 }
@"
POSTGRES_PASSWORD=$(RandHex 16)
TEMPLATE_KEY=$(RandB64 32)
CAD_CLIENT_SECRET=$(RandHex 24)
DEMO_MODE=true
BOOTSTRAP_ADMIN_LOGIN=admin
"@ | Set-Content -Encoding ascii $path
Write-Host "Создан $path"
