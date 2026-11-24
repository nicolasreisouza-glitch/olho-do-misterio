# Instala o despertador do PC: todos os dias às 8:45 e 17:45 lança o Short no GitHub (acorda o PC se estiver suspenso).
# Uso (PowerShell, na pasta do projeto):  Set-ExecutionPolicy -Scope Process Bypass -Force; .\scripts\instalar-despertador-pc.ps1
$Raiz = Split-Path $PSScriptRoot -Parent
$Py = Join-Path $Raiz '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = (Get-Command python -ErrorAction SilentlyContinue).Source }
if (-not $Py) { Write-Host 'Não encontrei o Python.' -ForegroundColor Red; exit 1 }
$acao = New-ScheduledTaskAction -Execute $Py -Argument '-X utf8 scripts\despertar_pc.py misterio' -WorkingDirectory $Raiz
$gatilhos = @((New-ScheduledTaskTrigger -Daily -At 08:45), (New-ScheduledTaskTrigger -Daily -At 17:45))
$defs = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
  -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'Despertador-Shorts' -Action $acao -Trigger $gatilhos -Settings $defs -Force | Out-Null
# deixa o Windows acordar o PC para tarefas agendadas
powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_SLEEP RTCWAKE 1 | Out-Null
powercfg /SETDCVALUEINDEX SCHEME_CURRENT SUB_SLEEP RTCWAKE 1 | Out-Null
powercfg /SETACTIVE SCHEME_CURRENT | Out-Null
Write-Host 'Despertador instalado (8:45 e 17:45). A testar a ligação ao GitHub…' -ForegroundColor Green
& $Py -X utf8 -c "import sys; sys.argv=['x']; exec(open('scripts/despertar_pc.py',encoding='utf-8').read().split('def main')[0]); print('Login do GitHub OK' if token() else '')"
