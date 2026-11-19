<#
  Ativa o agente de Shorts NESTE PC (Windows): confere tudo, liga o YouTube e agenda
  as execuções diárias no Agendador de Tarefas (horários de AGENTE_HORARIOS no .env).

  Uso (PowerShell na pasta do projeto):
    powershell -ExecutionPolicy Bypass -File .\scripts\ativar-agente.ps1            ativar
    powershell -ExecutionPolicy Bypass -File .\scripts\ativar-agente.ps1 -Testar    gera 1 Short sem publicar antes de agendar
    powershell -ExecutionPolicy Bypass -File .\scripts\ativar-agente.ps1 -Desativar remove o agendamento
#>
param([switch]$Testar, [switch]$Desativar)

$ErrorActionPreference = 'Stop'
$Raiz   = Split-Path $PSScriptRoot -Parent
$Py     = Join-Path $Raiz '.venv\Scripts\python.exe'
$Tarefa = 'ShortsFactory-Agente'
Set-Location $Raiz

function Ok($m)    { Write-Host "  [ok] $m" -ForegroundColor Green }
function Aviso($m) { Write-Host "  [!]  $m" -ForegroundColor Yellow }
function Parar($m) { Write-Host "`n$m" -ForegroundColor Red; exit 1 }
function Ler-Env([string]$Nome) {
  foreach ($arq in '.env', 'config.env') {
    if (Test-Path $arq) {
      $linha = Get-Content $arq -Encoding UTF8 | Where-Object { $_ -match "^\s*$Nome\s*=" } | Select-Object -First 1
      if ($linha) { return ($linha -replace '^[^=]*=', '').Trim().Trim('"').Trim("'") }
    }
  }
  return ''
}

if ($Desativar) {
  if (Get-ScheduledTask -TaskName $Tarefa -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $Tarefa -Confirm:$false
    Ok 'agendamento removido'
  } else { Ok 'não havia agendamento' }
  exit 0
}

Write-Host "`n== 1. Ambiente" -ForegroundColor Cyan
if (-not (Test-Path $Py)) { Parar 'Falta o .venv: corre primeiro o instalar-pc-principal.ps1.' }
if (-not (Test-Path '.env')) { Copy-Item 'config.env.example' '.env' }

$faltam = @()
if (-not (Ler-Env 'GEMINI_API_KEY') -and -not (Ler-Env 'GROQ_API_KEY') -and -not (Ler-Env 'ANTHROPIC_API_KEY') -and -not (Ler-Env 'OPENAI_API_KEY')) {
  $faltam += 'GEMINI_API_KEY (grátis em https://aistudio.google.com/apikey)'
}
if (-not (Ler-Env 'PIXABAY_API_KEY')) { $faltam += 'PIXABAY_API_KEY (grátis em https://pixabay.com/api/docs/)' }
if ($faltam) {
  Write-Host "`nPreenche no .env (abri-o no Bloco de Notas):" -ForegroundColor Yellow
  $faltam | ForEach-Object { Write-Host "  - $_" }
  Start-Process notepad.exe (Join-Path $Raiz '.env')
  Parar 'Guarda o ficheiro e corre este script outra vez.'
}
Ok 'chaves no .env'

& $Py -X utf8 main.py verificar
if ($LASTEXITCODE -ne 0) { Parar 'A verificação encontrou problemas (✖ acima). Corrige-os e corre outra vez.' }

Write-Host "`n== 2. YouTube" -ForegroundColor Cyan
function Caminho([string]$Nome, [string]$Padrao) {
  $v = Ler-Env $Nome; if (-not $v) { $v = $Padrao }
  if ([IO.Path]::IsPathRooted($v)) { return $v } else { return (Join-Path $Raiz $v) }
}
$token  = Caminho 'YOUTUBE_TOKEN' 'credenciais\youtube_token.json'
$secret = Caminho 'YOUTUBE_CLIENT_SECRETS' 'credenciais\client_secret.json'
if (Test-Path $token) { Ok 'canal já ligado' }
elseif (-not (Test-Path $secret)) {
  New-Item -ItemType Directory -Force (Split-Path $secret -Parent) | Out-Null
  Write-Host @"

Falta a credencial do Google (faz-se uma vez, é grátis):
  1. console.cloud.google.com -> cria um projeto -> APIs e serviços -> Biblioteca -> ativa "YouTube Data API v3"
  2. Tela de consentimento OAuth -> tipo Externo -> preenche o básico -> Status de publicação: "Publicar app"
  3. Credenciais -> Criar credenciais -> ID do cliente OAuth -> App para computador -> descarrega o JSON
  4. Guarda-o como: $secret
"@
  Start-Process 'https://console.cloud.google.com/apis/library/youtube.googleapis.com'
  Parar 'Depois corre este script outra vez.'
} else {
  & $Py -X utf8 main.py youtube-login
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $token)) { Parar 'O login do YouTube não terminou. Tenta outra vez.' }
  Ok 'canal ligado'
}

if ($Testar) {
  Write-Host "`n== 3. Teste: 1 Short sem publicar (10-20 min)" -ForegroundColor Cyan
  & $Py -X utf8 main.py agente --nao-publicar
  if ($LASTEXITCODE -ne 0) { Parar 'O teste falhou (vê a mensagem acima). Nada foi agendado.' }
  Ok 'teste concluído: o vídeo está em output\agente'
}

Write-Host "`n== 4. Agendamento diário" -ForegroundColor Cyan
$horarios = (Ler-Env 'AGENTE_HORARIOS'); if (-not $horarios) { $horarios = '10:00,19:00' }
$gatilhos = $horarios.Split(',') | Where-Object { $_.Trim() } | ForEach-Object {
  New-ScheduledTaskTrigger -Daily -At ([datetime]::ParseExact($_.Trim(), 'H:mm', $null))
}
New-Item -ItemType Directory -Force (Join-Path $Raiz 'output') | Out-Null
# caminhos relativos à pasta do projeto: evita problemas com espaços no nome do utilizador
$acao = New-ScheduledTaskAction -Execute 'cmd.exe' -WorkingDirectory $Raiz `
  -Argument '/c .venv\Scripts\python.exe -X utf8 main.py agente >> output\agente.log 2>&1'
$definicoes = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
  -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $Tarefa -Action $acao -Trigger $gatilhos -Settings $definicoes `
  -Description 'Agente de Shorts: cria e publica um Short (shorts-factory)' -Force | Out-Null
Ok "agendado todos os dias às $horarios (tarefa '$Tarefa')"
Write-Host @"

Pronto. Se o PC estiver desligado à hora marcada, o agente corre assim que ligares o PC.
  Registo:             $Raiz\output\agente.log
  Correr agora:        Start-ScheduledTask -TaskName $Tarefa
  Desligar o agente:   powershell -ExecutionPolicy Bypass -File .\scripts\ativar-agente.ps1 -Desativar
Não ligues também o horário do GitHub Actions, senão publica a dobrar.
"@
