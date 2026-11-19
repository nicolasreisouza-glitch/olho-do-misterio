#!/usr/bin/env bash
# Ativa o agente de Shorts NESTE PC (macOS / Linux): confere tudo, liga o YouTube e agenda
# as execuções diárias no cron (horários de AGENTE_HORARIOS no .env).
#
# Uso (na pasta do projeto):
#   bash scripts/ativar-agente.sh              ativar
#   bash scripts/ativar-agente.sh --testar     gera 1 Short sem publicar antes de agendar
#   bash scripts/ativar-agente.sh --desativar  remove o agendamento
set -uo pipefail

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
PY="$RAIZ/.venv/bin/python"
MARCA="# shorts-factory-agente"
TESTAR=0; DESATIVAR=0
for a in "$@"; do
  case "$a" in
    --testar) TESTAR=1 ;;
    --desativar) DESATIVAR=1 ;;
    *) echo "Opção desconhecida: $a"; exit 1 ;;
  esac
done
cd "$RAIZ" || exit 1

ok()    { printf '  \033[32m✔\033[0m %s\n' "$*"; }
parar() { printf '\n\033[31m%s\033[0m\n' "$*"; exit 1; }
ler_env() {  # valor de uma variável no .env (ou config.env), sem aspas
  local f v
  for f in .env config.env; do
    [ -f "$f" ] || continue
    v="$(grep -E "^[[:space:]]*$1[[:space:]]*=" "$f" | head -1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e "s/^[\"']//" -e "s/[\"']\$//")"
    [ -n "$v" ] && { printf '%s' "$v"; return; }
  done
}
crontab_sem_agente() { crontab -l 2>/dev/null | grep -vF "$MARCA" || true; }

if [ $DESATIVAR = 1 ]; then
  ATUAL="$(crontab_sem_agente)"   # lê tudo antes de escrever
  { [ -n "$ATUAL" ] && printf '%s\n' "$ATUAL"; } | crontab - && ok "agendamento removido"
  exit 0
fi

printf '\n== 1. Ambiente\n'
[ -x "$PY" ] || parar "Falta o .venv: corre primeiro o instalar-pc-principal.sh."
[ -f .env ] || cp config.env.example .env
FALTAM=""
if [ -z "$(ler_env GEMINI_API_KEY)$(ler_env GROQ_API_KEY)$(ler_env ANTHROPIC_API_KEY)$(ler_env OPENAI_API_KEY)" ]; then
  FALTAM="$FALTAM\n  - GEMINI_API_KEY (grátis em https://aistudio.google.com/apikey)"
fi
[ -n "$(ler_env PIXABAY_API_KEY)" ] || FALTAM="$FALTAM\n  - PIXABAY_API_KEY (grátis em https://pixabay.com/api/docs/)"
if [ -n "$FALTAM" ]; then
  printf "\nPreenche no %s:%b\n" "$RAIZ/.env" "$FALTAM"
  if [ "$(uname)" = Darwin ]; then open -e "$RAIZ/.env"; fi
  parar "Guarda o ficheiro e corre este script outra vez."
fi
ok "chaves no .env"
"$PY" -X utf8 main.py verificar || parar "A verificação encontrou problemas (✖ acima). Corrige-os e corre outra vez."

printf '\n== 2. YouTube\n'
caminho() { local v; v="$(ler_env "$1")"; v="${v:-$2}"; case "$v" in /*) printf '%s' "$v" ;; *) printf '%s' "$RAIZ/$v" ;; esac; }
TOKEN="$(caminho YOUTUBE_TOKEN credenciais/youtube_token.json)"
SECRET="$(caminho YOUTUBE_CLIENT_SECRETS credenciais/client_secret.json)"
if [ -f "$TOKEN" ]; then ok "canal já ligado"
elif [ ! -f "$SECRET" ]; then
  mkdir -p "$(dirname "$SECRET")"
  cat <<EOF

Falta a credencial do Google (faz-se uma vez, é grátis):
  1. console.cloud.google.com -> cria um projeto -> APIs e serviços -> Biblioteca -> ativa "YouTube Data API v3"
  2. Tela de consentimento OAuth -> tipo Externo -> preenche o básico -> Status de publicação: "Publicar app"
  3. Credenciais -> Criar credenciais -> ID do cliente OAuth -> App para computador -> descarrega o JSON
  4. Guarda-o como: $SECRET
EOF
  URL=https://console.cloud.google.com/apis/library/youtube.googleapis.com
  if [ "$(uname)" = Darwin ]; then open "$URL"; elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1; fi
  parar "Depois corre este script outra vez."
else
  "$PY" -X utf8 main.py youtube-login && [ -f "$TOKEN" ] || parar "O login do YouTube não terminou. Tenta outra vez."
  ok "canal ligado"
fi

if [ $TESTAR = 1 ]; then
  printf '\n== 3. Teste: 1 Short sem publicar (10-20 min)\n'
  "$PY" -X utf8 main.py agente --nao-publicar || parar "O teste falhou (vê a mensagem acima). Nada foi agendado."
  ok "teste concluído: o vídeo está em output/agente"
fi

printf '\n== 4. Agendamento diário\n'
command -v crontab >/dev/null || parar "Este sistema não tem cron. Alternativa: '$PY main.py agente --agendar' num terminal aberto."
HORARIOS="$(ler_env AGENTE_HORARIOS)"; HORARIOS="${HORARIOS:-10:00,19:00}"
mkdir -p output
NOVAS=""
IFS=',' read -r -a LISTA <<< "$HORARIOS"
for h in "${LISTA[@]}"; do
  h="$(printf '%s' "$h" | tr -d ' ')"; [ -n "$h" ] || continue
  HH=$((10#${h%%:*})); MM=$((10#${h##*:}))
  # o cron tem um PATH mínimo: guarda o PATH atual para encontrar o ffmpeg (ex.: /opt/homebrew/bin)
  NOVAS="$NOVAS$MM $HH * * * cd \"$RAIZ\" && PATH=\"$PATH\" .venv/bin/python -X utf8 main.py agente >> output/agente.log 2>&1 $MARCA
"
done
ATUAL="$(crontab_sem_agente)"     # lê o crontab todo antes de o reescrever (mantém as outras tarefas)
{ [ -n "$ATUAL" ] && printf '%s\n' "$ATUAL"; printf '%s' "$NOVAS"; } | crontab - || parar "Não consegui gravar o crontab."
ok "agendado todos os dias às $HORARIOS"
cat <<EOF

Pronto. O PC tem de estar ligado (e acordado) à hora marcada.
  Registo:            $RAIZ/output/agente.log
  Correr agora:       cd "$RAIZ" && .venv/bin/python main.py agente
  Desligar o agente:  bash scripts/ativar-agente.sh --desativar
Não ligues também o horário do GitHub Actions, senão publica a dobrar.
EOF
