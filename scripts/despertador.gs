/**
 * Despertador do agente de Shorts (Google Apps Script, grátis).
 *
 * O agendador do GitHub chega a atrasar 6 horas ou a saltar horários. Este script corre na conta Google
 * e, à hora certa, pede ao GitHub para lançar o workflow "Agente de Shorts" (workflow_dispatch).
 * O workflow tem um job "guarda": se o GitHub disparar também (atrasado), não publica a dobrar.
 *
 * Instalar (uma vez):
 *   1. script.new → apaga o código que lá está e cola este ficheiro inteiro.
 *   2. Cola o token do GitHub em TOKEN (abaixo).
 *   3. No menu de cima escolhe a função "configurar" e clica ▶ Executar; autoriza a conta Google.
 *   4. Escolhe "testar" e clica ▶ Executar: deve aparecer "GitHub respondeu 204".
 */
const REPO = 'nicolasreisouza-glitch/olho-do-misterio';
const TOKEN = 'COLA_AQUI_O_TOKEN_DO_GITHUB';

// [hora UTC, minuto, canal]  (Portugal no inverno = UTC)
const HORARIOS = [
  [9, 50, 'misterio'], [18, 50, 'misterio'],
  [10, 20, 'explica'], [19, 20, 'explica'],
];

function disparar(canal, publicar) {
  const r = UrlFetchApp.fetch(
    'https://api.github.com/repos/' + REPO + '/actions/workflows/agente-shorts.yml/dispatches', {
      method: 'post',
      contentType: 'application/json',
      headers: { Authorization: 'Bearer ' + TOKEN, Accept: 'application/vnd.github+json' },
      payload: JSON.stringify({ ref: 'main', inputs: { canal: canal, publicar: publicar ? 'true' : 'false' } }),
      muteHttpExceptions: true,
    });
  console.log('GitHub respondeu ' + r.getResponseCode() + ' (' + canal + ') ' + r.getContentText().slice(0, 200));
  return r.getResponseCode();
}

function misterio() { disparar('misterio', true); }
function explica() { disparar('explica', true); }

function configurar() {
  ScriptApp.getProjectTriggers().forEach(function (t) { ScriptApp.deleteTrigger(t); });
  HORARIOS.forEach(function (h) {
    ScriptApp.newTrigger(h[2]).timeBased().everyDays(1).atHour(h[0]).nearMinute(h[1]).inTimezone('Etc/UTC').create();
  });
  console.log('Despertador ligado: ' + HORARIOS.length + ' horários por dia.');
}

// teste sem publicar: só confirma que o token funciona
function testar() { disparar('misterio', false); }
