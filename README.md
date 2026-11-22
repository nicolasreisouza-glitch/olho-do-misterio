# 🎬 Shorts Factory

Fábrica de Shorts virais em **9:16 (1080×1920)**, toda em Python, com dois modelos de vídeo:

| | Modelo A · **Ranking de Clipes** | Modelo B · **Animação 2.5D estilo papel** |
|---|---|---|
| Ideia | Top N viral sugerido por IA (ou biblioteca embutida) | Curiosidade "dark" sugerida por IA (ou roteiros embutidos) |
| Conteúdo | Clipes reais baixados com `yt-dlp` (YouTube Shorts, TikTok…) ou seus vídeos | Animação desenhada **por código**, quadro a quadro |
| Texto | Título em **exatamente duas linhas** com palavras-chave em teal + placar 1…N + faixa "#N" | Legendas dinâmicas palavra a palavra + destaques que "pulam" |
| Retenção | **Ordem embaralhada** que pula números e guarda o **#1 para o final** | Gancho direto, cenas curtas, câmera sempre em movimento |
| Áudio | Som original nivelado + whoosh/pop nas trocas | Narração (ElevenLabs / Edge-TTS) + trilha dark gerada por código + efeitos |

Nenhuma chave de API é obrigatória. Sem chaves, o sistema usa ideias e roteiros embutidos e a voz grátis do Edge-TTS.

E por cima dos dois há o **🤖 Agente autônomo** (seção 5): ele pesquisa o nicho, escolhe o tema, escreve e **critica o
próprio roteiro**, procura vídeos e fotos reais grátis e **olha** cada um antes de usar, renderiza, revisa o vídeo pronto
e **publica sozinho no YouTube** em horários marcados, como um workflow do n8n, mas pensando.

---

## 1. Instalação

### 1.1 Requisitos de sistema
- **Python 3.10 ou mais novo**
- **FFmpeg** (com `ffmpeg` e `ffprobe` no PATH)
- **Deno ou Node.js**, só para baixar do YouTube (o yt-dlp precisa de um runtime JavaScript)

| Sistema | Comandos |
|---|---|
| **Windows** | `winget install --id Gyan.FFmpeg --exact` e `winget install --id DenoLand.Deno --exact` (feche e reabra o terminal depois) |
| **macOS** | `brew install python ffmpeg deno` |
| **Ubuntu/Debian** | `sudo apt install python3 python3-venv ffmpeg` e instale o Deno: `curl -fsSL https://deno.land/install.sh \| sh` |

### 1.2 Ambiente Python
Dentro da pasta `shorts-factory/`:

```bash
python -m venv .venv
```

Ative o ambiente. No Windows (PowerShell):

```bash
.venv\Scripts\Activate.ps1
```

No macOS/Linux:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

### 1.3 Chaves (opcional)
```bash
cp config.env.example .env
```
No Windows use `copy config.env.example .env`. Abra o `.env` e preencha só o que for usar:

| Variável | Para quê |
|---|---|
| `ANTHROPIC_API_KEY` | Roteiros/ideias com Claude (modelo padrão `claude-opus-5-5`) |
| `OPENAI_API_KEY` | Roteiros/ideias com OpenAI (`OPENAI_MODEL`) |
| `GEMINI_API_KEY` | Roteiros/ideias com Gemini (chave grátis em aistudio.google.com) |
| `ELEVENLABS_API_KEY` | Voz premium com tempos por caractere (senão usa Edge-TTS) |
| `EDGE_VOICE` | Voz grátis; padrão `pt-BR-AntonioNeural` (grave, combina com "dark") |
| `HIGHLIGHT_COLOR` | Cor das palavras-chave do título (padrão teal `#19E3D3`) |
| `YTDLP_COOKIES` / `YTDLP_COOKIES_BROWSER` | Cookies se o YouTube pedir verificação anti-robô |

### 1.4 Conferir tudo
```bash
python main.py verificar
```

---

## 2. Teste rápido (primeiro Short em minutos)

**Modelo B (animado), funciona offline com roteiro embutido + voz grátis:**
```bash
python main.py animado --tema "Ponto Nemo"
```

**Modelo A (ranking) com clipes de teste gerados pelo FFmpeg (sem internet):**
```bash
python main.py demo
```
```bash
python main.py ranking --clipes-dir input/demo --titulo "TOP 5 *CLIPES* MAIS | *HIPNÓTICOS* DA INTERNET"
```

Os vídeos saem em `output/`.

**Menu interativo** (escolha "Gerar Vídeo de Ranking" ou "Gerar Vídeo Animado"):
```bash
python main.py
```

---

## 3. Modelo A: Shorts de Ranking

```bash
python main.py ranking --tema "defesas impossíveis de goleiro" --top 5
```

Fluxo:
1. **Ideia**: sem `--tema`, a IA sugere um ranking viral (ou sorteia da biblioteca embutida).
2. **Clipes**: três fontes possíveis:
   - busca automática no YouTube (`--busca "best goalkeeper saves shorts"`), pegando os **mais vistos** e curtos;
   - seus links: `--urls URL1 URL2 …` ou `--urls-arquivo links.txt` (YouTube, Shorts, TikTok, Instagram…; o **1º link é o #1**);
   - uma pasta: `--clipes-dir minha_pasta` (ordem alfabética = #1, #2…).
3. **9:16**: clipes horizontais/quadrados ficam centralizados sobre um fundo desfocado; verticais ocupam a tela toda (`--fundo blur|cheio|preto`).
4. **Título em duas linhas**: marque as palavras-chave com `*asteriscos*` e, se quiser, a quebra com `|`:
   `--titulo "TOP 5 *GOLS* MAIS | *IMPOSSÍVEIS* DA HISTÓRIA"`. Sem marcação, o sistema escolhe as palavras mais fortes e equilibra as duas linhas sozinho. A fonte encolhe até caber.
5. **Ordem personalizada (Custom Playback Order)**: por padrão é embaralhada, evita números vizinhos em sequência e termina **sempre no #1** (ex.: `#4 → #2 → #5 → #3 → #1`). Para fixar a sua ordem: `--ordem 3,5,2,4,1`. Ela precisa terminar em 1.
6. **Legendas por clipe**: a IA escreve rótulos curtos ("O DRIBLE IMPOSSÍVEL"); sem IA, usa o título do clipe limpo. Para definir as suas: `--legendas "SALTO INSANO|DEFESA ÉPICA|…"` (#1 primeiro).
7. O placar 1…N vai sendo revelado conforme cada clipe aparece; a posição atual acende em teal e uma faixa "#N + legenda" entra com fade.
8. Cada clipe usa o **trecho mais intenso** (pelo volume do áudio), até `--max-seg` segundos (o #1 ganha 25% a mais).

Arquivos gerados: `output/ranking_*.mp4`, `*.json` (plano completo) e `*_publicacao.txt` (título, descrição, hashtags e créditos dos clipes).

> ⚠️ **Direitos autorais:** use clipes com licença, permissão ou dentro das regras de uso justo da sua região, e credite os autores (o arquivo `_publicacao.txt` já lista os links).

---

## 4. Modelo B: Shorts Animados (papel 2.5D)

```bash
python main.py animado --tema "o som mais alto da história" --duracao 45
```

Fluxo:
1. **Roteiro magnético** (IA): gancho direto em até 14 palavras (sem "olá" nem "neste vídeo"), 4–7 cenas curtas com viradas, fechamento marcante que volta ao gancho. Cada cena já vem com cenário, objeto, emoção do personagem, movimento de câmera e destaque na tela.
2. **Narração**: ElevenLabs (se tiver chave) → Edge-TTS (grátis) → espeak → silêncio. Os tempos de **cada palavra** são alinhados ao roteiro.
3. **Animação por código** (`modules/animator.py`), quadro a quadro:
   - peças de papel com **contorno preto**, gradiente de luz, bisel claro/escuro, oclusão nas bordas, textura de papel e **sombra projetada** (aparência 3D em personagens chapados 2D);
   - 8 cenários em camadas com paralaxe: `oceano, espaco, floresta, cidade, deserto, montanha, vulcao, abismo`;
   - 14 objetos: `planeta, lua, navio, olho, interrogacao, caveira, relogio, moeda, raio, alerta, piramide, foguete, cadeado, bussola`;
   - personagem narrador com 6 emoções (`neutro, surpreso, assustado, pensativo, feliz, serio`), piscadas e **boca sincronizada com o volume da voz**;
   - câmera contínua (`zoom_in, zoom_out, pan_esquerda, pan_direita, subir, descer, orbita, tremor`), "punch-in" a cada cena e transição *whip pan*;
   - partículas (estrelas, brasas, neve, areia, poeira), vinheta e granulação;
   - legendas palavra a palavra com a palavra falada em destaque.
4. **Áudio**: trilha dark (drone, vento, batida de coração, sinos) e efeitos (impacto no gancho, whoosh nas transições), **todos gerados por código**, sem problema de direitos autorais. A trilha abaixa sozinha quando a voz fala (ducking).
5. **Montagem** com MoviePy (H.264 + AAC, 30 fps).

Sem chave de IA, os temas embutidos são: *Ponto Nemo, Krakatoa, Betelgeuse, 1816: o ano sem verão, Pripyat*.

**Usar o seu próprio roteiro:**
- `.txt` com texto corrido: `python main.py animado --roteiro meu_roteiro.txt` (as frases viram cenas e os visuais são escolhidos pelas palavras do texto);
- `.json` no formato da fábrica (edite o `roteiro.json` de um vídeo anterior e gere de novo): `python main.py animado --roteiro output/animado_.../roteiro.json`.

Arquivos gerados: `output/animado_*.mp4` + pasta com `roteiro.json`, `narracao.mp3`, `narracao_tempos.json`, `audio_final.wav`, `legendas.srt`, `capa.jpg` e `publicacao.txt`.

---

## 5. 🤖 Agente autônomo (pensa, cria e publica sozinho)

```bash
python main.py agente
```

O que acontece em cada execução (tudo automático):

| # | Etapa | Como |
|---|---|---|
| 1 | **Aprende com o canal** | lê as views dos Shorts que ele já publicou |
| 2 | **Pesquisa tendências** | títulos e views dos Shorts que mais performam no nicho (yt-dlp) |
| 3 | **Gera 6 ideias** | cruza tendências, o próprio desempenho e os temas já feitos (não repete) |
| 4 | **Escolhe a melhor** | dá notas de curiosidade, potencial visual, solidez dos fatos e originalidade |
| 5 | **Escreve o roteiro** | estrutura magnética + o que mostrar em cada cena |
| 6 | **Autocrítica** | um "editor de retenção" dá nota; abaixo de `AGENTE_NOTA_MINIMA` ele reescreve (até 2×) |
| 7 | **Narra** | Edge-TTS grátis (ou ElevenLabs), com tempo de cada palavra |
| 8 | **Busca mídia grátis** | Pixabay (vídeos HD/4K, inclusive verticais, e fotos), Wikimedia (inclusive fotos reais do próprio caso), NASA, IA opcional — todas as fontes e cenas **em paralelo**; a IA **olha** os candidatos e recusa mapas, marcas d'água e anacronismos |
| 9 | **Renderiza** | câmera sobre a mídia, cor cinematográfica, legendas palavra a palavra, trilha e efeitos |
| 10 | **Revisa e se corrige** | a IA inspeciona 6 quadros do vídeo pronto; se reprovar, troca a mídia das cenas com problema, renderiza e revisa de novo. Se ainda assim reprovar, **não publica** (fica como rascunho) |
| 11 | **Publica** | título, descrição com créditos, tags e capa → YouTube |

Tudo fica salvo em `output/agente_*/` (roteiro, notas, revisão, publicação) e o histórico em `output/agente/memoria.json`.

### 5.1 O que configurar (uma vez, tudo grátis)

| Item | Para quê | Onde |
|---|---|---|
| `GEMINI_API_KEY` | **obrigatório**: o "cérebro" (e a visão) do agente | aistudio.google.com/apikey |
| `PIXABAY_API_KEY` | **recomendado**: vídeos reais HD/4K (inclusive verticais) e fotos, sem marca d'água | pixabay.com/api/docs |
| YouTube OAuth | publicar sozinho | passo a passo abaixo |
| `GROQ_API_KEY` | opcional: segundo cérebro grátis quando o Gemini está sobrecarregado | console.groq.com |
| `HIGGSFIELD_API_KEY_ID/SECRET` | opcional e **pago**: imagens de IA de alta qualidade em 9:16 e, com `HIGGSFIELD_ANIMAR=true`, cenas animadas em vídeo (Kling) | console.higgsfield.ai |
| `CLOUDFLARE_*` | opcional: imagens por IA (FLUX) na cota grátis diária | dash.cloudflare.com → Workers AI |
| `CONTATO_UA` | opcional: seu e-mail no User-Agent; a Wikimedia bloqueia menos | — |

Sem Pixabay o agente usa só fotos da Wikimedia/NASA (funciona, mas com menos variedade). Se encontrar pouca mídia boa,
ele cai automaticamente para a animação em papel 2.5D.

### 5.2 Visual com IA: Higgsfield (opcional, pago)
A API da Higgsfield não tem créditos grátis (os grátis do site não valem para a API), mas as imagens são baratas:

| Configuração | O que muda | Custo aproximado por Short (8 cenas) |
|---|---|---|
| Só Pixabay/Wikimedia (padrão) | mídia real grátis | US$ 0 |
| `VISUAL_MODO=auto` + Higgsfield | IA só nas cenas sem mídia real boa | poucos centavos |
| `VISUAL_MODO=ia` + Higgsfield | IA em todas as cenas, com um estilo visual único | ~US$ 0,03–0,05 |
| `VISUAL_MODO=ia` + `HIGGSFIELD_ANIMAR=true` | cada cena vira um vídeo de 5 s (Kling 2.5) | ~US$ 1,70 |

Preços da tabela pública da Higgsfield (Soul ~US$ 0,003/imagem; Kling 2.5 ~US$ 0,042/s); confira os valores atuais
em console.higgsfield.ai. A recarga do saldo é manual e o gasto para em zero. O agente confere cada imagem gerada
com a IA de visão e gera outra se ela não combinar com a fala.

*OpenArt e Dare (trydare.com) foram avaliados: o OpenArt não tem API pública (só site e MCP, com assinatura) e o Dare
está em beta, com acesso por MCP e créditos sem preço público. Por isso o agente usa a API oficial da Higgsfield.*

### 5.3 Publicação automática no YouTube (uma vez)
1. Acesse console.cloud.google.com → crie um projeto → **APIs e serviços → Biblioteca** → ative **YouTube Data API v3**.
2. **Tela de consentimento OAuth** → tipo *Externo* → preencha o básico → em **Status de publicação** clique em
   **Publicar app** ("Em produção"). Em modo "Teste" o login expira a cada 7 dias.
3. **Credenciais → Criar credenciais → ID do cliente OAuth → App para computador** → baixe o JSON e salve como
   `credenciais/client_secret.json` (dentro da pasta do projeto).
4. Rode uma vez:
   ```bash
   python main.py youtube-login
   ```
   O navegador abre; escolha o canal. Se aparecer "o Google não verificou este app", clique em *Avançado → Acessar*
   (o app é seu). O acesso fica salvo em `credenciais/youtube_token.json` e é renovado sozinho.

> ⚠️ **Regra do YouTube:** vídeos enviados pela API por projetos **ainda não auditados** ficam **privados**. Para o agente
> publicar como **público**, peça a auditoria gratuita da API no formulário "YouTube API Services – Audit and Quota
> Extension" (support.google.com/youtube/contact/yt_api_form). Até lá, os vídeos sobem privados e você pode revisá-los no
> YouTube Studio.

### 5.4 Rodar sozinho todo dia (como no n8n)

**Recomendado: ativar no PC principal com um comando.** O script confere as chaves, liga o YouTube (abre o navegador
uma vez) e agenda o agente nos horários de `AGENTE_HORARIOS` (padrão 10:00 e 19:00). No Windows usa o Agendador de
Tarefas (se o PC estiver desligado à hora marcada, corre quando ligar); no macOS/Linux usa o cron.
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\ativar-agente.ps1 -Testar
```
```bash
bash scripts/ativar-agente.sh --testar
```
`-Testar`/`--testar` gera um Short sem publicar antes de agendar. Para desligar: `-Desativar`/`--desativar`.
O registo fica em `output/agente.log`.

**Opção A, agendador embutido** (deixe o terminal aberto ou rode como serviço):
```bash
python main.py agente --agendar 10:00,19:00
```

**Opção B, Agendador de Tarefas do Windows** (roda mesmo sem terminal aberto):
```bash
schtasks /create /tn "AgenteShorts" /sc daily /st 10:00 /tr "C:\caminho\shorts-factory\.venv\Scripts\python.exe C:\caminho\shorts-factory\main.py agente"
```

**Opção C, cron (Linux/macOS)**, com `crontab -e`:
```
0 10,19 * * * cd /caminho/shorts-factory && .venv/bin/python main.py agente >> output/agente.log 2>&1
```

**Opção D, n8n:** importe `n8n/agente-shorts.json` (Schedule Trigger → Execute Command) e troque `/CAMINHO/PARA` pela
pasta do projeto. No n8n 2.x o nó *Execute Command* vem desativado; libere-o com a variável `NODES_EXCLUDE=[]`.

Outras opções do agente: `--nicho "..."`, `--tema "..."` (força um tema), `--quantidade 2`, `--duracao 40`,
`--privacidade unlisted`, `--nao-publicar` (só gera). Também está no menu (opções 6, 7 e 8).

### 5.5 ☁️ Rodar na nuvem, sem PC ligado (GitHub Actions, grátis)
O projeto já vem com o workflow `.github/workflows/agente-shorts.yml`: o GitHub executa o agente nos horários
marcados (como o "Schedule Trigger" do n8n), publica no YouTube e guarda a memória do agente em `estado/memoria.json`.

**1. Suba o projeto para um repositório PRIVADO no GitHub** (crie o repositório vazio em github.com/new):
```bash
git init && git add . && git commit -m "Shorts Factory"
```
```bash
git branch -M main && git remote add origin https://github.com/SEU_USUARIO/shorts-factory.git && git push -u origin main
```
O `.gitignore` já impede que `.env`, `credenciais/` e os vídeos sejam enviados.

**2. Conecte o YouTube no seu PC** (uma vez; gera `credenciais/youtube_token.json`):
```bash
python main.py youtube-login
```

**3. Envie as chaves para os Segredos do GitHub** com o GitHub CLI (cli.github.com), que lê o seu `.env` e o token:
```bash
gh auth login
```
```bash
python main.py nuvem
```
Sem o GitHub CLI, cadastre pelo site em **Settings → Secrets and variables → Actions → New repository secret**:
`GEMINI_API_KEY`, `PIXABAY_API_KEY`, `YOUTUBE_TOKEN_JSON` (cole o conteúdo de `credenciais/youtube_token.json`) e,
se usar, `GROQ_API_KEY`, `HIGGSFIELD_API_KEY_ID`, `HIGGSFIELD_API_KEY_SECRET`. Em **Variables** (opcional):
`AGENTE_NICHO`, `VISUAL_MODO`, `YOUTUBE_PRIVACIDADE`, `EDGE_VOICE`, `IDIOMA`.

**4. Teste:** aba **Actions** → **Agente de Shorts** → **Run workflow** (desmarque "Publicar" no primeiro teste).
O vídeo fica em **Artifacts** dessa execução por 14 dias. Se uma execução falhar, o GitHub manda e-mail.

**5. Horários:** o agendamento do workflow vem **desligado**, porque o agente corre no PC principal (seção 5.4).
Para passar para a nuvem, desligue-o no PC (`ativar-agente --desativar`) e tire o `#` das linhas `schedule:` e `cron`
do workflow; nunca deixe os dois ligados, senão cada Short sai a dobrar. O `cron` usa UTC (`0 10,19 * * *` = 10h e 19h
UTC; em Portugal é a mesma hora no inverno e 1 hora a mais no verão; no Brasil, 3 horas a menos).

Limites do plano grátis: repositórios privados têm 2.000 minutos/mês de Actions e cada Short leva cerca de 10–20 min,
o que dá folga para 2 vídeos por dia. Nos horários de pico o GitHub pode atrasar o início alguns minutos.
Quer usar o n8n mesmo assim? Um nó **HTTP Request** do n8n pode disparar este workflow pela API do GitHub
(`POST /repos/SEU_USUARIO/shorts-factory/actions/workflows/agente-shorts.yml/dispatches`, corpo `{"ref":"main"}`, com
um token do GitHub), e o n8n vira só o "relógio".

### 5.6 Vários canais (perfis) e o formato explicativo
Cada canal é um perfil em `canais/<nome>.env`, aplicado por cima do `.env`: tema, formato, duração, voz, memória
(`estado/memoria_<nome>.json`) e token do YouTube próprios. O Olho do Mistério é o padrão (`canais/misterio.env`).
O perfil `canais/explica.env` usa o **formato explicativo** (`AGENTE_FORMATO=explicativo`): Shorts de 60–80 s que
respondem perguntas que todo mundo faz ("dá pra ir a pé do Brasil ao Japão?", "como cada país escreve kkkk?"),
com uma das três imagens em cada cena:
- **mapa animado** (`modules/mapas.py`): satélite NASA Blue Marble, países e estados que acendem (com cor ou bandeira),
  rotas que se desenham, alfinetes e balões, com a câmera voando de cena em cena. Grátis e sem chave;
- **ilustração de IA** num estilo 3D fixo (`VISUAL_ESTILO`), com etiquetas que apontam as partes. Precisa das chaves
  grátis `CLOUDFLARE_ACCOUNT_ID` e `CLOUDFLARE_API_TOKEN`; sem elas, essas cenas usam foto/vídeo real;
- **foto/vídeo real** dos bancos grátis, como no outro canal.

Para ligar um canal novo: crie o canal no YouTube e depois corra
```bash
python main.py --canal explica youtube-login
```
```bash
python scripts/ligar-nuvem.py --canal explica --so-token
```
O primeiro comando conecta o canal; escolha no navegador o canal certo. O segundo guarda o token no segredo
`YOUTUBE_TOKEN_JSON_EXPLICA`. Na nuvem, cada `cron` do workflow é de um canal: `50 9,18` é o Olho do Mistério e
`20 10,19` é o explicativo. Enquanto o canal não tiver token, os horários dele terminam em segundos, sem gastar minutos.
Para testar no PC sem publicar: `python main.py --canal explica agente --nao-publicar`.

### 5.7 Limites (planos grátis)
- **Gemini grátis:** cotas diárias por modelo e picos de sobrecarga (erro 503). O agente troca de modelo, espera e tenta de
  novo; no modo agendado, uma execução que falhar é repetida 30 min depois. Uma `GROQ_API_KEY` deixa tudo mais estável.
- **YouTube API:** 10.000 unidades/dia **por projeto do Google Cloud** (os canais que usam o mesmo
  `client_secret.json` partilham a cota); cada envio custa ~1.600 e as legendas ~400, ou seja, **até ~5 Shorts por dia**.
- **GitHub Actions:** com 2 canais a 2 vídeos por dia são ~1.300–1.500 dos 2.000 minutos grátis por mês.
- **Pixabay:** 100 requisições/minuto; as respostas ficam em cache por 24 h (regra da API), então sobra muito.
- **Monetização:** o YouTube não monetiza conteúdo "repetitivo ou produzido em massa". Varie temas e formatos e revise os
  vídeos de vez em quando; o agente ajuda, mas o canal é seu.

## 6. O que veio do benchmarking (7 repositórios de referência)

| Repositório | O que fazia de melhor | O que foi integrado aqui |
|---|---|---|
| **howznguyen/shorts-kit** | Regras de canal medidas (SOUL.md): zonas seguras, legendas, loudness, fatos verificados | Legendas dentro da zona segura dos Shorts (≈80% da largura, longe dos botões); áudio final em **−14 LUFS / −1,5 dBTP** (duas passagens); ponto final para pausas na voz; fontes dos fatos na descrição |
| **eat-pray-ai/yutu** | CLI/MCP completo da YouTube Data API | Token do YouTube por variável (JSON ou base64), `notifySubscribers`, **envio das legendas (.srt)** e **inclusão em playlist** após publicar |
| **adityaarsharma/youtube-marketing-skills** | Playbooks de SEO e retenção de Shorts | Título com a palavra-chave nos 40 primeiros caracteres, palavra-chave nos 150 primeiros da descrição, 5–8 tags (≤30 caracteres), texto na tela no 1º quadro (para quem assiste sem som), final que puxa o *loop* |
| **Jakeschincariol/youtube-agent-skill** | 21 fórmulas de gancho + `hookscore.py` (nota pelo elo mais fraco) e lint de título | `modules/qualidade.py`: nota do gancho em português; a IA escreve 4 ganchos alternativos com fórmulas diferentes e o agente fica com o de maior nota; no máximo 2 palavras em MAIÚSCULAS no título |
| **Yashvi-Vekariya/ai-youtube-shorts-automation** | Pipeline grátis com checagem de qualidade do roteiro e Pixabay de reserva | Checagem automática antes da crítica da IA (abertura fraca, enchimento, frases longas, CTA fora do fim) e o uso da API de vídeos do Pixabay (`video_type=film`) |
| **ww-w-ai/super-video-agent** | Render em vários *workers*, legendas que nunca deixam uma palavra sozinha | Render em paralelo (≈2,7× mais rápido com 4 núcleos) e blocos de legenda sem palavra solta |
| **Feramalho-CTR/youtube-agente-infantil** (AgentTube) | *Checkpoints* de geração, travas de segurança antes de publicar, fala limpa | Retomada de uma execução que falhou (reaproveita roteiro e voz), limpeza da fala (sem colchetes, links, emojis) |

Ficaram de fora, de propósito: tendências do Reddit (bloqueia acesso de servidores), Remotion/Three.js (exigiriam
Node e GPU) e parallax de foto com mapa de profundidade (exigiria um modelo de IA local pesado).

## 7. Outros comandos

| Comando | O que faz |
|---|---|
| `python main.py ideias --modelo ranking --nicho futebol` | Lista ideias de ranking (título com destaques + busca) |
| `python main.py ideias --modelo animado` | Lista temas de curiosidades dark |
| `python main.py formatar video.mp4 --fundo blur` | Converte qualquer vídeo para 9:16 |
| `python main.py demo` | Gera clipes de teste com o FFmpeg em `input/demo` |
| `python main.py nuvem` | Envia chaves e token do YouTube para os Segredos do GitHub (agente na nuvem) |
| `python main.py -v …` | Logs detalhados |

---

## 8. Estrutura

```
shorts-factory/
├── main.py                 # CLI + menu interativo
├── modules/
│   ├── research.py         # ideias virais, títulos, legendas e roteiros (IA + biblioteca offline)
│   ├── downloader.py       # busca/download com yt-dlp, pasta local, clipes demo
│   ├── editor.py           # Modelo A: 9:16, título em 2 linhas, placar, ordem embaralhada, concatenação
│   ├── animator.py         # Modelo B: motor de animação 2.5D em papel + gravação com MoviePy
│   ├── voice.py            # TTS (ElevenLabs / Edge-TTS / espeak) com tempos por palavra
│   ├── sound.py            # trilha dark, whoosh, impacto, mixagem com ducking, lip-sync
│   ├── textfx.py           # fontes, título com destaques, legendas dinâmicas
│   ├── llm.py              # Claude (SDK oficial), OpenAI e Gemini, com reserva automática
│   ├── pipeline.py         # orquestra os dois modelos
│   ├── agent.py            # 🤖 agente autônomo: pesquisa, ideias, autocrítica, revisão visual, memória
│   ├── explicativo.py      # formato explicativo: mapa / ilustração / foto por cena, etiquetas, trilha leve
│   ├── mapas.py            # mapas animados: satélite NASA, países acesos, rotas, alfinetes, balões
│   ├── media.py            # mídia grátis: Pixabay, Wikimedia, NASA, IA (Higgsfield/Cloudflare), com créditos
│   ├── qualidade.py        # checagens rápidas sem IA: nota do gancho, roteiro, título e tags
│   ├── render.py           # renderização em paralelo (um trecho por núcleo do processador)
│   ├── cinematic.py        # render cinematográfico sobre vídeos/fotos reais
│   ├── youtube.py          # login OAuth, publicação e estatísticas do canal
│   ├── scheduler.py        # execução em horários (como o Schedule Trigger do n8n)
│   ├── config.py           # leitura do .env
│   └── logger.py           # logs coloridos
├── .github/workflows/agente-shorts.yml  # agente na nuvem (GitHub Actions)
├── estado/memoria.json     # memória do agente quando roda na nuvem
├── n8n/agente-shorts.json  # workflow pronto para importar no n8n
├── assets/fonts/           # Anton (licença OFL); coloque outras .ttf aqui se quiser
├── assets/music/           # suas trilhas (opcional, use --musica)
├── input/  output/  cache/
├── config.env.example
└── requirements.txt
```

---

## 9. Problemas comuns

| Sintoma | Solução |
|---|---|
| `FFmpeg não encontrado` | Instale o FFmpeg (seção 1.1) e reabra o terminal |
| YouTube: "confirme que você não é um robô" / HTTP 429 | Rode no seu computador (não em servidor/VPN), atualize o yt-dlp (`pip install -U yt-dlp`) ou use `YTDLP_COOKIES_BROWSER=chrome` no `.env` |
| `Edge-TTS não devolveu áudio` | Precisa de internet; atrás de proxy, defina `SHORTS_PROXY=http://host:porta` |
| Roteiro da IA falhou | O sistema cai para o próximo provedor e depois para o modo offline; confira as chaves com `python main.py verificar` |
| Agente: "A IA não conseguiu gerar ideias agora" | O Gemini grátis está sobrecarregado; o agendador tenta de novo em 30 min. Adicione `GROQ_API_KEY` como reserva |
| Agente: vídeo subiu como privado | Projeto da API ainda não auditado pelo YouTube (seção 5.3) |
| `YouTube não conectado` | Rode `python main.py youtube-login` (precisa do `credenciais/client_secret.json`) |
| Renderização lenta | É normal: o Modelo B desenha cada quadro em Python (≈ 0,1 s por quadro, 2–3 min para 45 s). Os layouts foram ajustados para 1080×1920; outras resoluções não foram testadas |
