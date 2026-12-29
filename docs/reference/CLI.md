# Comandos da CLI

Referência gerada pelo parser do TensX.
Consulte também `tensx COMANDO --help` e [operações administrativas](ADMIN_OPERATIONS.md).

## `tensx`

Motor nativo TensX em Rust + CUDA (BF16 reversível sem perdas)

Subcomandos

`chat`, `capabilities`, `architectures`, `model-plan`, `component`, `admin`, `mcp`, `service`, `doctor`, `compile`, `verify`, `restore`, `inspect`, `run`, `bench`, `serve`, `studio`, `agent`, `ide-config`

## `tensx chat`

Conversa pela API compartilhada do servidor TensX

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--url` | Não | `http://127.0.0.1:11434` |  |
| `--model` | Não | `auto` |  |
| `--prompt` | Não | `—` | Pergunta. Sem esta opção, lê a entrada padrão |
| `--think` | Não | `—` | Solicita raciocínio quando suportado |
| `--no-think` | Não | `—` |  |
| `--json` | Não | `—` | Emite os eventos JSON recebidos |

## `tensx capabilities`

Descreve comandos e operações administrativas em JSON para automação

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--json` | Não | `—` | Emite a referência em JSON, formato padrão deste comando |

## `tensx architectures`

Lista arquiteturas nativas ou verifica o model_type de um config.json

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--config` | Não | `—` | Configuração de origem para avaliar a compatibilidade |
| `--json` | Não | `—` | Emite JSON, formato padrão deste comando |

## `tensx model-plan`

Inspeciona um checkpoint local e informa requisitos de integração

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `SOURCE` | Sim | `—` | Checkpoint Safetensors local ou pacote TensX |
| `--headers` | Não | `—` | Lê também os cabeçalhos dos shards para contar tipos numéricos |

## `tensx component`

Gerencia componentes opcionais do produto

Subcomandos

`install`, `remove`, `list`, `export`

## `tensx component install`

Instala o Studio embutido ou um HTML exportado de origem confiável

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `COMPONENT` | Sim | `—` | Nome do componente, atualmente studio |
| `--source` | Não | `—` | HTML exportado por um binário da mesma versão |
| `--sha256` | Não | `—` | SHA-256 esperado do HTML de origem |

## `tensx component remove`

Remove o componente Studio sem alterar modelos

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `COMPONENT` | Sim | `—` | Nome do componente, atualmente studio |

## `tensx component list`

Lista componentes e seu estado

## `tensx component export`

Exporta o HTML do Studio para instalação em um host headless

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `COMPONENT` | Sim | `—` | Nome do componente, atualmente studio |
| `--output` | Sim | `—` | Caminho de saída do HTML |

## `tensx admin`

Administração do servidor por operações compartilhadas com o Studio

Subcomandos

`list`, `openapi`, `describe`, `terminal`, `call`

## `tensx admin list`

Lista as operações disponíveis e seus caminhos

## `tensx admin openapi`

Exibe a especificação OpenAPI em JSON

## `tensx admin describe`

Descreve os parâmetros de uma operação em JSON

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `OPERATION` | Sim | `—` |  |

## `tensx admin terminal`

Conecta ao terminal PTY existente. Ctrl+] encerra a conexão

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `ID` | Sim | `—` |  |
| `--url` | Não | `http://127.0.0.1:11434` |  |

## `tensx admin call`

Executa uma operação. A entrada contém path, query e body

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `OPERATION` | Sim | `—` |  |
| `--url` | Não | `http://127.0.0.1:11434` |  |
| `--input` | Não | `{}` | JSON ou - para ler stdin |

## `tensx mcp`

Servidor MCP nativo via stdin/stdout (JSON-RPC)

Subcomandos

`serve`

## `tensx mcp serve`

Servidor MCP stdio. Por padrão, expõe apenas diagnósticos selecionados

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--url` | Não | `http://127.0.0.1:11434` |  |
| `--allow` | Não | `—` | Autoriza uma operação adicional. Repita a opção para outras operações |
| `--no-default-tools` | Não | `—` |  |

## `tensx service`

Gerencia o serviço de inferência e administração em segundo plano

Subcomandos

`configure`, `show`, `install`, `uninstall`, `start`, `stop`, `restart`, `status`, `enable`, `disable`, `logs`, `run`

## `tensx service configure`

Salva uma configuração JSON de serviço. Use - para stdin

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--file` | Sim | `—` |  |

## `tensx service show`

Exibe a configuração sem a chave

## `tensx service install`



## `tensx service uninstall`



## `tensx service start`



## `tensx service stop`



## `tensx service restart`



## `tensx service status`



## `tensx service enable`



## `tensx service disable`



## `tensx service logs`



| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--lines` | Não | `100` |  |

## `tensx service run`

Executa a configuração persistida em primeiro plano

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--config` | Não | `—` |  |
| `--log` | Não | `—` |  |

## `tensx doctor`

Diagnóstico local do executável e dos componentes

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--json` | Não | `—` | Emite o diagnóstico em JSON, formato padrão deste comando |

## `tensx compile`

Compila um checkpoint Safetensors (único ou sharded, denso ou MoE) para .tensx v1 em paralelo (Rust + rayon)

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `SOURCE` | Sim | `—` | Diretório ou arquivo Safetensors de origem |
| `DEST` | Sim | `—` | Destino do pacote .tensx |
| `--model-id` | Não | `—` | Identificador do modelo no manifesto |
| `--revision` | Não | `—` | Revisão da origem registrada no manifesto |
| `--license` | Não | `—` | Licença registrada no manifesto |
| `--require-supported` | Não | `—` | Exige arquitetura registrada antes de compilar. Requer diretório com config.json |

## `tensx verify`

Verifica integridade SHA-256 (100% byte-a-byte) de todos os shards, tensores e recursos de um .tensx

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `BUNDLE` | Sim | `—` | Pacote .tensx a verificar |

## `tensx restore`

Restaura um pacote .tensx de volta para os arquivos Safetensors originais (100% SHA-256)

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `BUNDLE` | Sim | `—` | Pacote .tensx de origem |
| `DEST` | Sim | `—` | Diretório de destino dos Safetensors |

## `tensx inspect`

Inspeciona manifesto, tensores e taxa de compressão de um pacote .tensx

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `BUNDLE` | Sim | `—` | Pacote .tensx a inspecionar |

## `tensx run`

Executa geração de texto em streaming direto na GPU via Rust + CUDA

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `BUNDLE` | Sim | `—` | Pacote .tensx para inferência |
| `--prompt` | Não | `Explique como funciona a memória de um computador.` | Texto de entrada para geração |
| `--tokens` | Não | `128` | Limite de tokens gerados |
| `--max-seq` | Não | `4096` | Limite de sequência do modelo |
| `--verify` | Não | `—` | Verifica a integridade do pacote ao carregar |
| `--no-graph` | Não | `—` | Desativa o uso de CUDA Graph |
| `--no-stop-eos` | Não | `—` | Continua a geração após o token de fim |
| `--print-ids` | Não | `—` | Exibe os IDs dos tokens gerados |
| `--spec-k` | Não | `0` | Quantidade de tokens propostos por etapa especulativa |
| `--expert-cache` | Não | `1200` | Número de slots do cache de especialistas na GPU |
| `--prewarm` | Não | `—` | Pré-aquece o cache de especialistas na RAM. Pode consumir muita memória |
| `--temperature` | Não | `0` | Temperatura de amostragem. Zero usa geração gulosa |
| `--top-p` | Não | `1` | Limite de probabilidade acumulada da amostragem |
| `--top-k` | Não | `0` | Limite de candidatos da amostragem. Zero desativa o limite |
| `--min-p` | Não | `0` | Probabilidade mínima relativa ao candidato mais provável |
| `--presence-penalty` | Não | `0` | Penalidade por tokens já presentes |
| `--repetition-penalty` | Não | `1` | Fator de penalidade de repetição |
| `--seed` | Não | `42` | Semente da amostragem |
| `--image` | Não | `—` | Caminho da imagem de entrada para modelos com visão |

## `tensx bench`

Mede velocidade (TTFT, tok/s, p95) e VRAM real no motor Rust + CUDA

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `BUNDLE` | Sim | `—` | Pacote .tensx usado no benchmark |
| `--length` | Não | `2048` | Comprimento do contexto de entrada |
| `--tokens` | Não | `256` | Quantidade de tokens por medição |
| `--warmups` | Não | `3` | Número de execuções de aquecimento |
| `--repeats` | Não | `10` | Número de repetições medidas |
| `--verify` | Não | `—` | Verifica a integridade do pacote ao carregar |
| `--no-graph` | Não | `—` | Desativa CUDA Graph nas medições |
| `--spec-k` | Não | `0` | Quantidade de tokens especulativos por etapa |
| `--expert-cache` | Não | `1200` | Número de slots de especialistas no cache GPU do Qwen4 |
| `--prewarm` | Não | `—` | Prepara o cache de especialistas na RAM antes das medições do Qwen4 |
| `--output` | Não | `—` | Arquivo JSON de saída do relatório |

## `tensx serve`

Inicia servidor HTTP compatível com Ollama (/api/chat, /api/generate, /api/tags) e OpenAI (/v1/chat/completions)

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `BUNDLE` | Não | `—` | Caminho do pacote .tensx (opcional se `--models-dir` for informado) |
| `--models-dir` | Não | `—` | Diretório contendo múltiplos pacotes `.tensx` para servir sob demanda (troca automática pelo campo `model`) |
| `--host` | Não | `127.0.0.1` | Endereço de escuta. Fora de loopback exige chave de API |
| `--port` | Não | `11434` | Porta HTTP do servidor |
| `--max-seq` | Não | `16384` | Limite de sequência do modelo |
| `--name` | Não | `—` | Nome do modelo anunciado pela API |
| `--verify` | Não | `—` | Verifica a integridade do pacote ao carregar |
| `--spec-k` | Não | `0` | Quantidade de tokens especulativos por etapa |
| `--expert-cache` | Não | `1050` | Número de slots do cache de especialistas na GPU |
| `--prewarm` | Não | `—` | Pré-aquece o cache de especialistas na RAM. Pode consumir muita memória |
| `--api-key` | Não | `—` | Chave de API opcional (exige `Authorization: Bearer <chave>` ou `X-API-Key` em `/api/*` e `/v1/*`) |
| `--headless` | Não | `—` | Desativa a interface visual, preservando a administração e as APIs |
| `--inference-only` | Não | `—` | Expõe somente endpoints de inferência e desativa automações do Studio |
| `--max-queue` | Não | `8` | Limite máximo de requisições simultâneas na fila antes de retornar HTTP 503 |
| `--db-path` | Não | `—` | Caminho do banco SQLite local para histórico e imagens do TensX Studio (padrão: ~/.local/share/tensx/studio.db) |

## `tensx studio`

Abre o TensX Studio como janela desktop dedicada (inicia o servidor em segundo plano se necessário)

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--models-dir` | Não | `—` | Diretório contendo pacotes `.tensx` |
| `--port` | Não | `11434` | Porta do servidor usado pelo Studio |
| `--max-seq` | Não | `16384` | Limite de sequência ao iniciar o servidor |
| `--spec-k` | Não | `1` | Quantidade de tokens especulativos por etapa |
| `--expert-cache` | Não | `1050` | Número de slots do cache de especialistas na GPU |
| `--browser` | Não | `—` | Apenas abre no navegador padrão em vez de janela dedicada (--app) |

## `tensx agent`

Agente local estilo Codex com ferramentas de código, terminal, Chrome CDP e MCPs (interativo ou --prompt)

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--model` | Não | `—` | Nome do modelo TensX (padrão: modelo ativo no servidor, ex: qwen4-35b-a3b-tensx) |
| `--url` | Não | `http://127.0.0.1:11434` | URL do servidor TensX local |
| `--api-key` | Não | `—` | Chave de API opcional (ou defina TENSX_API_KEY / OPENAI_API_KEY) |
| `--approval` | Não | `ask` | Modo de aprovação: ask (mediador), workspace (auto-edita projeto) ou full (autônomo total) |
| `--cwd` | Não | `—` | Diretório raiz do workspace (padrão: diretório atual) |
| `--browser` | Não | `—` | Habilita ferramentas de controle do navegador Chrome visível (CDP + screenshots para Visão) |
| `--mcp-config` | Não | `—` | Caminho customizado do arquivo mcp.json (padrão: ~/.config/tensx/mcp.json) |
| `-p, --prompt` | Não | `—` | Executa uma única tarefa em modo não-interativo (omita para abrir REPL interativo) |
| `--resume` | Não | `—` | Retoma uma sessão local salva pelo agente |
| `--max-steps` | Não | `25` | Máximo de passos (turnos de ferramentas) por tarefa |
| `--require-tool` | Não | `—` | Exige uma chamada bem-sucedida desta ferramenta antes de gravar arquivos |
| `--tools` | Não | `—` | Limita as ferramentas oferecidas ao agente, separadas por vírgula |
| `--think` | Não | `true` | Ativa raciocínio interno (<think>) durante o planejamento |
| `--no-think` | Não | `—` | Desativa raciocínio interno (<think>) |
| `--temperature` | Não | `0.2` | Temperatura de geração |
| `--max-tokens` | Não | `2048` | Limite de tokens por turno do modelo |

## `tensx ide-config`

Gera configurações prontas para conectar o TensX em IDEs (VS Code Cline/Roo/Continue, Antigravity e MCPs)

| Argumento | Obrigatório | Padrão | Descrição |
| --- | --- | --- | --- |
| `--ide` | Não | `all` | IDE alvo: all, cline, roo, continue, codex, antigravity ou mcp |
| `--url` | Não | `http://127.0.0.1:11434` | URL do servidor TensX local |
| `--model` | Não | `—` | Nome do modelo padrão na configuração |
| `--write` | Não | `—` | Grava automaticamente a configuração suportada (ex: ~/.continue/config.yaml com backup) |
