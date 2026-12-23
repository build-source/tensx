# TensX Headless e TensX Studio

Consulte a [referência completa de comandos](COMMAND_REFERENCE.md) ou execute `tensx capabilities --json` para descoberta por agentes.

Para consultar famílias suportadas e integrar modelos, veja [Arquiteturas de modelos](EXTENSIBLE_MODELS.md).

O TensX tem um motor e um servidor de administração compartilhados. O perfil Headless é compilado sem os recursos HTML, CSS e JavaScript do Studio. O perfil Studio adiciona o componente visual. Ambos mantêm os mesmos pesos, formatos e caminhos de inferência.

## Seleção automática de modelos

No seletor do Studio, escolha **Automático**. O servidor classifica cada pedido localmente em rápido, equilibrado ou qualidade. Pedidos longos e tarefas de programação ou análise complexa podem receber o perfil de qualidade. Visão, ferramentas e Thinking solicitado exigem um modelo instalado que suporte esses recursos. Se nenhum for compatível, a solicitação retorna erro.

Sem configuração, a seleção usa o tamanho do pacote como aproximação de custo. O tamanho não garante qualidade ou velocidade. Para definir as escolhas, crie `auto-routing.json` no diretório de modelos, usando os nomes exibidos em `/api/tags`.

```json
{
  "fast": "nome-do-modelo-rapido",
  "balanced": "nome-do-modelo-equilibrado",
  "quality": "nome-do-modelo-mais-capaz"
}
```

Uma preferência ausente ou incompatível usa a seleção automática por tamanho entre os modelos elegíveis. O modelo efetivamente utilizado aparece nos detalhes da resposta do Studio e no campo `model` da API. A troca pode exigir recarregar pesos na GPU e aumentar a latência. O servidor mantém um modelo carregado por vez.

As APIs Ollama e OpenAI aceitam `"model":"auto"` em chat. A API Ollama também aceita o alias em geração de texto.

```bash
curl http://127.0.0.1:19473/api/chat -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Implemente uma árvore binária"}],"stream":false}'
```

O alias `auto` é reservado para o roteador. Apenas modelos com executor suportado e pacote instalado são candidatos, incluindo Qwen3, Qwen4 MoE, Ministral 3, Mistral 5 Nano, Kimi K2.6 e DeepSeek V4.1 Flash.

## Instalação Linux

A partir do código-fonte, com Rust e Cargo disponíveis

```bash
./install.sh --profile headless
./install.sh --profile studio
```

O perfil padrão é Studio. Para uma instalação isolada, use um prefixo absoluto.

```bash
./install.sh --profile headless --prefix /tmp/tensx-test
/tmp/tensx-test/bin/tensx doctor --json
```

No pacote portátil Headless, execute o instalador incluído. O arquivo `studio.html` distribuído no pacote permite instalar o componente posteriormente. Também é possível indicar um executável local com `--binary` e verificar seu hash com `--sha256`.

```bash
./install.sh --profile headless
tensx component install studio --source ./studio.html
tensx component remove studio
```

Um binário com Studio embutido também aceita `tensx component install studio` sem arquivo. Para transportar o componente a um binário Headless, exporte-o de um executável da mesma versão.

```bash
tensx component export studio --output studio.html
tensx component install studio --source studio.html --sha256 HASH_DO_ARQUIVO
```

Instale apenas HTML de origem confiável. O componente contém JavaScript executado no navegador. A instalação valida a versão declarada do componente e pode conferir o SHA-256 informado. Use hashes obtidos de uma origem confiável.

O atalho `tensx` fica em `PREFIX/bin`. Os arquivos gerenciados ficam em `PREFIX/lib/tensx` e `PREFIX/share/tensx`. A variável `TENSX_HOME` permite escolher outro diretório de componentes, configuração do serviço e logs. O instalador usa o diretório do prefixo.

## Instalação Windows

No PowerShell, a partir do repositório

```powershell
.\scripts\install-profile.ps1 -Profile headless
.\scripts\install-profile.ps1 -Profile studio
```

No pacote portátil Headless, execute `install-profile.ps1` no diretório extraído. O script usa o executável e o HTML incluídos quando disponíveis. Adicione o diretório `bin` do prefixo ao PATH. Use `-Binary`, `-Sha256`, `-StudioSource` e `-ServiceConfig` para instalações não interativas.

## Operação

```bash
tensx --help
tensx doctor --json
tensx component list
tensx serve --headless --models-dir /caminho/modelos
tensx admin list
tensx admin call health
tensx admin call ollama_tags
tensx admin call openai_models
tensx admin call stats
```

O servidor normal disponibiliza o Studio quando o componente está instalado. `serve --headless` desativa a página visual explicitamente e mantém a administração. `serve --inference-only` continua sendo o modo restrito de inferência existente, sem a administração. Esse último modo conserva seus requisitos próprios de chave e modelo.

## Modelos em discos Linux

O TensX pode montar volumes cadastrados automaticamente ao iniciar `tensx serve` ou `tensx studio`. Crie `model-storage.json` no diretório TensX (`~/.local/share/tensx` por padrão, ou `TENSX_HOME`). Informe o UUID da partição e o caminho relativo que contém os pacotes `.tensx`.

```json
{
  "volumes": [
    { "uuid": "UUID_DA_PARTICAO", "models_subdir": "tensx-development" }
  ]
}
```

Consulte o UUID com `lsblk -f`. No Linux, a montagem usa `udisksctl` sem interação de senha, em modo leitura e escrita por padrão (permitindo excluir modelos diretamente do volume). Para forçar montagem somente leitura, defina `"read_only": true` no item do volume. Volumes já montados são usados sem alterar suas opções. Os pacotes encontrados são vinculados à pasta de modelos configurada no servidor. Os arquivos originais permanecem no volume.

Se o disco estiver desconectado, `udisksctl` estiver indisponível ou a política negar a montagem, o TensX continua iniciando e registra o problema no log. Conecte o disco e reinicie o serviço ou abra o Studio novamente. A montagem automática é opt-in e não se aplica a `--inference-only` com bundle explícito.

O catálogo administrativo reutiliza os handlers HTTP do servidor. `admin list` mostra os nomes, métodos e caminhos disponíveis. Para operações com identificadores, forneça `path`. Parâmetros de consulta ficam em `query` e o corpo JSON em `body`. O argumento `--input -` lê o objeto JSON de stdin. Respostas em streaming são encaminhadas para stdout conforme chegam.

```bash
printf '%s\n' '{"body":{"model":"meu-modelo","messages":[{"role":"user","content":"Olá"}],"stream":true}}' |
  tensx admin call ollama_chat --input -
tensx admin call get_conversation --input '{"path":{"id":"conversa-1"}}'
tensx admin call list_conversations --input '{"query":{"limit":10}}'
tensx admin terminal ID_DA_SESSAO
```

Para uma busca web explícita, quando o servidor tiver acesso à internet

```bash
tensx admin call web_search --input '{"body":{"query":"previsão do tempo em São Paulo hoje"}}'
```

O terminal conecta a uma sessão criada por `pty_create`. Ctrl+] desconecta o cliente. Envie a operação `pty_kill` para encerrar a sessão no servidor. No Unix, o cliente tenta ativar modo raw com `stty`. No Windows, a entrada segue as configurações do terminal disponível.

Erros operacionais retornam código 1. Erros de argumentos do CLI retornam código 2. A saída de `admin call` reproduz o corpo HTTP, inclusive em falhas. Use o código de saída para detectar erros. A saída do MCP em stdout é reservada ao protocolo. Para acesso HTTP autenticado, defina `TENSX_API_KEY` no ambiente do cliente. URLs administrativas remotas exigem HTTPS e chave. HTTP é aceito apenas em loopback pelo cliente administrativo.

## Serviço por usuário

Crie um arquivo JSON de configuração em local protegido. Um exemplo está em [service.example.json](integrations/service.example.json). Campos omitidos usam valores padrão. O serviço pode iniciar sem modelo para administração do catálogo. Informe `bundle` ou `models_dir` para carregar modelos locais. A chave é opcional em loopback e obrigatória com pelo menos 24 caracteres para escuta fora dele.

```bash
tensx service configure --file service.json
tensx service show
tensx service install
tensx service enable
tensx service start
tensx service status
tensx service logs --lines 100
tensx service restart
tensx service stop
tensx service disable
tensx service uninstall
```

No Linux, o serviço usa systemd por usuário. No Windows, usa uma tarefa agendada no logon do usuário. `service run` executa a configuração em primeiro plano, sem exigir um gerenciador de serviços. `service show` omite o valor da chave. No Linux, o arquivo de configuração é gravado com permissão 0600. No Windows, proteja o diretório pelas ACLs do usuário. O log é local e deve ser rotacionado conforme a política do ambiente.

O Studio fica disponível quando o componente está instalado e `headless` não está definido como `true` na configuração do serviço. Instalar ou remover o componente não altera o modelo nem exige reiniciar o processo. Se o serviço foi configurado para sempre desativar a interface, altere a configuração e reinicie.

## Atualização e rollback

Pare o serviço antes de atualizar, especialmente no Windows, onde executáveis em uso podem ficar bloqueados. Execute novamente o instalador com o perfil e os arquivos da nova versão. O instalador guarda uma versão anterior do executável e dos componentes. A configuração, os modelos e os logs são preservados.

```bash
tensx service stop
./install.sh --profile headless --binary /caminho/novo/tensx
./install.sh --rollback
tensx service start
```

Se estiver migrando da instalação antiga, pare e desabilite o serviço legado antes de habilitar o novo. Os nomes das unidades são diferentes e a porta pode coincidir.

No Windows, use `install-profile.ps1 -Rollback`. A operação alterna com o backup disponível. Reinicie e verifique `service status` e `admin call health` após a atualização ou rollback. O rollback cobre o executável e os componentes, sem reverter alterações de dados ou configurações. Para desinstalar, remova primeiro o serviço e use `./install.sh --uninstall` ou `install-profile.ps1 -Uninstall`. Os dados são preservados.

O atualizador visual identifica instalações gerenciadas pelos instaladores de perfil e orienta a atualização pelo instalador. Instalações antigas mantêm o mecanismo anterior.

## Roteamento semântico no Studio

Em **Skills → Desta Conversa → Modelo de roteamento automático**, é possível escolher um modelo local instalado. Ele sugere Skills e grupos de ferramentas para pedidos que precisam de análise adicional. No modo Automático, a classificação local escolhe o nível rápido, equilibrado ou qualidade e o modelo de resposta entre os instalados que atendem aos requisitos. A seleção manual do modelo e das Skills continua disponível.

O agente recebe os grupos sugeridos e pode solicitar outros com `request_tool_group`. MCPs são descobertos sob demanda por `mcp_discover`. A disponibilidade de navegador e MCP e as aprovações existentes continuam sendo verificadas pelo runtime. O seletor não executa ferramentas. O chat respeita a opção de busca web desativada.

A configuração padrão usa seleção local determinística. Pedidos simples e intenções explícitas dispensam o seletor semântico. Para os demais, se o seletor estiver indisponível, exceder 15 segundos ou retornar uma decisão inválida, o Studio usa a seleção local. Após duas falhas, as chamadas ao seletor ficam em pausa por 60 segundos. A classificação recebe o pedido, até três mensagens recentes e metadados das Skills, sem o conteúdo integral delas. O servidor mantém um modelo carregado por vez, portanto um seletor separado pode aumentar a latência por troca de pesos. Meça o tempo no seu equipamento antes de habilitá-lo.

Saudações isoladas dispensam a chamada ao seletor. Decisões válidas são reutilizadas por até cinco minutos quando pedido, contexto, metadados, modelo e permissões coincidem. O cache é limitado a 128 entradas e armazena hashes das entradas.

As operações `routing_settings`, `set_routing_settings` e `routing_plan` estão na referência administrativa. A configuração é persistida em `auto-routing.json` no diretório de modelos.

## Skills no Studio

O Studio usa seleção automática por mensagem por padrão. A seleção local compara a tarefa com os temas, nomes, descrições e atalhos das Skills instaladas. Quando há correspondências locais, elas têm prioridade. O seletor semântico opcional pode sugerir Skills adicionais quando não há correspondência local. A seleção funciona no chat e no agente e pode falhar em pedidos ambíguos.

Em **Skills → Desta Conversa**, a opção manual permite manter Skills fixas para a conversa neste navegador. O seletor de modo é uma preferência local do navegador. As Skills escolhidas manualmente são salvas na conversa. Um comando explícito como `/rust` ou `/docs` prioriza a Skill correspondente naquele turno. Em pedidos ambíguos, use o atalho ou o modo manual.

## MCP e IDEs

Inicie o servidor TensX antes de conectar a IDE. O comando abaixo implementa MCP por stdin/stdout e consulta o servidor HTTP local.

```bash
tensx mcp serve
tensx mcp serve --url http://127.0.0.1:11434 --allow list_workspaces
```

Por padrão, o MCP expõe uma seleção de diagnósticos e listagens. `--allow` adiciona operações pelo nome do catálogo. `--no-default-tools` começa com uma lista vazia. Operações de escrita, execução, exclusão e acesso a arquivos exigem autorização explícita na inicialização. Revise também as aprovações da IDE. Um cliente autorizado a usar uma ferramenta recebe os privilégios da chave do servidor.

Exemplos prontos em [VS Code](integrations/vscode-mcp.json) e [Codex](integrations/codex-mcp.toml). Consulte a [referência do VS Code](https://code.visualstudio.com/docs/agents/reference/mcp-configuration) e a [documentação do Codex](https://developers.openai.com/learn/docs-mcp) para os formatos de configuração. Configure o provedor de inferência separadamente com base em `/v1` para OpenAI ou na origem do servidor para Ollama. As APIs principais incluem `/v1/chat/completions`, `/v1/models`, `/api/chat`, `/api/generate` e `/api/tags`.

## Acesso remoto e console móvel

O acesso remoto existente continua disponível quando habilitado. O emparelhamento usa tokens temporários e sessões revogáveis por dispositivo. Para acesso pela internet, use o túnel HTTPS configurado. HTTP na rede local não cifra o tráfego. O servidor deve permanecer em loopback quando não houver necessidade de exposição direta.

O plano para um console móvel administrativo está em [MOBILE_CONSOLE_PLAN.md](MOBILE_CONSOLE_PLAN.md). O console administrativo completo e as permissões por função ainda não estão implementados.

## Validação

Os testes Rust verificam a lógica de componentes, operações, autorização e configuração. Os testes de integração em [test_headless_profiles.py](../tests/test_headless_profiles.py) usam diretórios temporários, servidor sem modelo e um substituto de systemctl. Eles cobrem instalação, componente posterior, remoção, rollback, autenticação, APIs, MCP e reinicialização.

```bash
cd engine
cargo test --workspace
cargo build -p tensx-cli --bin tensx
cp target/debug/tensx /tmp/tensx-studio
cargo build -p tensx-cli --no-default-features --bin tensx
cp target/debug/tensx /tmp/tensx-headless
cd ..
TENSX_TEST_HEADLESS=/tmp/tensx-headless TENSX_TEST_STUDIO=/tmp/tensx-studio \
  python3 -m unittest discover -s tests -p test_headless_profiles.py -v
```

A validação de inferência real exige GPU e modelo compatível. Os testes isolados sem GPU verificam o contrato HTTP com catálogo vazio. O gerenciamento real de serviço Windows e o instalador PowerShell precisam de validação em Windows.

## Gerar uma release local

Os pacotes são compilados e criados na máquina do mantenedor. O processo de release não utiliza GitHub Actions. São necessários Rust, Cargo e o linker nativo do sistema.

```bash
./scripts/package_profiles.sh
```

No Windows, execute `./scripts/package_profiles.ps1` no PowerShell. Os dois scripts geram pacotes Studio e Headless com hashes SHA-256 em `dist/releases/VERSAO`. Os pacotes usam o runtime CUDA disponível no sistema. A inferência deve ser validada com o hardware de destino.

Para publicar os arquivos como uma GitHub Release, use uma sessão autenticada do GitHub CLI e uma tag correspondente ao commit validado. Por exemplo, para a candidata Linux

```bash
gh release create v2.6.0 dist/releases/2.6.0/*.tar.gz dist/releases/2.6.0/*.sha256 \
  --verify-tag --title "TensX 2.6.0" --notes-file docs/RELEASE_NOTES_2_6_0.md
```

Inclua os ZIPs e hashes gerados no Windows quando estiverem validados. A tag deve apontar para o commit que gerou os pacotes.

## Sessões móveis e localização regional

Em **Controle Remoto Mobile**, escolha a duração da próxima sessão antes de gerar o link. Há opções de 24 horas, 7 dias, 30 dias, período personalizado de 1 a 8760 horas e **Nunca expirar**. A configuração é persistida. Sessões existentes mantêm seu prazo original e podem ser desconectadas no computador.

O link de pareamento continua sendo de uso único e válido por 10 minutos. Depois do primeiro pareamento, abra o endereço do Studio no mesmo navegador e domínio. Um link já utilizado também reabre uma sessão válida. Navegação privada, limpeza de cookies ou outro navegador exigem novo pareamento. Sessões sem prazo continuam revogáveis e dependem da retenção do cookie pelo navegador.

Em **Ferramentas → Localização** no compositor, solicite a permissão de localização.
Clique novamente para desativar. A escolha é lembrada neste navegador.
O GPS exige HTTPS ou localhost. Em perguntas regionais, a localização é
atualizada automaticamente quando autorizada e arredondada para duas casas
decimais. As coordenadas ficam apenas na memória da aba por até 15 minutos.
Elas são enviadas ao TensX em perguntas reconhecidas como regionais e não são
acrescentadas a pesquisas na web.

## Microfone e localização no celular

Abra o endereço HTTPS do Studio diretamente no Chrome ou Safari e permita
microfone e localização nas configurações do site. Verifique também se o
microfone e a localização estão habilitados nas configurações do celular.
Navegadores internos de outros aplicativos podem bloquear essas permissões.

O botão de microfone inicia o ditado no próprio compositor. Toque novamente
para parar. O texto pode ser editado antes de clicar em **Enviar**. O ditado
do navegador pode usar o serviço de voz do fabricante. Se ele falhar ou não
estiver disponível, o Studio grava o áudio e o envia ao servidor TensX para
transcrição local. Essa alternativa requer um transcritor configurado.

No celular, o ditado do navegador tenta retomar após o fim de uma frase.
Quando há transcrição local configurada, o Studio grava em formato suportado
pelo dispositivo e envia o áudio diretamente ao servidor. Se a transcrição
falhar, a gravação fica disponível para nova tentativa enquanto a aba estiver aberta.

Para configurar o transcritor no computador que executa o servidor, rode
o comando abaixo e reinicie o TensX. O comando instala dependências Python
e baixa o modelo Medium. Use `--model small` para uma instalação menor.

```bash
python3 scripts/setup-voice.py
```

No Windows, use `py scripts/setup-voice.py`. Nos pacotes distribuídos, o
arquivo `setup-voice.py` fica na raiz do pacote. Se o servidor usa um
`TENSX_HOME` personalizado, execute com o mesmo valor ou passe `--home`.

Para usar faster-whisper, instale as dependências em um ambiente Python e
baixe um modelo antes de iniciar o servidor. Quando configurado, o Studio
prioriza esse transcritor. O modelo `medium` oferece maior capacidade de
reconhecimento e exige mais memória e tempo que `base`.

```bash
python3 -m venv .venv-voice
.venv-voice/bin/pip install -r requirements-voice.txt
.venv-voice/bin/python -c "from faster_whisper import WhisperModel; WhisperModel('medium', device='cpu', compute_type='int8', download_root='./voice-models')"
```

Defina `TENSX_FASTER_WHISPER_PYTHON` com o caminho absoluto do Python desse
ambiente e `TENSX_FASTER_WHISPER_MODEL` com o caminho absoluto do diretório
do modelo baixado que contém `model.bin` e `config.json`. O servidor usa
o modelo local em CPU. Também é possível configurar `whisper-cli` ou
`whisper` no PATH. Para whisper.cpp, use `TENSX_WHISPER_MODEL` para indicar
o arquivo do modelo.

No celular, abra **Ferramentas → Localização** e permita o acesso quando o
navegador solicitar. Os avisos informam falhas de permissão ou disponibilidade.
A localização pode ser desativada na mesma opção.

No Ubuntu com GNOME, verifique também **Configurações > Privacidade >
Localização**. Se o serviço estiver desativado no sistema, o navegador pode
receber uma falha de posição mesmo quando a permissão do site está concedida.

No Studio aberto em `localhost` ou `127.0.0.1` no Linux, se a localização
do navegador falhar por indisponibilidade ou tempo limite, o Studio consulta
o GeoClue do computador. Essa integração requer o serviço GeoClue e o
Python do sistema com o módulo PyGObject (`gi`). O resultado pode vir de
GPS ou de outro provedor configurado pelo sistema. A interface informa quando
a localização do sistema está ativa. O acesso remoto nunca recebe a posição
do computador por esse recurso. As coordenadas são arredondadas antes de
serem usadas pelo Studio.
