# TensX — candidato a lançamento

O perfil de inferência serve um único bundle explícito em `--inference-only`. A chave de API é obrigatória, o acesso padrão é local e os recursos do Studio e suas automações ficam desativados. A geração especulativa permanece desativada neste perfil.

## Validar

Compile o executável com `cargo build --release --manifest-path engine/Cargo.toml -p tensx-cli`. Disponibilize as bibliotecas CUDA/cuBLAS/NVRTC usadas na máquina antes de executar a validação.

```bash
python3 scripts/validate_release_candidate.py \
  --bundle /caminho/qwen4-35b-a3b.tensx \
  --prewarm --output reports/release_candidate/tensx3-qwen4-rc.json
```

O teste verifica todos os shards por SHA-256, inicia um servidor temporário em loopback e verifica autenticação, limites, rotas, geração determinística, streaming, concorrência e chat compatível com OpenAI. O processo temporário é encerrado ao final. O relatório registra os hashes do executável e do manifesto. Sem `--prewarm`, a inicialização usa menos RAM e a primeira geração pode ser mais lenta. O pré-aquecimento pode fixar dezenas de GiB de RAM.

`--skip-integrity` serve para diagnóstico rápido e retorna código 2 mesmo quando os testes de execução passam. Para aprovar a validação local, execute sem essa opção e exija `status: passed`.

Quando os safetensors originais estiverem disponíveis, confira seus hashes de forma independente. O verificador também compara os recursos incorporados. O tokenizer pode estar no subdiretório `tokenizer-compat` da origem.

```bash
python3 scripts/verify_tensx_source.py \
  --bundle /caminho/qwen4-35b-a3b.tensx \
  --source data/Qwen4-35B-A3B \
  --output reports/release_candidate/tensx3-qwen4-source.json
```

A validação do bundle confere os bytes restaurados contra os hashes de origem do manifesto. A segunda verificação confere esses hashes contra os arquivos originais disponíveis.

Os benchmarks originais estão em [reports/baselines/llama_cpp](../reports/baselines/llama_cpp/README.md). As medições de geração com cache aquecido e as do llama-bench têm condições distintas. Consulte os parâmetros antes de interpretar a diferença de velocidade.

## Resultado local do TensX 3.0.0

Na RTX 4070, o Qwen4 35B A3B passou os 17 controles de execução e integridade. A conferência independente verificou os 33 shards originais e os recursos incorporados. Consulte os [resultados de execução](../reports/release_candidate/tensx3-qwen4-rc.json) e [da origem](../reports/release_candidate/tensx3-qwen4-source.json).

Com pré-aquecimento, os três prompts mediram entre 20,80 e 22,14 tokens/s na decodificação. A referência histórica llama.cpp BF16 mediu 15,30 tokens/s com outro protocolo e offload. Essa comparação não estabelece uma vantagem controlada de desempenho.

Os relatórios `qwen4-rc.json` e `qwen4-quality.json` são históricos de uma versão anterior. A aprovação atual cobre o executável e o manifesto identificados por SHA-256 no relatório do TensX 3.0.0.

## Operar localmente

```bash
export TENSX_BIN="$PWD/engine/target/release/tensx"
export TENSX_MODEL="$PWD//caminho/qwen4-35b-a3b.tensx"
read -rs -p 'Chave de API: ' TENSX_API_KEY
export TENSX_API_KEY
scripts/run_inference_production.sh
```

O wrapper exige uma chave aleatória de pelo menos 24 caracteres e inicia em `127.0.0.1:11434`. Configure `TENSX_MAX_SEQ`, `TENSX_EXPERT_CACHE`, `TENSX_MAX_QUEUE`, `TENSX_PORT` e `TENSX_NAME` conforme a máquina. Use `TENSX_PREWARM=1` somente quando houver RAM disponível. Opções experimentais de MoE herdadas do ambiente são removidas pelo wrapper.

```bash
curl --fail http://127.0.0.1:11434/health
curl --fail http://127.0.0.1:11434/v1/models \
  -H "Authorization: Bearer $TENSX_API_KEY"
```

`/health` é público. As rotas de inferência e métricas exigem a chave. Para acesso remoto, use um proxy com TLS, controle de acesso, limites de requisição e timeouts. Evite expor a porta do processo diretamente à internet.

## Serviço Linux por usuário

Os arquivos em `packaging/linux` fornecem um exemplo de unidade systemd e configuração. Instale o wrapper e prepare a configuração antes de habilitar o serviço.

```bash
install -Dm755 scripts/run_inference_production.sh ~/.local/bin/tensx-inference
install -Dm644 packaging/linux/tensx-inference.service ~/.config/systemd/user/tensx-inference.service
install -d -m 700 ~/.config/tensx
install -m 600 packaging/linux/inference.env.example ~/.config/tensx/inference.env
```

Edite `~/.config/tensx/inference.env` com caminhos absolutos para o binário e o bundle. Gere uma chave com `openssl rand -hex 32` e substitua o valor de exemplo. Se necessário, configure `LD_LIBRARY_PATH`, `TENSX_CUBLAS_PATH` e `TENSX_NVRTC_PATH` no arquivo para as bibliotecas instaladas. O serviço lê esse arquivo diretamente.

```bash
systemctl --user daemon-reload
systemctl --user enable --now tensx-inference.service
systemctl --user status tensx-inference.service
journalctl --user -u tensx-inference.service -f
```

Para interromper e desabilitar o serviço, execute `systemctl --user disable --now tensx-inference.service`. Para voltar a uma versão anterior, restaure o executável, a configuração e o bundle previamente validados, reinicie e confira `/health`.

## Limites da aprovação

A integridade valida os bytes armazenados contra o manifesto. A repetibilidade local cobre os prompts do teste e não estabelece equivalência de respostas com llama.cpp. O [teste contínuo local](../reports/release_candidate/tensx3-qwen4-soak.json) passou por 10 minutos e 756 requisições sem erros. Antes de uma liberação ampla, compare qualidade com o modelo original em uma suíte representativa e execute testes mais longos de carga, consumo de memória e recuperação após falhas no hardware de destino. Os executáveis Windows foram compilados em Linux e ainda precisam de validação nativa.
