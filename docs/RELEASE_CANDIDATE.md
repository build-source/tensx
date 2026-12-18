# WMap — candidato a lançamento

O perfil de inferência serve um único bundle explícito em `--inference-only`. A chave de API é obrigatória, o acesso padrão é local e os recursos do Studio e suas automações ficam desativados. A geração especulativa permanece desativada neste perfil.

## Validar

Compile o executável com `cargo build --release --manifest-path engine/Cargo.toml -p wmap-cli`. Disponibilize as bibliotecas CUDA/cuBLAS/NVRTC usadas na máquina antes de executar a validação.

```bash
python3 scripts/validate_release_candidate.py \
  --bundle data/artifacts/qwen4-35b-a3b-wmap \
  --prewarm --output reports/release_candidate/qwen4-rc.json
```

O teste verifica todos os shards por SHA-256, inicia um servidor temporário em loopback e verifica autenticação, limites, rotas, geração determinística, streaming, concorrência e chat compatível com OpenAI. O processo temporário é encerrado ao final. O relatório registra os hashes do executável e do manifesto. Sem `--prewarm`, a inicialização usa menos RAM e a primeira geração pode ser mais lenta. O pré-aquecimento pode fixar dezenas de GiB de RAM.

`--skip-integrity` serve para diagnóstico rápido e retorna código 2 mesmo quando os testes de execução passam. Para aprovar a validação local, execute sem essa opção e exija `status: passed`.

Quando os safetensors originais estiverem disponíveis, confira seus hashes de forma independente. O verificador também compara os recursos incorporados. O tokenizer pode estar no subdiretório `tokenizer-compat` da origem.

```bash
python3 scripts/verify_wmap_source.py \
  --bundle data/artifacts/qwen4-35b-a3b-wmap \
  --source data/Qwen4-35B-A3B \
  --output reports/release_candidate/qwen4-source.json
```

A validação do bundle confere os bytes restaurados contra os hashes de origem do manifesto. A segunda verificação confere esses hashes contra os arquivos originais disponíveis.

Os benchmarks originais estão em [reports/baselines/llama_cpp](../reports/baselines/llama_cpp/README.md). As medições de geração com cache aquecido e as do llama-bench têm condições distintas. Consulte os parâmetros antes de interpretar a diferença de velocidade.

## Resultado local

Na RTX 4070, o candidato Qwen4 35B A3B passou os 17 controles de execução e integridade. O teste independente confirmou os hashes dos 33 shards originais e dos 7 recursos. Os testes Rust passaram com 76 testes de CLI, 7 de modelo e 5 testes CUDA executados explicitamente.

Com pré-aquecimento, os três prompts do teste de serviço mediram entre 23,52 e 25,59 tokens/s na decodificação. A referência histórica llama.cpp BF16 mediu 15,30 tokens/s com outro protocolo e offload. Esses números não estabelecem uma comparação controlada de qualidade ou desempenho.

Os relatórios estão em [reports/release_candidate](../reports/release_candidate/). A aprovação cobre esta máquina e este bundle.

## Operar localmente

```bash
export WMAP_BIN="$PWD/engine/target/release/wmap"
export WMAP_MODEL="$PWD/data/artifacts/qwen4-35b-a3b-wmap"
read -rs -p 'Chave de API: ' WMAP_API_KEY
export WMAP_API_KEY
scripts/run_inference_production.sh
```

O wrapper exige uma chave aleatória de pelo menos 24 caracteres e inicia em `127.0.0.1:11434`. Configure `WMAP_MAX_SEQ`, `WMAP_EXPERT_CACHE`, `WMAP_MAX_QUEUE`, `WMAP_PORT` e `WMAP_NAME` conforme a máquina. Use `WMAP_PREWARM=1` somente quando houver RAM disponível. Opções experimentais de MoE herdadas do ambiente são removidas pelo wrapper.

```bash
curl --fail http://127.0.0.1:11434/health
curl --fail http://127.0.0.1:11434/v1/models \
  -H "Authorization: Bearer $WMAP_API_KEY"
```

`/health` é público. As rotas de inferência e métricas exigem a chave. Para acesso remoto, use um proxy com TLS, controle de acesso, limites de requisição e timeouts. Evite expor a porta do processo diretamente à internet.

## Serviço Linux por usuário

Os arquivos em `packaging/linux` fornecem um exemplo de unidade systemd e configuração. Instale o wrapper e prepare a configuração antes de habilitar o serviço.

```bash
install -Dm755 scripts/run_inference_production.sh ~/.local/bin/wmap-inference
install -Dm644 packaging/linux/wmap-inference.service ~/.config/systemd/user/wmap-inference.service
install -d -m 700 ~/.config/wmap
install -m 600 packaging/linux/inference.env.example ~/.config/wmap/inference.env
```

Edite `~/.config/wmap/inference.env` com caminhos absolutos para o binário e o bundle. Gere uma chave com `openssl rand -hex 32` e substitua o valor de exemplo. Se necessário, configure `LD_LIBRARY_PATH`, `WMAP_CUBLAS_PATH` e `WMAP_NVRTC_PATH` no arquivo para as bibliotecas instaladas. O serviço lê esse arquivo diretamente.

```bash
systemctl --user daemon-reload
systemctl --user enable --now wmap-inference.service
systemctl --user status wmap-inference.service
journalctl --user -u wmap-inference.service -f
```

Para interromper e desabilitar o serviço, execute `systemctl --user disable --now wmap-inference.service`. Para voltar a uma versão anterior, restaure o executável, a configuração e o bundle previamente validados, reinicie e confira `/health`.

## Limites da aprovação

A integridade valida os bytes armazenados contra o manifesto. A repetibilidade local cobre os prompts do teste e não estabelece equivalência de respostas com llama.cpp. Antes de uma liberação ampla, compare qualidade com o modelo original em uma suíte representativa e execute teste prolongado de carga, consumo de memória e recuperação após falhas no hardware de destino.
