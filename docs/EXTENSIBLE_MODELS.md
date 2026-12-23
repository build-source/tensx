# Arquiteturas de modelos

O TensX usa um registro compartilhado para identificar famílias com executor nativo. A identidade vem do campo `model_type` de `config.json`, inclusive quando o arquivo está dentro do pacote TensX. O nome do arquivo e o nome no Hugging Face não determinam a arquitetura.

O registro contém Qwen3, Qwen4 MoE, **Ministral 3 BF16** (`mistral3`, texto + ferramentas + Reasoning `[THINK]` + visão Pixtral em streaming), **Mistral 5 Nano / NemoChonk** (`mistral_large5`, Wide Residual + GDP + Sparse MQA/DSA + Shortcut Latent MoE MXFP4 nativo + Tekken v15 + visão Pixtral em streaming), **Kimi K2.6** (`kimi_k25`, MLA + INT4 `compressed-tensors` MoE + `tiktoken.model` + visão MoonVision3d) e **DeepSeek V4.1 Flash** (`deepseek_v41`, Hyper-Connections + Window/Compressed KV + Indexer + Candidate Blocks + Engram + FP8/FP4 UE8M0 MoE + visão DeepSeek ViT). Os executores Mistral 5, Kimi K2.6 e DeepSeek V4.1 leem os formatos quantizados nativos dos checkpoints sem aplicar nova quantização, e mantêm a restrição BF16 estrita para Qwen3, Qwen4 MoE e Ministral. A partir da versão **3.0.15**, todos os seis executores registrados estão em produção (`experimental: false`).

O registro descreve o executor, o formato de chat e as capacidades de cada família. A visão local também exige a presença do tensor visual esperado. O Studio usa os metadados locais publicados pelo servidor.

## Descoberta no Hugging Face

No gerenciador de modelos, selecione **Hugging Face**, digite o nome e clique em **Pesquisar**. Em cada resultado, use **Verificar compatibilidade** para consultar a arquitetura, os formatos e as estimativas de espaço. Quando elegível, confirme o download e a instalação. O progresso e o cancelamento aparecem no gerenciador.

A revisão selecionada é fixada para evitar que o conteúdo mude entre a inspeção e o download. O fluxo atende repositórios públicos com Safetensors BF16 e tokenizer compatível. Arquivos LFS com SHA-256 informado são verificados durante o download. A instalação usa uma pasta temporária e valida a integridade do pacote antes de disponibilizá-lo.

Uma arquitetura registrada ainda pode exigir validação do checkpoint, dos tipos numéricos, do tokenizer e da memória disponível. Arquiteturas desconhecidas precisam de um executor e testes de paridade antes de serem usadas. A instalação preserva os pesos de origem e não aplica quantização adicional. Checkpoints com quantização detectada são bloqueados neste fluxo. As estimativas de memória dos pesos não incluem cache KV e outras alocações do executor. Reserve espaço adicional conforme a indicação do gerenciador.

As operações também estão disponíveis pela administração do TensX. Consulte os parâmetros com `tensx admin describe hf_search`, `tensx admin describe hf_inspect` e `tensx admin describe hf_install`. Por exemplo, para buscar modelos:

```bash
tensx admin call hf_search --input '{"query":{"q":"Kimi-K2.6"}}'
```

O catálogo permite inspecionar a origem. A busca não garante que o executor esteja disponível.

### Validação da descoberta e instalação

Os testes Rust cobrem instalação com um servidor HTTP local, compilação e validação de um checkpoint sintético, rejeição de SHA-256 divergente, limpeza temporária e bloqueio de caminhos inválidos. Os testes da interface cobrem busca, confirmação e respostas antigas.

```bash
cargo test --manifest-path engine/Cargo.toml -p tensx-cli
node --test tests/studio_hf_search.test.cjs
python3 scripts/generate_command_reference.py --check
```

A busca e a inspeção também foram verificadas contra o Hugging Face com GPT-OSS e Ministral 3 BF16 em um servidor isolado. O GPT-OSS foi bloqueado e o Ministral foi identificado como candidato. O teste online não baixou os pesos completos nem executou inferência na GPU.

## Prioridade dos executores

O desenvolvimento está concentrado em Qwen, DeepSeek V4.1 Flash e Kimi K2.6. O protótipo GPT-OSS foi descontinuado. O suporte existente ao Ministral foi preservado por compatibilidade.

Os dois executores nativos Rust + CUDA estão em **produção** (`experimental: false` desde a `v3.0.14`) no motor, CLI, servidor (APIs OpenAI/Ollama), descoberta do Hugging Face e catálogo do Studio:

- **Kimi K2.6 (`kimi_k25`)**: kernels CUDA dedicados em `engine/crates/tensx-cuda/cuda/kimi_kernels.cu` (`kimi_*`), atenção MLA absorvida com cache KV, MoE INT4 `compressed-tensors` lido nativamente com cache LRU de especialistas, RoPE YaRN, carregador de `tiktoken.model` + `tokenizer_config.json`, encoder visual MoonVision3d (`kimi_vision.rs`) e adaptador de chat/ferramentas/thinking (`kimi_tools.rs`).
- **DeepSeek V4.1 Flash (`deepseek_v41`)**: kernels CUDA dedicados em `engine/crates/tensx-cuda/cuda/deepseek_kernels.cu` (`ds_*`), pesos FP8 E4M3FN e especialistas FP4 E2M1 com escalas UE8M0 lidos nativamente com cache LRU, Hyper-Connections (Sinkhorn), atenção esparsa com janela deslizante, compressão de KV, Indexer e Candidate Blocks, Engram determinístico compatível com NumPy PCG64 (`deepseek_engram.rs`), encoder visual DeepSeek ViT (`deepseek_vision.rs`) e adaptador DSML (`deepseek_tools.rs`).

Nenhuma nova quantização é aplicada aos pesos de origem. A validação de paridade sintética CPU vs CUDA passou em RTX 4070 para ambas as famílias (`synthetic_kimi_cuda_matches_cpu_reference`, `synthetic_deepseek_cuda_matches_cpu_reference`, `synthetic_deepseek_compress_ratio_1_and_candidate_consumer_parity`, `synthetic_kimi_vision_cuda_encodes_image` e `synthetic_deepseek_vision_cuda_encodes_image`). Os relatórios de [validação E2E](validation/kimi-k26-deepseek-v41-e2e.json) (20/20 verificações por família em CLI, visão e servidor OpenAI/Ollama) e [micro-benchmarks CUDA de 1 camada em dimensões reais](validation/kimi-k26-deepseek-v41-benchmarks.json) estão versionados.

### Validação nos checkpoints reais multi-shard (RTX 4070)

Ambos os checkpoints oficiais completos (**1,1 TB somados**) foram compilados sem re-quantização, aprovados em `tensx model-plan` (`accepted: true`) e executados de ponta a ponta em uma **NVIDIA GeForce RTX 4070 (12 GiB)** em dois cenários: (1) **VRAM ultra-restrita** (~1,4–1,9 GiB livres, com a instância local do Studio ativa usando ~6,9 GiB) e (2) **GPU dedicada** (~8,9–9,0 GiB livres, com o `tensx.service` pausado apenas durante o benchmark). Os executores usam streaming fatiado de 64 MiB e encoders visuais em RAM do host (0 MiB de VRAM ociosa).

| Família / Cenário | Shards / Tamanho compilado | VRAM reportada (`tensx bench`) | Prompt / TTFT (32 tok) | Decode (`p95`) | Cache MoE |
| --- | --- | --- | --- | --- | --- |
| **Kimi K2.6** — restrita (12 slots, [relatório](validation/kimi-k26-real-bench-12slots.json)) | 64 shards, 208.550 tensores (70.250 WXE1), **541,87 GiB** (−4,53%) | **830 MiB** (`869.841.024` B) | **78,54 s** (0,41 tok/s) | **0,21 tok/s** (5.639 ms) | 17.946 / 61.920 (29,0%) |
| **Kimi K2.6** — dedicada (256 slots, [relatório](validation/kimi-k26-real-bench-dedicated.json)) | idem | **7,68 GiB** (`8.242.903.168` B) | **73,62 s** (0,43 tok/s) | **0,19 tok/s** (6.420 ms) | 29.055 / 61.920 (**46,9%**) |
| **DeepSeek V4.1 Flash** — restrita (16 slots, [relatório](validation/deepseek-v41-real-bench-16slots.json)) | 48 shards, 96.085 tensores (516 WXE1), **474,19 GiB** (485.566,58 MiB) | **1,23 GiB** (`1.325.250.304` B) | **39,66 s** (0,81 tok/s) | **0,82 tok/s** (1.242 ms) | 0 / 30.960 (0,0%) |
| **DeepSeek V4.1 Flash** — dedicada (256 slots, [relatório](validation/deepseek-v41-real-bench-dedicated.json)) | idem | **3,31 GiB** base* (`3.558.874.624` B) | **34,62 s** (**0,92 tok/s**) | **1,14 tok/s** (**948 ms**) | 12.636 / 30.960 (**40,8%**) |

*\*No DeepSeek V4.1 Flash, `vram_bytes` reporta o snapshot da carga (pesos densos + KV + scratch) antes das alocações sob demanda do `DeepseekExpertCache` (~4,5 GiB para 256 slots FP4, pico ~7,8 GiB).*

> As medições acima ainda dependem de streaming direto do NVMe Kingston4TB (uma GPU de 12 GiB não comporta os 510–595 GB inteiros em VRAM). Em especial, no Kimi K2.6 (480 especialistas ativos por token), 256 slots cobrem ~53% de um único token; em GPUs/clusters com mais VRAM a taxa de acertos e o `tok/s` crescem significativamente.

Todos os **5/5 testes reais** passaram nas duas famílias (`temperature=0`, `--no-graph`):

| Teste real | Kimi K2.6 (61 camadas, INT4 nativo) | DeepSeek V4.1 Flash (40 camadas, FP8/FP4/Engram) |
| --- | --- | --- |
| Matemática (`17 * 3`) | `51` + EOS limpo (`TTFT=75,93 s`, cache 34,4%) | `51` + EOS limpo (`TTFT=120,6 s`) |
| Português (gravidade) | Resposta fluente em português (`0,23 tok/s`) | Resposta fluente em português (`0,27 tok/s`) |
| Thinking (`19 * 7`) | Raciocínio em português com `19 × 7 = 133` (`0,21 tok/s`; atingiu limite de 48 tokens antes de `</think>`) | `</think>` + `19 vezes 7 é **133**.` + EOS limpo (`0,26 tok/s`) |
| Tool calling | `<|tool_calls_section_begin|>...functions.consultar_clima:0...{"cidade": "Recife"}...` + EOS limpo (`0,20 tok/s`) | `<｜DSML｜ calls>...consultar_clima...Recife...` + EOS limpo (prompt 149 tok > `sliding_window=128`, `0,32 tok/s`) |
| Visão real (`--image`, quadrado vermelho) | `O quadrado é vermelho.` + EOS limpo (`prompt=122 tok`, `TTFT=303,76 s`, `0,18 tok/s`) | `O quadrado no centro da imagem é vermelho.` + EOS limpo (`prompt=197 tok`, `TTFT=295,14 s`, `0,55 tok/s`) |

Os scripts `scripts/compare_kimi.py` e `scripts/compare_deepseek.py` permanecem disponíveis caso se deseje comparação token a token contra a implementação PyTorch de referência em ambiente com memória suficiente.

Execute os testes de componentes e paridade sintética com `cargo test --manifest-path engine/Cargo.toml -p tensx-model --lib`.

## Consultar compatibilidade

```bash
tensx architectures --json
tensx architectures --config /caminho/do/modelo/config.json
tensx capabilities --json
tensx compile /caminho/do/modelo modelo.tensx --require-supported
tensx inspect modelo.tensx
tensx verify modelo.tensx
tensx model-plan /caminho/do/modelo --headers
tensx model-plan modelo.tensx
```

`architectures --config` informa se existe um executor registrado para aquele tipo. Para verificar a configuração e os metadados dos tensores de um pacote, use `tensx model-plan modelo.tensx`. A validação compartilhada cobre as restrições implementadas de cada executor. A disponibilidade de GPU, os módulos opcionais e a paridade numérica ainda exigem testes de execução.

Com `--require-supported`, a compilação valida a configuração, o layout do pacote e o tokenizer em uma pasta temporária. O destino só é publicado após a validação e deve estar livre. Sem a opção, o compilador pode converter um checkpoint Safetensors mesmo quando não há executor de inferência.

Pacotes sem executor permanecem inspecionáveis e aparecem no catálogo local do Studio como indisponíveis para uso. Se os metadados remotos não informarem o tipo, a compatibilidade só poderá ser determinada após a instalação do pacote. A inferência não assume Qwen3 para tipos desconhecidos.

## Adicionar uma família

1. Examine `config.json`, os nomes, dimensões e tipos dos tensores, o tokenizer e o template de chat. Identifique se a família reutiliza um executor existente ou exige um novo.
2. Implemente e valide o carregador e a execução em `engine/crates/tensx-model`. Para um executor novo, adicione uma variante a `Executor` e trate-a nos métodos de `AnyTensxModel`, no despacho da CLI e nos caminhos específicos de geração. Uma variante nova exige tratamento explícito no despacho do motor.
3. Registre o `model_type`, o executor, o formato de chat e as capacidades em `engine/crates/tensx-architectures/src/lib.rs`. Adicione a validação de configuração e pacote em `engine/crates/tensx-model/src/validation.rs`. A CLI, o Studio e a instalação usam essa validação. Se o modelo tiver visão, informe o tensor que confirma a presença dos pesos visuais e implemente o processamento correspondente.
4. Adicione testes de configuração e descoberta, incluindo um tipo desconhecido. Compare tokens e respostas com a implementação original usando os mesmos pesos, entradas e parâmetros. Meça prefill, tokens por segundo e memória nas mesmas condições.
5. Valide CLI, APIs OpenAI/Ollama e Studio com um checkpoint real antes de anunciar suporte. Documente limitações de contexto, ferramentas, visão e raciocínio.

O registro evita repetir decisões de identificação e apresentação em cada interface. Uma arquitetura nova ainda pode exigir kernels, atenção, cache, tokenizer ou protocolo de chat próprios. Esta etapa não adiciona quantização nem altera os pesos.

## Estado das integrações

- **[Ministral 3 BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16)** — executor nativo em **produção** (`mistral3`, `experimental: false` desde `v3.0.15`), com validação de configuração, dimensões e tipos dos tensores antes da execução. Suporta **visão Pixtral em streaming** (0 MiB de VRAM ociosa, validada em 3B Instruct, 3B Reasoning, 8B Instruct e 14B Reasoning no relatório [ministral-3-vision-production.json](validation/ministral-3-vision-production.json)), variantes 3B/8B/14B Instruct e Reasoning (`[THINK]`), e ferramentas `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[ARGS]` e `[TOOL_RESULTS]`. As entradas de origem oficial exigem download do checkpoint BF16 e compilação local.
- **[Mistral 5 Nano (NemoChonk 95B-A7B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** — executor nativo (`mistral_large5`, `experimental: false`). Suporta configuração nativa `params.json`, tokenizer Tekken v15 (`tekken.json`), índice consolidado `consolidated.safetensors.index.json`, Wide Residual (3 streams FP32), atenção híbrida GDP (Gated DeltaProduct) e Sparse MQA NoPE com Indexer DSA, Shortcut Latent MoE MXFP4 (`U8` + UE8M0) lido diretamente sem re-quantização, protocolo v15 (`[MODEL_SETTINGS]`, `[THINK]`, `[CALL_ID]`, `[TOOL_CONTENT]`) e visão Pixtral em streaming (`vision_encoder.*`, GELU tanh). Validado contra `params.json` real e testes sintéticos CPU vs CUDA em GPU (aguardando validação com o checkpoint completo de 63 GB).
- **[Kimi K2.6](https://huggingface.co/moonshotai/Kimi-K2.6)** — executor nativo em **produção** (`kimi_k25`, `experimental: false` desde `v3.0.14`). A revisão `7eb5002f6aadc958aed6a9177b7ed26bb94011bb` contém 208.550 tensores em 64 shards, incluindo 69.120 pesos empacotados INT4. O executor lê os tensores INT4 `compressed-tensors` diretamente em CUDA sem re-quantização, suporta atenção MLA absorvida, `tiktoken.model`, visão MoonVision3d e protocolo de chat/ferramentas/thinking. Validado com paridade sintética CPU vs CUDA, **5/5 testes reais** no checkpoint completo de 64 shards (541,87 GiB compilado) e benchmarks em VRAM restrita (830 MiB) e dedicada (7,68 GiB).
- **[DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — executor nativo em **produção** (`deepseek_v41`, `experimental: false` desde `v3.0.14`). A revisão `1589ebaad349c28fa53ee02584ff0b48c1728522` contém 96.085 tensores em 48 shards com FP8/FP4 e escalas UE8M0. O executor lê os formatos nativos diretamente em CUDA sem re-quantização, suporta Hyper-Connections, janela deslizante/KV comprimido, Indexer, Candidate Blocks, Engram (PCG64/Lemire), visão DeepSeek ViT em streaming e ferramentas DSML. Validado com paridade sintética CPU vs CUDA, **5/5 testes reais** no checkpoint completo de 48 shards (474,19 GiB compilado) e benchmarks em VRAM restrita (1,23 GiB) e dedicada (256 slots, 1,14 tok/s).

Os números refletem os índices consultados e podem mudar com a revisão do repositório.

Os formatos de baixa precisão acima já fazem parte dos checkpoints publicados. O TensX os lê diretamente nos kernels CUDA nativos de `kimi_k25` e `deepseek_v41`, sem convertê-los para BF16 nem aplicar nova quantização. Para `qwen3`, `qwen4_moe` e `mistral3`, a descoberta e a validação continuam exigindo pesos originalmente BF16.

Para repetir o inventário sem baixar os pesos, execute

```bash
python3 scripts/fetch_model_metadata.py kimi --output /modelos/metadata --reference-code
python3 scripts/fetch_model_metadata.py deepseek --output /modelos/metadata --reference-code
tensx-dev model-plan /modelos/metadata/kimi/7eb5002f6aadc958aed6a9177b7ed26bb94011bb
tensx-dev model-plan /modelos/metadata/deepseek/1589ebaad349c28fa53ee02584ff0b48c1728522
```

Os arquivos de referência são opcionais e servem para leitura. O script registra SHA-256 dos arquivos baixados em `metadata-manifest.json`. Os pesos não são baixados.

O comando `model-plan` lê metadados locais. Com `--headers`, lê os cabeçalhos dos shards para contar tipos numéricos, sem carregar os pesos na GPU. Para um pacote TensX, valida os metadados exigidos pelo executor registrado. As entradas de origem no Studio apontam para os checkpoints oficiais. Ainda não há downloads de pacotes TensX publicados para essas entradas.

Para preparar o Ministral a partir do checkpoint BF16 local, use o nome do catálogo na saída

```bash
tensx compile /modelos/ministral-bf16 ministral-3-3b-instruct-bf16-tensx.tensx --require-supported
tensx model-plan ministral-3-3b-instruct-bf16-tensx.tensx
```

Coloque o pacote resultante no diretório de modelos configurado no Studio. A validação do pacote confere tipos, nomes e dimensões dos tensores textuais. O pacote preserva os pesos originais.

Para as variantes maiores, use as origens oficiais [8B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) e [14B Reasoning](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512), por exemplo. Baixe todos os shards e os arquivos de configuração e tokenizer para o mesmo diretório. Depois execute

```bash
tensx compile /modelos/Ministral-3-8B-Instruct-2512-BF16 /modelos/ministral-3-8b-instruct-bf16-tensx.tensx --require-supported
tensx verify /modelos/ministral-3-8b-instruct-bf16-tensx.tensx
tensx model-plan /modelos/ministral-3-8b-instruct-bf16-tensx.tensx
```

No gerenciador do Studio, a busca filtra por nome, família e uso. Os filtros de instalação podem ser combinados com a busca. A lista tem rolagem própria e mantém a busca visível.

O Ministral 3 Instruct não oferece Thinking dedicado no executor TensX. O botão fica indisponível e explica a limitação ao clicar. As variantes Reasoning usam a instrução de raciocínio do template oficial e separam os blocos `[THINK]` na resposta. O modo Reasoning é apresentado como ativo por padrão. A alternância de Thinking permanece disponível para os executores que a suportam.

A [comparação do Ministral 3B](validation/tensx3-ministral-3b-bf16.json) inclui os caminhos com e sem CUDA Graph. Uma entrada ainda divergiu da referência BF16 em logits próximos. O executor permanece experimental.

Imagens exigem um modelo visual instalado. Documentos extraídos e pesquisa web são recursos do Studio que fornecem texto ao modelo. A disponibilidade depende também dos serviços de extração e pesquisa configurados.

Os tamanhos nas entradas de origem referem-se aos checkpoints. O pacote TensX pode ocupar menos espaço em disco. A memória de execução depende dos pesos, do contexto e da GPU. O 14B requer recursos significativamente maiores que o 3B. O suporte a uma arquitetura no catálogo não confirma que a variante cabe na GPU local.

## Comparação do Ministral

Com o checkpoint BF16 e o pacote TensX correspondentes, CUDA disponível e as dependências Python `torch`, `transformers` e `tokenizers`, execute

```bash
python3 scripts/compare_ministral.py --source /modelos/ministral-bf16 \
  --bundle /modelos/ministral.tensx --tensx tensx-dev --device cuda \
  --tokens 16 --suite --check-graph --diagnose
```

O script compara IDs de tokens em geração gulosa. A referência roda depois do TensX para evitar manter os dois modelos na GPU ao mesmo tempo. A versão do Transformers precisa reconhecer Ministral 3. A opção `--diagnose` registra os maiores logits da referência na primeira divergência e pode afetar os tempos.

### Validação realizada

O checkpoint oficial BF16 na revisão `ef287ce8b4b5f858eaf679e9d6402265beb8624f` foi convertido e verificado por SHA-256. O pacote passou de 7.341,61 MiB para 5.171,78 MiB, uma redução de 29,56% sem quantização. Os pesos de visão permanecem no pacote, mas o executor atual usa somente texto.

Na RTX 4070 de 12 GiB, dois de três prompts produziram os mesmos 16 tokens da referência. No terceiro, houve divergência no oitavo token. Os dois candidatos tinham logits de 12,1875 e 12,125 na referência. Os modos com e sem CUDA Graph apresentaram o mesmo resultado. Consulte o [relatório](validation/ministral-3-3b-bf16.json).

Na execução curta sem diagnóstico, o TensX registrou aproximadamente 78–79 tokens/s e a referência Transformers 55–58 tokens/s. São medições exploratórias de três prompts, com implementações e aquecimento diferentes. Elas não estabelecem ganho geral de desempenho nem equivalência de qualidade. A API Ollama, a API OpenAI, o streaming e a página do Studio responderam na instância isolada. Uma conversa no navegador interno confirmou a geração, a ausência do marcador final `</s>` e a ocultação da sugestão de visão quando não há modelo visual disponível.

### Abrir o Studio de desenvolvimento

Compile o binário otimizado e informe o pacote convertido.

```bash
cargo build --manifest-path engine/Cargo.toml --release -p tensx-cli
./scripts/start-studio-dev.sh /modelos/ministral-3-3b-instruct-bf16-tensx.tensx
```

Para disponibilizar vários pacotes, informe também o diretório de modelos. O primeiro argumento escolhe o modelo inicial.

```bash
./scripts/start-studio-dev.sh /modelos/ministral-3-3b-reasoning-bf16-tensx.tensx /modelos
```

O script abre o Studio em `127.0.0.1:19473`, com configuração e banco separados. Se o serviço local estiver ativo e ocioso, ele será pausado para liberar a GPU e restaurado ao encerrar o script com Ctrl+C. O acesso remoto fica desabilitado na configuração isolada. É possível mudar a porta com `TENSX_DEV_PORT`. O serviço de produção permanece com seu binário e seus modelos atuais.

## Ferramentas Ministral

O executor textual usa o protocolo de ferramentas do template oficial. Chamadas completas são convertidas para os formatos OpenAI e Ollama. Chamadas com argumentos inválidos ou nomes não declarados permanecem como texto e não são executadas. As permissões e ferramentas dos agentes continuam sendo as mesmas das outras famílias.

Para verificar um servidor local autenticado, defina `TENSX_API_KEY` no ambiente e execute

```bash
python3 scripts/smoke_mistral_tools.py --url http://127.0.0.1:19473 --model ministral-3-3b-instruct
```

O teste verifica chamadas e retorno de resultados com e sem streaming nas duas APIs. A capacidade do modelo de escolher a ferramenta depende do checkpoint e do pedido.

A [validação de equivalência do Ministral 3B](../reports/ministral-parity/README.md) compara pesos, tokens e templates com Transformers.
