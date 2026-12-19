# TensX 3.0.0

Primeira versão com a marca TensX e o formato `.tensx`. O comando principal é `tensx`. Arquivos e comandos WMap não são aceitos. Recompile os checkpoints BF16 originais para o novo formato.

## Incluído

- Motor Rust/CUDA, CLI, APIs OpenAI e Ollama, MCP e Studio opcional.
- Perfis Linux Headless e Studio com instalação e rollback locais.
- Studio responsivo, acesso remoto com pareamento e gerenciamento de modelos.
- Qwen4 validado na RTX 4070. O formato preserva os pesos de origem.

## Validação e limites

- [Execução e integridade Qwen4](../reports/release_candidate/tensx3-qwen4-rc.json) e [origem](../reports/release_candidate/tensx3-qwen4-source.json).
- [Comparação com referência histórica llama.cpp](../reports/release_candidate/tensx3-qwen4-quality.json). Três das quatro respostas de 16 tokens coincidiram.
- [Ministral 3B](validation/tensx3-ministral-3b-bf16.json) continua experimental. A comparação BF16 ainda apresenta divergência de tokens.
- DeepSeek e Kimi têm inventário de arquitetura disponível. Seus executores ainda não estão implementados.
- Os executáveis Windows foram compilados por cross-compilation. A instalação e a execução nativas no Windows continuam pendentes de validação.
- [Teste contínuo Qwen4](../reports/release_candidate/tensx3-qwen4-soak.json) passou por 10 minutos e 756 requisições sem erros. Esse período não comprova ausência de vazamentos em operação de longa duração.
- Os cinco testes CUDA adicionais passaram na RTX 4070. Os dois perfis Linux e a instalação posterior do Studio passaram em ambiente isolado.

As medições de velocidade e os resultados históricos usam protocolos diferentes. Consulte os relatórios antes de comparar desempenho.
