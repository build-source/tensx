# Benchmarks de referência llama.cpp

Resultados BF16 com caminhos locais anonimizados para comparação futura com WMap. O Qwen4 MoE foi medido em CUDA na RTX 4070, build 13304, com 16 threads, 32 tokens e uma repetição por configuração. A configuração com 38 camadas de especialistas na CPU alcançou 15,30 tok/s. Com 40, alcançou 9,93 tok/s. A tabela PLE foi mantida na CPU. O GGUF BF16 temporário não foi preservado.

Os resultados Qwen3 são históricos e foram copiados do snapshot Git identificado em `manifest.json`, com caminhos locais anonimizados. As condições de offload variam entre modelos.

O manifesto contém métricas, parâmetros e hashes dos arquivos. Para verificar a integridade, execute `sha256sum -c SHA256SUMS` neste diretório. Ao comparar, registre contexto, precisão, offload e versão do WMap. A geração do llama-bench começa sem prompt.
