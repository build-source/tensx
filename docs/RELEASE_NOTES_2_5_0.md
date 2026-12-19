# TensX Studio 2.5.0

## Novidades

- Melhorias na execução MoE do Qwen4 BF16, com ordem estável de acumulação e cache de especialistas.
- Perfil `serve --inference-only` com autenticação obrigatória, fila limitada e automações do Studio desativadas.
- Wrapper Linux `tensx-inference` e exemplo de serviço systemd por usuário.
- Validação de integridade, testes de API e comparação de respostas com llama.cpp.

## Desempenho

Na RTX 4070, o serviço Qwen4 com pré-aquecimento mediu 23,52–25,59 tokens/s em três prompts curtos. O benchmark llama.cpp BF16 salvo mediu 15,30 tokens/s com outro protocolo e offload. Consulte o [benchmark](https://github.com/build-source/tensx/blob/v2.5.0/reports/BENCHMARK_WMAP_2_5_0.md) para as condições e limitações.

Os pesos BF16 permanecem sem quantização. O bundle Qwen4 já publicado no Hugging Face corresponde ao manifesto validado.

## Instalação

Os arquivos da release incluem instaladores e pacotes para Linux e Windows. Consulte o [guia de uso](https://github.com/build-source/tensx/blob/v2.5.0/docs/GUIA_DE_USO.md) e o [guia de operação](https://github.com/build-source/tensx/blob/v2.5.0/docs/RELEASE_CANDIDATE.md). A inferência requer driver NVIDIA e bibliotecas CUDA compatíveis.

O pré-aquecimento pode fixar dezenas de GiB de RAM. A avaliação ampla de qualidade e o teste prolongado de carga continuam recomendados antes de uma implantação de produção em larga escala.
