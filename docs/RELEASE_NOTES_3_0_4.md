# TensX 3.0.4

## Correções

- O chat inicia a resposta HTTP antes de aguardar o carregamento e a fila do modelo.
- O streaming envia sinais de atividade a cada 10 segundos durante a espera e a geração.
- O Studio mostra mensagens legíveis para HTTP 524 e erros de streaming, sem exibir páginas HTML na conversa.
- Falhas após o início do streaming são enviadas como eventos de erro. Requisições sem streaming preservam os códigos HTTP.

## Validação

- Rust: 158 testes passaram e 6 foram ignorados.
- Studio: 25 testes passaram.
- Perfis e capacidades dos binários empacotados: 7 testes passaram.
- O teste HTTP isolado confirmou o primeiro evento, o erro estruturado e o status HTTP sem streaming. Os hashes SHA-256 dos pacotes foram conferidos.
- O teste HTTP isolado usa um catálogo vazio. A validação não reproduz um carregamento real de 125 segundos pelo túnel Cloudflare.

## Distribuição

Pacotes Linux x86_64 Studio e Headless com hashes SHA-256. A inferência exige GPU NVIDIA e bibliotecas CUDA compatíveis. Os pesos dos modelos permanecem inalterados.
