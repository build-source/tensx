# TensX 3.0.6

## Atualizações

- Consulta a página pública de releases quando a API do GitHub retorna 403 ou 429.
- Aceita apenas tags estáveis redirecionadas para o repositório oficial.
- Exige o pacote e o SHA-256 correspondente antes de oferecer atualização automática.
- Interrompe a instalação quando o checksum está ausente, inválido ou diverge.

## Validação

- Testes Rust do atualizador com servidor local e consulta real ao GitHub.
- Testes de acompanhamento de atualização no Studio.

## Distribuição

Pacotes Linux x86_64 Studio e Headless com SHA-256. Instalações antigas do WMap precisam migrar manualmente para TensX uma vez.
