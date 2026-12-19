# Formato TensX v1

O formato armazena um arquivo Safetensors e recursos auxiliares opcionais. A restauração preserva os bytes do arquivo original, incluindo cabeçalho, preenchimento e dados não BF16.

## Estrutura

Todos os inteiros binários usam little-endian. O cabeçalho de 64 bytes contém os campos abaixo.

| Campo | Tamanho |
|---|---:|
| Identificador `TNSX\r\n\x1a\n` | 8 bytes |
| Versão e flags | 4 + 4 bytes |
| Offset e tamanho do manifesto | 8 + 8 bytes |
| SHA-256 do manifesto | 32 bytes |

Os dados começam em um offset alinhado a 128 bytes. O manifesto JSON UTF-8 fica ao final do arquivo. Seus segmentos seguem a ordem dos bytes originais e registram posição, comprimento, hash, nome, tipo e forma quando disponíveis.

## Representações

- `raw` guarda bytes sem transformação.
- `exponent3` guarda quadros de até 1 MiB de origem. Cada quadro tem um comprimento de quatro bytes seguido do fluxo WXE1. O fluxo contém uma tabela de sete expoentes, sinal e fração, códigos de três bits e expoentes literais para escapes.
- `reference` aponta para um segmento anterior não referencial de conteúdo idêntico. O compilador compara integralmente os bytes antes de compartilhar o armazenamento.

O compilador conta os expoentes de cada tensor e escolhe a representação bruta quando o custo codificado não compensa. Recursos opcionais são armazenados com nome simples, offset, tamanho e SHA-256. O manifesto pode registrar identidade, revisão e licença do modelo.

## Verificação

O leitor verifica limites, sobreposição de regiões, versões e hashes dos dados reconstruídos. A restauração de pesos é publicada somente após validar o arquivo completo. Os comandos recusam destinos existentes. Os hashes detectam corrupção acidental e não autenticam o autor do arquivo.

O formato v1 descreve os pesos e recursos. A execução em GPU é implementada separadamente pelo motor Rust/CUDA, que interpreta a arquitetura do modelo. O formato não define uma ABI de kernel.
