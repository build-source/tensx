# TensX 3.0.3

## Alterações

- Renderiza a mensagem padrão do checkpoint Ministral quando a conversa não contém sistema explícito.
- Adiciona a ferramenta `calculate` ao agente, com operações aritméticas e parênteses.
- O agente CLI relê arquivos locais após `write_file`, respeitando hooks e auditoria.
- A opção `agent --require-tool` exige uma chamada bem-sucedida da ferramenta indicada antes de `write_file` ou `edit_file`.
- A opção `agent --tools` limita as ferramentas disponíveis na sessão.
- Os pesos dos modelos permanecem inalterados.

## Validação

- Os quatro exemplos de conversa Ministral coincidiram em texto e tokens com o template oficial.
- As tarefas originais passaram em 8 de 8 execuções com ferramentas limitadas e cálculo obrigatório nas operações aritméticas. A rodada com instrução explícita de usar a calculadora passou em 12 de 12.
- Rust teve 156 testes aprovados e 7 ignorados. Python teve 34 aprovados e 27 ignorados.
- Diferenças numéricas entre CPU e GPU BF16 já observadas continuam sendo uma limitação. Os testes de tarefas não comprovam equivalência numérica completa.

[Relatórios](../reports/ministral-parity/README.md)

## Distribuição

Pacotes Linux x86_64 Studio e Headless com SHA-256. O motor exige driver NVIDIA e bibliotecas CUDA compatíveis.
