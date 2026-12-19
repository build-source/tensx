# TensX 3.0.2

## Alterações

- Ajusta a serialização de ferramentas do Ministral ao template do checkpoint.
- Agrupa mensagens consecutivas de usuário e assistente no formato do template Ministral.
- Adiciona testes isolados de tarefas do agente e diagnósticos BF16/FP32.
- Preserva os pesos e a configuração de inferência.

## Validação e limites

- A suíte Rust executou 154 testes com sucesso e ignorou 7 testes opcionais.
- A suíte Python executou 34 testes com sucesso e ignorou 27.
- O template oficial coincide nos exemplos com sistema explícito e mensagens consecutivas.
- Sem mensagem de sistema, o TensX não insere a mensagem padrão do checkpoint. Esses prompts diferem do template oficial.
- No caso numérico investigado, a referência CPU BF16 empatou os candidatos. A referência FP32 favoreceu o token 2379 por aproximadamente 0,0023. A GPU TensX BF16 favoreceu o token 2860 por 0,0625, com e sem CUDA Graph. A causa exata da diferença de acumulação não foi isolada.
- Nas tarefas reais com ferramentas, o Ministral acertou 7 de 8 execuções. Uma subtração produziu 15 em vez de 53. O relatório inclui os eventos de ferramentas e as verificações de cada execução.

## Distribuição

Pacotes Linux x86_64 Studio, Headless e arquivo de atualização com SHA-256. O driver NVIDIA e as bibliotecas CUDA exigidas pelo motor continuam necessários.

[Relatórios da validação](../reports/ministral-parity/README.md)
