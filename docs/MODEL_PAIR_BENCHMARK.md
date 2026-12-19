# Benchmark de modelo original e TensX

O script `scripts/benchmark_model_pair.py` captura cada servidor separadamente pela API compatível com OpenAI. Use o mesmo checkpoint, precisão, máquina, prompts e parâmetros nos dois testes. Registre a revisão exata do checkpoint e as condições de hardware nos argumentos. O servidor precisa fornecer `usage.completion_tokens` no streaming.

Crie um arquivo JSON com uma lista de prompts e execute primeiro o servidor original.

```bash
python3 scripts/benchmark_model_pair.py capture --engine original --url http://127.0.0.1:8000/v1 --model original --checkpoint REPO@REVISAO --precision BF16 --hardware GPU-CPU-RAM --prompts prompts.json --output original.json
```

Encerre o servidor original e inicie o TensX com os mesmos pesos. Depois execute

```bash
python3 scripts/benchmark_model_pair.py capture --engine tensx --url http://127.0.0.1:11434/v1 --model tensx --checkpoint REPO@REVISAO --precision BF16 --hardware GPU-CPU-RAM --prompts prompts.json --output tensx.json
python3 scripts/benchmark_model_pair.py compare --reference original.json --candidate tensx.json
```

A taxa inclui o tempo total da requisição. O tempo até o primeiro texto é registrado separadamente. A comparação verifica as condições declaradas e compara hashes das respostas. Respostas diferentes exigem avaliação adicional de qualidade. Os relatórios não comprovam por si só que os pesos declarados são iguais. Modelos com precisão nativa diferente devem usar a mesma precisão nativa em ambos os motores.

A chave opcional da API é lida de `TENSX_BENCH_API_KEY`. Endpoints externos exigem `--allow-remote` e recebem os prompts.
