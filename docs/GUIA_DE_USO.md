# Guia de Uso Completo · WMap

Este guia reúne todas as formas práticas de usar o **WMap** no dia a dia: pelo **Chat Web no navegador**, por **IDEs/MCP**, por **requisições HTTP (`curl`, Python, JS)**, pela **linha de comando (`wmap`)**, pelo **serviço `systemd`** e via **Docker / pacote portátil**.

---

## 1. Chat Web no Navegador (Zero Comando)

Com o serviço `wmap.service` rodando em segundo plano, abra no navegador:

- **URL:** `http://127.0.0.1:11434/`

Recursos disponíveis diretamente na tela:
- **Streaming em tempo real** com contador de tokens e `tok/s`.
- **Botão Parar (vermelho):** cancela imediatamente a geração na GPU (`AbortController`).
- **Seletor de Modelo (topo):** alterna entre todos os pacotes `.wmap` descobertos em `data/artifacts/` (`qwen4-35b-a3b-wmap`, `qwen3-4b-wmap`, `qwen3-0.6b-bundle`).
- **Raciocínio (`<think>`):** ativa/desativa cadeia de pensamento (exibida em bloco recolhível separado da resposta final).
- **Temperatura (`0.0` a `1.2`):** `0.0` usa modo determinístico com velocidade máxima (MTP); `> 0.0` ativa amostragem criativa (`top-p`/`top-k`).
- **Botão 📎 (Visão Multimodal):** anexa imagens PNG/JPEG/WebP para descrição, análise de telas e OCR com **3D M-RoPE**.

---

## 2. Conectar IDEs, Agentes MCP e Interfaces (Cursor, Cline, Continue, Roo Code, Open WebUI)

O WMap substitui o Ollama na porta `11434` e fala **API OpenAI** e **API Ollama** simultaneamente.

### Configuração padrão OpenAI-compatible (recomendada para IDEs/MCP)
- **Provider:** `OpenAI Compatible`
- **Base URL:** `http://127.0.0.1:11434/v1`
- **Model ID:** `qwen4-35b-a3b-wmap` *(ou `qwen3-4b-wmap`)*
- **API Key:** qualquer texto (ex.: `wmap`) — ou o valor configurado em `--api-key`, se ativado.

### Configuração padrão Ollama-compatible (ex.: Open WebUI, Continue, scripts Ollama)
- **Ollama URL / Host:** `http://127.0.0.1:11434`
- **Model:** `qwen4-35b-a3b-wmap`

> **Dica:** conversas longas e alternadas entre até **4 abas/IDEs diferentes** reaproveitam automaticamente o **Prefix Cache (VRAM + RAM LRU)**, reduzindo drasticamente o tempo até o primeiro token (TTFT).

---

## 3. Requests HTTP (`curl` e Python)

### 3.1 API Estilo Ollama

#### Listar modelos disponíveis e modelo carregado na GPU
```bash
curl http://127.0.0.1:11434/api/tags
curl http://127.0.0.1:11434/api/ps
```

#### Chat direto (sem `<think>`)
```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen4-35b-a3b-wmap",
  "stream": false,
  "think": false,
  "messages": [
    {"role": "user", "content": "Explique em 3 frases o que é memória virtual."}
  ]
}'
```

#### Chat com raciocínio separado (`message.thinking`) + amostragem + `stop`
```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen4-35b-a3b-wmap",
  "stream": false,
  "think": true,
  "messages": [
    {"role": "user", "content": "Quanto é 37 * 24?"}
  ],
  "options": {
    "num_predict": 512,
    "temperature": 0.6,
    "top_p": 0.9,
    "top_k": 20,
    "stop": ["FIM"]
  }
}'
```

#### Completar prompt simples (`/api/generate`)
```bash
curl http://127.0.0.1:11434/api/generate -d '{
  "model": "qwen4-35b-a3b-wmap",
  "stream": false,
  "prompt": "A capital do Brasil é"
}'
```

---

### 3.2 API Estilo OpenAI (`/v1/chat/completions`)

#### Chat padrão + `max_completion_tokens` + `stop`
```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-wmap",
    "max_completion_tokens": 256,
    "temperature": 0.0,
    "stop": ["```end"],
    "messages": [
      {"role": "system", "content": "Você é um engenheiro Rust sênior."},
      {"role": "user", "content": "Escreva uma função para inverter uma string em Rust."}
    ]
  }'
```

#### Resposta em JSON estruturado (`response_format`)
```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-wmap",
    "response_format": {"type": "json_object"},
    "messages": [
      {"role": "user", "content": "Retorne um JSON com nome e população de São Paulo."}
    ]
  }'
```

#### Visão Multimodal / OCR (`image_url` em base64 ou `file://`)
```bash
IMG_B64=$(base64 -w 0 sua_imagem.png)
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"qwen4-35b-a3b-wmap\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMG_B64}\"}},
        {\"type\": \"text\", \"text\": \"Descreva a imagem e leia o texto visível.\"}
      ]
    }]
  }"
```

#### Exemplo em Python (SDK oficial `openai`)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="wmap")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b-wmap",
    messages=[{"role": "user", "content": "Olá! Resuma suas capacidades."}],
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

---

### 3.3 Saúde e Métricas (Observabilidade)

```bash
# Saúde em JSON (modelo ativo, modelos disponíveis, fila, VRAM livre/total, uptime)
curl http://127.0.0.1:11434/health

# Métricas Prometheus (requests, tokens, cancelamentos, VRAM, MoE cache, Prefix Cache)
curl http://127.0.0.1:11434/metrics
```

---

## 4. Linha de Comando Direta (`wmap` estilo `llama-cli`)

Após rodar `./install.sh`, o comando `wmap` fica disponível globalmente em `~/.local/bin/wmap` (de qualquer pasta).

> **Atenção sobre VRAM:** o serviço `wmap.service` já mantém o `Qwen4-35B-A3B` carregado na RTX 4070. Antes de rodar `wmap run` ou `wmap bench` diretamente na GPU, pause o serviço com `systemctl --user stop wmap` (e volte com `systemctl --user start wmap` quando terminar).

### Executar geração direta no terminal (`wmap run`)
```bash
# Texto com Qwen4-35B-A3B (BF16 sem perdas + prewarm + MTP)
wmap run /home/claudinei/Computadores/BUILDSOURCE/compilador-modelo/data/artifacts/qwen4-35b-a3b-wmap \
  --prompt "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nExplique o que é CUDA.<|im_end|>\n<|im_start|>assistant\n<think></think>" \
  --tokens 256 --max-seq 4096 --expert-cache 1220 --prewarm --spec-k 1

# Multimodal com imagem local (--image)
wmap run /home/claudinei/Computadores/BUILDSOURCE/compilador-modelo/data/artifacts/qwen4-35b-a3b-wmap \
  --image ./minha_imagem.png \
  --prompt "Descreva esta imagem em português." \
  --tokens 128 --expert-cache 1220 --prewarm --spec-k 1

# Com amostragem criativa
wmap run /home/claudinei/Computadores/BUILDSOURCE/compilador-modelo/data/artifacts/qwen3-4b-wmap \
  --prompt "Escreva um poema curto sobre tecnologia." \
  --tokens 128 --temperature 0.7 --top-p 0.9 --top-k 20 --seed 42
```

### Subir servidor manualmente (`wmap serve`)
```bash
# Modo multi-modelo (carrega Qwen4 na largada e permite trocar para outros .wmap da pasta sob demanda)
wmap serve /home/claudinei/Computadores/BUILDSOURCE/compilador-modelo/data/artifacts/qwen4-35b-a3b-wmap \
  --models-dir /home/claudinei/Computadores/BUILDSOURCE/compilador-modelo/data/artifacts \
  --host 127.0.0.1 --port 11434 --max-seq 4096 --expert-cache 1220 \
  --prewarm --spec-k 1 --max-queue 8 --name qwen4-35b-a3b-wmap

# Opção com chave de API obrigatória (Bearer ou X-API-Key)
wmap serve ... --api-key "sua-chave-secreta"
```

### Compilar, inspecionar, verificar e restaurar modelos `.wmap`
```bash
# Compilar um checkpoint HuggingFace (.safetensors) para .wmap (100% sem perdas)
wmap compile ./meu-modelo-hf ./meu-modelo-wmap --model-id org/meu-modelo --license Apache-2.0

# Inspecionar metadados, tensores e redução de tamanho
wmap inspect ./meu-modelo-wmap

# Validar integridade SHA-256 bit a bit de todos os shards e tensores
wmap verify ./meu-modelo-wmap

# Restaurar de volta para os arquivos .safetensors originais bit a bit
wmap restore ./meu-modelo-wmap ./modelo-restaurado

# Benchmark completo (TTFT, decode tok/s, p95, VRAM)
wmap bench ./meu-modelo-wmap --length 2048 --tokens 256 --warmups 3 --repeats 10
```

---

## 5. Gerenciar o Serviço Permanente (`systemd --user`)

O serviço já está instalado, habilitado (`enabled`) e com `Linger=yes` (sobe automaticamente no boot):

```bash
# Ver status atual
systemctl --user status wmap

# Acompanhar logs em tempo real
journalctl --user -u wmap -f

# Reiniciar, pausar ou iniciar manualmente
systemctl --user restart wmap
systemctl --user stop wmap
systemctl --user start wmap
```

---

## 6. Docker e Pacote Portátil (Outras Máquinas Linux + NVIDIA)

### Pacote portátil (sem instalar Rust nem Python)
```bash
# Gerar tarball (binário wmap + 4 bibliotecas CUDA runtime)
./scripts/package_release.sh
# Arquivo gerado: dist/wmap-linux-x86_64-cuda12.tar.gz

# Em outra máquina Linux com driver NVIDIA:
tar -xzf wmap-linux-x86_64-cuda12.tar.gz
./wmap-linux-x86_64-cuda12/wmap serve /caminho/modelo.wmap --port 11434 --prewarm --spec-k 1
```

### Container Docker (CUDA 12.6, zero Python)
```bash
docker build -t wmap-server .
docker run --gpus all -p 11434:11434 -v $(pwd)/data/artifacts:/models wmap-server
```
