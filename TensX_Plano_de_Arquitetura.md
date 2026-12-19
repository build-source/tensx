# TensX · Compilador de pesos sem perdas para modelos densos e MoE

> Documento histórico de pesquisa. Para o estado atual, consulte o [README](README.md) e o [guia de uso](docs/GUIA_DE_USO.md).


**Plano de pesquisa e engenharia · Revisão 1.0 · 16 de dezembro de 2026**

## 1. Decisão de produto

Executar o modelo original com menos memória e mais velocidade, preservando integralmente seus pesos e seu comportamento, é o objetivo do TensX. A proposta é compilar os parâmetros publicados em uma representação binária reversível, organizada conforme a ordem em que a GPU os consome. O modelo continua com as mesmas camadas, dimensões, parâmetros, vocabulário e funções matemáticas.

**A aprovação depende dos três resultados simultâneos.** O arquivo deve encolher, o uso real de VRAM deve cair e a geração deve acelerar, sem perda de fidelidade. Uma economia de disco isolada não aprova o projeto.

A investigação terá duas frentes em BF16 nativo. Modelos MoE são a prioridade para reduzir a VRAM. Um modelo denso menor servirá de controle para isolar o ganho do formato. Se o modelo de interesse tiver sido publicado em FP16 ou FP32, preservar esse formato de origem e desenhar um método próprio para ele. Converter para BF16 antes de medir viola o requisito. Um Q4 derivado também não serve como referência do original.

### Resumo para transferir o projeto

- **Nome e extensão provisórios** — TensX, arquivo `.tensx`. A arquitetura nova é a de representação e execução. O modelo de origem permanece matematicamente verificável.
- **Hipótese de maior impacto** — em MoE, combinar páginas de especialistas compactadas sem perdas, índices locais e cache adaptativo. Reduzir as transferências é tão importante quanto reduzir o arquivo.
- **Pergunta decisiva** — os pesos reais têm padrões suficientes para que os bytes e o tempo economizados superem o custo das referências e da reconstrução?
- **Primeira tarefa** — medir essa redundância por matriz e por especialista. A seção 12 contém a instrução pronta para a próxima etapa.
- **Estado** — planejamento. Um ensaio sintético de representação em CPU está registrado na seção 6. O formato completo, o executor de GPU e o chat ainda não existem.

### Critérios de decisão propostos

As metas abaixo são sugestões de engenharia. Os números de desempenho ainda precisam ser medidos.

| Medida | Condição para aprovar a primeira versão | Meta de pesquisa |
|---|---|---|
| Pesos e metadados | Zero bits divergentes na reconstrução integral de todos os tensores. Tipos, dimensões, nomes, aliases e configuração preservados. | Mesma exigência em cada novo modelo |
| Inferência determinística | Logits idênticos bit a bit e mesmos IDs de tokens em todos os casos da suíte, no ambiente de referência fixado | Ampliar testes sem flexibilizar a igualdade |
| Pacote completo de pesos | Pelo menos 20% menor, incluindo tabelas, índices, alinhamento, exceções e tensores intactos | Atingir ou superar 30% |
| Memória | Pelo menos 20% menos VRAM residente dos pesos e 15% menos pico total de VRAM no cenário principal | Aumentar o modelo ou contexto que cabe na mesma placa |
| Geração | Pelo menos 10% mais tokens/s de mediana, com vantagem reproduzível | 20% ou mais |
| Entrada do prompt | Tempo até o primeiro token e latência p95 por token sem regressão superior a 5% | Reduzir ambas |

**Controle denso sugerido.** Qwen3-4B original em BF16, uma NVIDIA RTX 4070, uma sequência por vez, 2.048 tokens de entrada e 256 passos de geração. Registrar a versão da placa, a VRAM disponível e o ambiente real antes do teste. Ambas as versões devem caber integralmente na GPU para a comparação principal.

**Cenário MoE sugerido.** Qwen3-30B-A3B original em BF16, sob um limite de VRAM que também se aplica à referência híbrida. Usar a mesma RAM disponível e conferir a viabilidade da carga antes do teste. A meta de tamanho no disco considera todos os especialistas. Fixar a quantidade de requisições, o limite de contexto e os demais parâmetros. As metas de memória valem para o mesmo trabalho concluído. Em um modo adicional de capacidade, permitir que o cache use a VRAM liberada e registrar a velocidade à parte. A meta de velocidade compara o desempenho com a melhor referência exata viável na máquina.

## 2. O que seria criado

O produto teria três partes.

1. **Compilador offline.** Abre os arquivos originais em modo de leitura, identifica o tipo real de cada tensor, mede a distribuição dos bits e escolhe uma representação por matriz. Pode gastar tempo na conversão, que ocorre uma vez por revisão dos pesos.
2. **Formato binário.** Guarda um manifesto, uma tabela de tensores e blocos prontos para acesso independente. Uma matriz pode ficar no formato original quando a compressão custar mais espaço ou tempo.
3. **Executor de GPU.** Lê o bloco já compactado, recupera os bits necessários em registradores ou memória compartilhada e usa os pesos imediatamente na multiplicação. É proibido manter uma segunda cópia integral descompactada em VRAM.

A ideia de uma linguagem própria entra como uma pequena tabela de operações de leitura. Cada identificador seleciona uma rotina compilada previamente. A decisão ocorre por matriz ou grupo de blocos, evitando interpretar comandos para cada peso. Rust é uma opção para o compilador. CUDA C++ é o primeiro candidato para a GPU. Só recorrer a PTX ou Assembly depois de localizar um gargalo mensurável.

### Exemplo de uso pretendido

Ao receber uma pergunta, a GPU lê os dados compactos de uma matriz da primeira camada, calcula sua contribuição e reutiliza os registradores para o próximo bloco. A cada novo token, repete o processo diretamente sobre os dados compactos. A economia de tempo depende de a leitura evitada pagar o custo da reconstrução.

## 3. Proposta central — mapa de pesos e especialistas

**Extensão de trabalho sugerida — `.tensx`**. O arquivo descreve como localizar, reconstruir e consumir cada parte do modelo. É um formato de dados versionado, sem código nativo executável embutido. A extensão é provisória e sua disponibilidade como nome comercial não foi verificada. O plano pressupõe um leitor próprio. Suporte de outros programas dependerá de integração posterior.

A pergunta central muda de “como guardar esta matriz?” para “qual é a menor descrição exata que permite calcular esta parte da rede dentro do tempo disponível?”. A representação física pode mudar completamente. O significado matemático de cada operação do modelo original permanece verificável.

| Seção do arquivo | O que contém | Quando o executor lê |
|---|---|---|
| Identidade | Versão, revisão, integridade, dimensões e tipos | Abertura |
| Grafo de operações | Ordem, dependências, referências a parâmetros, normalização, atenção e roteamento | Planejamento da execução |
| Mapa de pesos | Identificadores lógicos, tamanhos, métodos, posições relativas e alinhamento | Acesso direto |
| Padrões compartilhados | Trechos exatos usados várias vezes e pequenas tabelas de códigos | Uma vez por grupo, conforme a demanda |
| Blocos e correções | Dados compactos, exceções literais e trechos nativos | Durante a operação consumidora |
| Índice de especialistas | Camada, especialista, projeção e páginas necessárias | Após a decisão do roteador ou na antecipação de leitura |
| Recursos auxiliares | Configuração, tokenizador, modelo de conversa e informações de restauração | Abertura e exportação |

O compilador agrupa blocos com o mesmo método em regiões contínuas, com um índice que preserva suas posições lógicas. Não gravar endereços físicos de GPU. Eles mudam entre carregamentos. Usar deslocamentos relativos no arquivo e índices curtos dentro de uma região. O executor é responsável por mapear cada área para VRAM ou RAM.

### 3.1. Dicionário de blocos com diferenças exatas

Um peso BF16 ocupa dois bytes. Substituí-lo por um endereço de quatro bytes dobraria o custo. O endereço começa a ser interessante quando representa **muitos pesos de uma vez**.

Considere 16 pesos que ocupam 32 bytes. Um índice local de dois bytes escolhe um padrão, uma máscara de dois bytes indica posições diferentes e três valores literais consomem seis bytes. A descrição ocupa dez bytes. Para dez blocos que compartilhem a mesma base de 32 bytes e precisem de três correções cada, o custo seria 132 bytes, contra 320 originais, uma economia de 58,75% antes dos demais índices. **É uma condição ilustrativa. A frequência desse padrão em modelos reais é desconhecida.**

O compilador deve procurar, nesta ordem, blocos idênticos, blocos com poucas diferenças e padrões repetidos de campos específicos, especialmente expoentes. Confirmar igualdade por comparação integral, mesmo quando a busca usar hashes. Experimentar padrões de 8, 16, 32 e 64 pesos. Cobrar o armazenamento do dicionário, máscaras, referências, correções, preenchimento e leituras extras. Não permitir referências recursivas ou cadeias entre especialistas.

### 3.2. Um modo mais ambicioso — gerar um bloco e guardar apenas o que faltar

Para cada grupo de matrizes semelhantes, testar se uma regra determinística pequena consegue prever os bits de um bloco a partir das coordenadas. Exemplos incluem uma palavra comum por coluna, uma tabela de expoentes por linha ou uma base compartilhada por um grupo de especialistas. Registrar a diferença binária exata entre a previsão e os dados reais, por operação XOR. A mesma operação recupera o original.

Não basta que a previsão fique numericamente próxima. É preciso que a regra, seus parâmetros e as diferenças comprimidas ocupem juntos menos bytes e exijam menos tempo que o melhor método anterior. Se as diferenças se comportarem como ruído, abandonar o candidato. Uma semente, sozinha, não reproduz pesos arbitrários aprendidos durante o treinamento.

### 3.3. Reutilização de cálculo

Se duas saídas precisarem do mesmo trecho de pesos aplicado ao mesmo trecho de entrada, estudar o reaproveitamento dos produtos. Reutilizar somas parciais somente se os operandos, a ordem de redução e a precisão coincidirem com os da referência. Repetir um peso em posições com ativações diferentes permite compartilhar o armazenamento, mas em geral ainda exige duas multiplicações.

## 4. Caminho prioritário para reduzir a VRAM — MoE nativo

Em um modelo Mixture of Experts, o roteador escolhe alguns especialistas por token e por camada. O objetivo é guardar todos os especialistas de modo reversível e trazer para a GPU uma parcela deles. **O roteador publicado continua decidindo.** O executor decide somente onde estão os dados e quando buscá-los.

Não converter automaticamente um modelo denso em MoE. Desligar partes de uma rede densa pode mudar a resposta. Em redes densas, a economia deve vir da representação, da reutilização exata e do agendamento das operações.

### Estudo de caso — Qwen3-30B-A3B

O modelo tem aproximadamente 30,5 bilhões de parâmetros totais e 3,3 bilhões ativados por token. São 48 camadas, cada uma com 128 especialistas, dos quais 8 são escolhidos por token. Os 3,3 bilhões já incluem operações compartilhadas. Selecionar 8 de 128 especialistas não significa que o arquivo inteiro caia para 1/16 do tamanho.

| Conta de planejamento | Resultado aproximado |
|---|---:|
| Pesos totais se armazenados em BF16 | 61 GB decimais |
| Pacote caso a economia global seja de 30% | 42,7 GB decimais |
| Um especialista com três projeções de 2.048 × 768 em BF16 | 9 MiB |
| O mesmo especialista com redução hipotética de 30% | 6,3 MiB |
| Seleções por token em 48 camadas | 384 |
| Tráfego de especialistas sem acertos de cache, no cenário de 30% | 2,36 GiB por token |
| Tráfego com 90% de acertos, sem leituras especulativas desperdiçadas | 0,236 GiB por token |

Os valores de 30% e 90% são cenários para dimensionamento, não resultados. A GPU pode usar muito menos memória que o tamanho total do pacote e ainda assim ficar lenta esperando transferências. Medir a largura de banda sustentada da máquina. A 20 GiB/s efetivos, por exemplo, os dois volumes exigiriam cerca de 118 ms e 12 ms de transferência por token, antes de considerar sobreposição, contenção e cálculo.

### Estratégia de execução

1. **Manter residentes** o roteador, os pesos compartilhados que compensarem, o cache de atenção, os espaços temporários e uma reserva de segurança. A capacidade restante define o orçamento de especialistas. Se faltar espaço, registrar quais componentes foram deslocados.
2. **Armazenar os especialistas em páginas independentes.** A chave lógica é camada, especialista, projeção e número da página. Manter na RAM o restante do pacote, se couber. Evitar depender de leituras do SSD a cada token.
3. **Aproveitar a localidade.** Comparar uma divisão fixa de VRAM por camada, uma fila por uso recente e uma política que considere frequência, tamanho e tempo de transferência evitado por byte. Medir com cache vazio e aquecido.
4. **Antecipar cópias, nunca escolhas.** Um preditor pode pedir uma página provável enquanto a GPU calcula a camada anterior. Se errar, buscar o especialista exigido pelo roteador. Jamais trocar, eliminar ou reduzir a quantidade de especialistas ativos para atingir uma meta.
5. **Compartilhar o que for igual.** Testar uma base de blocos comuns a vários especialistas e diferenças reversíveis, cobrando todos os acessos. Uma página fria só pode depender de uma base já residente ou contabilizada no custo de sua busca.
6. **Priorizar rotas que se repetem.** Testar se páginas de especialistas frequentemente selecionados juntos se beneficiam de leituras contíguas. Comparar com um índice simples e desativar antecipações que desperdicem tráfego.
7. **Preservar a soma final.** Conferir IDs e ordem dos especialistas, coeficientes de mistura, estados intermediários e saídas. Executar especialistas na CPU é uma opção experimental apenas se reproduzir a aritmética de referência.

### Como distinguir a origem do ganho

Comparar quatro execuções com o mesmo orçamento de memória, pesos, contexto e sequência de entrada.

| Ensaio | Representação | Política de residência |
|---|---|---|
| A | BF16 original | Transferência sob demanda com política simples |
| B | Compacta exata | Mesma política simples |
| C | BF16 original | Cache e antecipação propostos |
| D | Compacta exata | Cache e antecipação propostos |

Comparar D também com o executor BF16 híbrido mais rápido disponível que caiba na mesma máquina. Não atribuir à compressão uma redução causada por armazenar dados em RAM. O relatório precisa separar disco, RAM, VRAM, bytes por token, taxa de acerto, antecipações desperdiçadas e tempo esperando dados.

## 5. Método de referência — intervalos e correções distribuídas

Um peso BF16 tem 16 bits. Um codifica o sinal, oito o expoente e sete a fração. A proposta trata os bits de cada peso como uma palavra inteira, sem arredondamento. A parte sem o sinal ocupa 15 bits.

Agrupar 256 pesos em uma matriz de **8 linhas por 32 colunas**. Procurar um intervalo de 1.024 códigos consecutivos que contenha a maior quantidade de valores sem sinal. Para cada posição, guardar o sinal e os dez bits inferiores da distância modular ao início desse intervalo. Os cinco bits restantes são a correção. Quando ela vale zero, nenhum dado adicional precisa ser escrito para aquela posição.

### Regra reversível

Considere `u` a palavra de 15 bits sem o sinal e `B` a base escolhida para o bloco.

| Informação | Definição |
|---|---|
| Distância modular | `d = (u − B) mod 32768` |
| Resíduo de dez bits | `r = d mod 1024` |
| Correção de cinco bits | `q = piso(d / 1024)` |
| Reconstrução | `u = (B + r + 1024 × q) mod 32768` |

Recolocar o bit de sinal original no fim. A identidade decorre da divisão inteira com resto. Ela também preserva os padrões de zero negativo, infinitos, subnormais e NaNs, desde que o caminho de armazenamento nunca converta esses bits em números de outro tipo.

**Exemplo.** Com base 15.000, o código 15.127 exige resíduo 127 e correção zero. O código 16.151 tem o mesmo resíduo 127, mas correção 1. A correção permite recuperar os dois exatamente. Descartá-la tornaria o método incompatível com o projeto.

### Como localizar cada correção sem procurar em uma lista

Reservar 32 posições de um byte por bloco. Cada correção usa três bits para a linha e cinco para o valor de `q`. A coluna fica implícita na posição, determinada pela regra abaixo.

**Posição = (coluna + linha × passo) mod 32**

O compilador testa primeiro o passo zero. Se duas correções disputarem a mesma posição, tenta os passos de 1 a 31. A GPU conhece o passo e a posição lógica do peso. Ela consulta um único endereço e só aceita a correção se a linha gravada coincidir. Um byte vazio vale zero. O mapeamento é uma permutação das colunas de cada linha, portanto uma correção nunca se confunde com outra coluna da mesma linha.

Se houver mais de 32 correções ou nenhum passo resolver as colisões, armazenar o bloco inteiro em BF16. Jamais descartar uma exceção. A contribuição a investigar é a combinação de janela sobre os códigos de magnitude, distribuição pré-calculada de correções e consumo direto pela GPU. A novidade científica ou patenteável dessa combinação não foi demonstrada.

### Orçamento de um bloco

| Componente | Bytes | Função |
|---|---:|---|
| Oito bits inferiores do resíduo por peso | 256 | Leitura regular |
| Dois bits superiores do resíduo e sinal por peso | 96 | Completa a parte comum |
| Correções distribuídas | 32 | Uma posição por coluna lógica |
| Descritor separado | 4 | Base, passo e modo, ou referência ao complemento bruto |
| **Bloco compacto** | **388** | **12,125 bits por peso** |
| **BF16 original** | **512** | **16 bits por peso** |
| Bloco bruto dentro do formato | 516 | 384 bytes no corpo, 128 de complemento e 4 de descritor |

Separar a tabela de descritores do corpo. Assim, o corpo compacto ocupa 384 bytes, em três regiões de 128 bytes. Alinhar o início de cada região e incluir todo o preenchimento no custo medido. Para matrizes com bordas incompletas, manter as bordas em BF16 sem inventar parâmetros.

Com uma fração `f` de blocos brutos, o custo médio é `388 + 128 × f` bytes antes dos custos externos. Para atingir 20% de economia na matriz, `f` deve ficar abaixo de aproximadamente 16,9%, com margem para os demais gastos. Se uma matriz não compensar, gravá-la diretamente no modo nativo, sem os descritores por bloco.

## 6. O quanto o método de referência pode melhorar

A variante de 388 bytes tem **limite de 24,22% de economia nos blocos elegíveis**. Não consegue reduzir um modelo inteiro pela metade. Um exemplo idealizado com oito bilhões de parâmetros BF16 ocuparia 16 GB originalmente e 12,125 GB com todos os blocos compactos. São GB decimais, antes de cache KV, buffers, alinhamento e demais despesas. Essa conta sozinha não garante que o modelo caiba em uma placa específica.

Se uma multiplicação fosse limitada exclusivamente pela leitura dos pesos, com largura de banda constante e reconstrução gratuita, a relação de bytes daria `512 / 388 ≈ 1,32×`. Se essa leitura representasse 70% do tempo original, o mesmo exercício daria cerca de `1,20×` no conjunto. Esses cenários ilustram o potencial de reduzir tráfego. Cronometrar o executor completo é indispensável.

### Evidência preliminar e seus limites

Um ensaio exploratório em CPU, anterior a este plano, comparou os bytes restaurados com os de entrada. Incluiu todos os 65.536 padrões individuais de BF16 em blocos compactáveis. Isso testa o alfabeto de entrada, sem cobrir todas as combinações possíveis de 256 pesos.

| Dados sintéticos | Entrada | Resultado | Diferenças de bytes |
|---|---:|---:|---:|
| Distribuição normal, passo fixo zero | 1.048.576 B | 810.272 B | 0 |
| Mesmos dados, escolha do passo | 1.048.576 B | 794.656 B | 0 |
| Bits uniformes, com descritores | 131.072 B | 132.128 B | 0 |

Na distribuição normal, a escolha do passo evitou 122 blocos brutos entre 2.048. A economia passou de 22,73% para 24,22%. Nos bits uniformes, houve aumento de 0,81%. Os totais incluem um cabeçalho experimental de 32 bytes por fluxo. Não houve teste com pesos treinados de um LLM, inferência real ou medição de GPU. O ensaio serve para escolher o próximo experimento.

### Referência externa para decidir se vale continuar

O estudo DFloat11 relata aproximadamente 30% de redução em modelos originalmente BF16. O projeto NWC relata 8,10 GB contra 5,67 GB de VRAM e 45 contra 55 tokens/s para Qwen3-4B em uma RTX 4070. Esses resultados pertencem aos autores, em configurações diferentes. Reproduzir pelo menos uma referência na máquina de teste. Uma variante que economize 24% precisa demonstrar outra vantagem concreta, como menor latência, menor tráfego no MoE ou maior simplicidade de execução.

### Segunda hipótese para ir além de 24,22%

O primeiro custo a investigar são os 32 bytes de correções reservados mesmo quando poucos são usados. Comparar três alternativas no mesmo conjunto de matrizes.

- **Correções fixas.** Manter os 32 bytes. É a referência de acesso regular.
- **Correções agrupadas.** Compartilhar uma área de correções entre blocos vizinhos com contagem e deslocamento por bloco. Medir se o ganho de tamanho paga os acessos extras.
- **Expoentes por frequência.** Preservar sinal e fração, testar dicionários por matriz e comprimir o expoente com códigos curtos para valores comuns e exceções literais para os demais. Comparar com DFloat11 e ZipServ.

Mesmo removendo todos os 32 bytes da primeira variante, restariam 356 bytes por bloco com descritor. Para atingir 30% no pacote completo será preciso reduzir outros custos ou selecionar outro método em parte das matrizes. Para reduzir BF16 pela metade seria preciso chegar a 8 bits por peso, já contando toda a informação auxiliar. Antes de perseguir essa meta, medir se há redundância adicional utilizável nos pesos reais. Nenhuma técnica reversível consegue encurtar todas as entradas possíveis.

## 7. Requisitos do arquivo e da execução

**Manifesto.** Guardar identificador e revisão do modelo, licença, hashes dos arquivos originais, versão do formato, ordem dos bytes, configuração, tokenizador, modelo de conversa, mapa de arquivos e pesos compartilhados. Não duplicar uma matriz compartilhada.

**Índice de tensores.** Registrar nome, forma, tipo, disposição, ordem de varredura, método, intervalos de bytes, comprimentos, alinhamento, localização das bordas e hash dos dados originais. Manter as informações necessárias para restaurar o contêiner original byte a byte, inclusive cabeçalhos e preenchimentos.

**Dados.** Separar descritores, corpos alinhados, complementos brutos, bordas e tensores nativos. Usar endereçamento suficiente para modelos maiores que 4 GB. Rejeitar versões desconhecidas, índices fora dos limites e dados corrompidos antes da execução.

**Executor.** Começar pela geração de um token por vez. Um grupo de 32 threads coopera sobre 8 linhas e 32 colunas. Cada thread lê três palavras de 32 bits do corpo e reutiliza uma ativação em oito produtos. No passo zero, o byte de correção já é local. Nos passos diferentes de zero, avaliar comunicação entre threads. Preservar a ordem da soma e a precisão da referência. Para o processamento inicial do prompt, medir um caminho próprio de multiplicação matriz-matriz.

**Política de escolha.** O compilador mede os métodos por formato de matriz e GPU. Escolhe o menor que respeite os testes de fidelidade e tempo. Quando nenhum servir, mantém o caminho BF16 nativo. Se o conjunto não atingir os três objetivos, registrar a hipótese rejeitada.

## 8. Como procurar mais velocidade

A velocidade tem duas fontes independentes. A primeira é evitar leituras, cópias e esperas. A segunda é aproveitar melhor cada leitura dos pesos.

- **Geração de um token.** Medir a operação que lê, reconstrói e multiplica no mesmo kernel. Comparar com a versão que primeiro descompacta um bloco para um buffer e depois multiplica. Observar tráfego real, uso de registradores, ocupação e acessos desalinhados.
- **Processamento do prompt.** Reutilizar cada bloco reconstruído entre vários tokens do prompt. Testar separadamente porque uma estratégia eficiente para geração pode ser lenta para processar a entrada.
- **Geração de vários tokens.** Como experimento independente, propor continuações usando sequências já vistas no contexto, sem adicionar outro modelo. O original precisa verificar os candidatos. Aceitar apenas o prefixo que coincide com a referência determinística, desfazer o restante do cache e comparar os logits também. Desligar se mudar a aritmética ou se a aceitação baixa prejudicar a velocidade. Não atribuir esse ganho à compressão.
- **Conversas repetidas.** Reutilizar o cache de um prefixo somente com identidade de modelo, versão, tokens, posições, máscara e configurações compatíveis. Isolar sessões. Reportar à parte dos testes iniciados do zero.

## 9. Plano de trabalho com critérios de parada

### Etapa 0 — Fixar o original

Registrar revisão imutável e hashes do checkpoint, configurações, tokenizador, dependências, hardware, drivers, kernels e modo determinístico. Definir um executor de referência BF16 realista. Verificar repetibilidade antes de comparar. Se o próprio original variar, resolver a fonte de variação ou marcar o teste como inconclusivo. Não diminuir a exigência de igualdade silenciosamente.

**Entrega futura.** Manifesto e resultados reproduzíveis do original.

### Etapa 1 — Descobrir se os dados permitem uma redução grande

Começar pelo Qwen3-0.6B BF16 para reduzir custo. Em seguida, amostrar matrizes de atenção, projeções, embeddings e especialistas de diferentes camadas dos modelos-alvo. Fixar a semente da amostragem. Separar os dados usados para escolher tabelas dos usados para avaliar a generalização. Se a tabela for específica da matriz, cobrar seu custo integral.

Medir frequências dos padrões completos e dos campos do BF16, entropia por tipo de matriz, blocos idênticos, distância aos padrões mais próximos, exceções, colisões e repetição entre especialistas. Avaliar as distribuições de acessos reais por camada. Um histograma isolado não é uma prova do limite de todas as arquiteturas possíveis.

**Decisão.** Priorizar o candidato que economiza bytes líquidos e tem acesso paralelo simples. Se nenhum cenário mostrar caminho para 20% no pacote completo, revisar a hipótese antes de investir em CUDA. Se o dicionário não for competitivo, descartá-lo mesmo que funcione em exemplos didáticos.

### Etapa 2 — Comprovar a reversibilidade

Definir um fluxo de conversão e restauração em CPU. Cobrir pesos compartilhados, matrizes pequenas, dimensões incompletas, zeros com sinal, subnormais, NaNs, infinitos, blocos uniformes, aleatórios e adversariais. Testar também dados truncados ou corrompidos.

**Decisão.** Comparação integral de bytes e SHA-256 por tensor e por arquivo restaurado. Qualquer divergência bloqueia a etapa seguinte. Relatar o tamanho final do pacote e o tempo de compilação.

### Etapa 3 — Isolar um único cálculo de GPU

Escolher uma projeção grande e representativa. Comparar BF16 nativo otimizado, reconstrução separada e execução fundida. Usar a mesma entrada, precisão, ordem de operações e política de acumulação. Medir também uma matriz difícil e uma que permaneça nativa.

**Decisão.** Exigir saída bit a bit idêntica e redução de tempo reproduzível antes de portar todas as camadas. Se a reconstrução consumir o ganho, mudar a disposição dos dados ou abandonar o método para aquela forma de matriz.

### Etapa 4 — Testar um modelo denso de ponta a ponta

Passar do modelo pequeno para Qwen3-4B. Conferir saídas de camadas em pontos fixos, logits completos, IDs de tokens e estado de cache. Medir compilação, carregamento, processamento da entrada e geração separadamente.

**Decisão.** Aplicar simultaneamente os critérios da seção 1. Se um critério falhar, registrar o gargalo e a próxima hipótese de menor custo.

### Etapa 5 — Testar MoE com memória limitada

Antes de desenvolver o executor híbrido, reproduzir sequências reais de seleção de especialistas em uma simulação de cache. Variar capacidade, distribuição de páginas e antecipação. Usar registros de acesso separados para calibrar e medir. Se o tráfego previsto inviabilizar a latência desejada, corrigir a política antes da integração.

Executar então os ensaios A a D da seção 4. Manter as decisões reais do roteador. Separar o teste com uma conversa dos testes concorrentes, em que a união dos especialistas requisitados pode aumentar bastante.

**Decisão.** Exigir os mesmos caminhos de roteamento e resultados. Comparar velocidade e VRAM contra a referência híbrida. Uma configuração que apenas consegue carregar o modelo deve ser classificada como ganho de capacidade.

### Etapa 6 — Compatibilidade e chat

Somente depois da validação, especificar leitor de arquivos, ferramenta de inspeção, restauração do original, interface de linha de comando e API local de geração. A interface de chat consumirá a API. Suporte a outros executores exigirá um leitor e operações próprias para o formato. Nenhuma integração deve expandir silenciosamente todo o modelo na VRAM.

## 10. Protocolo mínimo de avaliação

- **Carga.** Usar prompts em português, programação, matemática, JSON e conversas longas. Incluir conteúdo pouco repetitivo e sequências repetidas. Fixar IDs de entrada e controlar a quantidade de passos. Testar 512, 2.048 e 8.192 tokens de entrada onde couberem.
- **Fidelidade.** Comparar logits com a mesma sequência de tokens fornecida aos dois executores e fazer uma segunda rodada de geração livre determinística. Testar empates, critérios de parada e roteamento. A igualdade dos testes não demonstra todos os prompts possíveis. A prova de reversibilidade dos pesos é independente dessa validação.
- **Repetibilidade.** Usar pelo menos cinco aquecimentos e trinta medições pareadas por cenário principal. Alternar a ordem das versões. Registrar mediana, p95, variação, condições térmicas e intervalo de confiança da diferença de velocidade. Sincronizar a GPU nas fronteiras dos testes.
- **Memória.** Medir separadamente bytes de arquivo, RAM do processo, pesos residentes na GPU, cache KV, buffers temporários, pico durante o carregamento e pico durante a geração. Usar as mesmas unidades e o mesmo orçamento. Evitar que uma cópia antiga permaneça residente.
- **Velocidade.** Registrar tempo até o primeiro token, tokens de entrada por segundo, tokens gerados por segundo, tempo por token e tempo total. No MoE, acrescentar bytes transferidos por token e percentual de tempo bloqueado por transferências.
- **Comparação justa.** Manter a mesma precisão de cache KV e ativações. Não comparar uma versão compacta residente na GPU com outra em RAM sem identificar a diferença de residência. Não usar uma versão quantizada como referência de fidelidade.

### Relatório futuro de decisão

| Indicador | Original | TensX | Diferença |
|---|---:|---:|---:|
| Pacote completo de pesos em bytes | A medir | A medir | A calcular |
| VRAM dos pesos e pico total em MiB | A medir | A medir | A calcular |
| RAM em MiB e tráfego em MiB/token | A medir | A medir | A calcular |
| Tempo até primeiro token e p95 por token | A medir | A medir | A calcular |
| Tokens gerados por segundo | A medir | A medir | A calcular |
| Bits divergentes, logits e rotas divergentes | Referência | A medir | Exigir zero |

## 11. Referências e comparação técnica

| Fonte | O que aproveitar |
|---|---|
| [NVIDIA — representação BF16](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html) e [acessos à memória](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) | Organização dos bits e leitura paralela |
| [Safetensors — especificação](https://github.com/safetensors/safetensors#format) | Tipos, dimensões, cabeçalho e intervalos de bytes |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) e [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | Checkpoints para os testes planejados |
| [Configuração do Qwen3 MoE](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) e [implementação de referência](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py) | Conferir dimensões, especialistas e roteamento |
| [DFloat11](https://arxiv.org/abs/2504.11651) e [ZipServ](https://arxiv.org/abs/2603.17435) | Comparar codificação de expoentes, compactação reversível e integração ao cálculo |
| [Unweight](https://blog.cloudflare.com/unweight-tensor-compression/) e [NWC](https://github.com/parda21/NWC) | Avaliar custos de reconstrução e execução fundida. Reproduzir medições antes de adotá-las como referência |
| [UCNN](https://arxiv.org/abs/1804.06508) | Investigar reaproveitamento de cálculos sem extrapolar resultados de CNNs para LLMs |
| [MoE com descarregamento de pesos](https://arxiv.org/abs/2312.17238) e [Fiddler](https://arxiv.org/abs/2402.07033) | Comparar movimento dos especialistas e divisão CPU/GPU |
| [Decodificação especulativa](https://arxiv.org/abs/2211.17192) e [busca de sequências no contexto](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) | Aceleração opcional sujeita ao teste de igualdade |

## 12. Instrução para o modelo que assumirá a implementação

> Leia este plano inteiro antes de alterar arquivos. Comece apenas pelas etapas 0 e 1. Use o checkpoint original em BF16, preserve o arquivo de origem e registre a revisão. Identifique hardware, RAM e VRAM disponíveis. Se não houver GPU, avance na análise dos pesos em CPU e identifique quais medições ficam pendentes.
>
> Compare blocos nativos, índices de padrões com diferenças exatas, previsão com XOR, intervalos com correções distribuídas e codificação de expoentes. Conte todos os bytes auxiliares. Priorize matrizes reais e meça separadamente especialistas MoE. Não transforme um modelo denso em MoE. O roteador e o número de especialistas ativos pertencem ao original.
>
> Entregue uma tabela reproduzível por matriz, a projeção para o modelo completo, os métodos descartados e uma recomendação para a etapa 2. Diferencie resultados medidos, cálculos e metas. Não apresente redução de VRAM como ganho de velocidade. Não comece pelo chat nem por uma linguagem de programação geral. Não afirme novidade ou equivalência universal sem evidência.
