# Console móvel administrativo

## Estado atual

O Studio responsivo já oferece acesso remoto por emparelhamento e sessões revogáveis. A administração completa por celular permanece planejada. As sessões remotas atuais concedem acesso às funções expostas pelo Studio e não possuem funções granulares.

## Etapas propostas

1. Definir uma API administrativa versionada sobre os handlers compartilhados, com schemas de entrada e respostas estáveis.
2. Introduzir permissões por dispositivo, começando por leitura de estado, modelos e logs. Exigir autorização adicional para alterações, execução de ferramentas e administração remota.
3. Registrar em auditoria o dispositivo, a operação, o horário, o resultado e o identificador do recurso. Evitar conteúdo de prompts, chaves e tokens nos registros.
4. Criar uma interface responsiva para consultar o serviço e executar operações autorizadas. Solicitar confirmação para ações destrutivas.
5. Testar revogação durante streams, expiração, acesso por HTTPS, limites de requisição e sincronização entre dispositivos.

## Critérios de aceitação

Um dispositivo de leitura não pode alterar o serviço nem executar comandos. Uma sessão revogada perde acesso a requisições e streams. Cada ação administrativa produz um registro de auditoria consultável pelo proprietário.
