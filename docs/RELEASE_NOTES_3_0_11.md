# TensX 3.0.11

## Voz no celular

- O ditado do navegador retoma após o encerramento de uma frase e preserva os trechos reconhecidos.
- Gravações de Safari e Chrome podem ser enviadas diretamente ao transcritor local em formatos móveis.
- O usuário pode repetir a transcrição após uma falha de conexão sem gravar novamente.
- O Studio tenta formatos e configurações de microfone compatíveis com o dispositivo.

## Configuração do transcritor

- Execute `python3 scripts/setup-voice.py` no computador que executa o servidor e reinicie o TensX.
- Nos pacotes, o script `setup-voice.py` fica na raiz. A instalação baixa o modelo Medium e suas dependências.
- O servidor descobre a instalação automaticamente no diretório TensX. Também aceita a configuração por variáveis de ambiente.

## Validação

- Testes automatizados cobrem retomada do ditado, formatos móveis e nova tentativa de transcrição.
- Uma gravação M4A de teste foi transcrita no servidor instalado.
- A captura física depende das permissões e do navegador de cada celular.
