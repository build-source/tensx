# TensX 3.0.10

## Entrada por voz

- O microfone transcreve diretamente no compositor, sem abrir um modal.
- O Studio prioriza o faster-whisper local quando configurado. O áudio é preparado em mono a 16 kHz e a transcrição usa português e detecção de fala.
- O modelo `medium` é recomendado para maior precisão. Consulte a configuração opcional em `docs/HEADLESS_STUDIO.md` e `requirements-voice.txt`.

## Studio e localização

- Melhorias no compositor e nos controles móveis.
- Referência geográfica local para responder perguntas sobre a região, com permissão de localização e atribuição GeoNames.
- O contexto regional mantém os controles de privacidade para pesquisas externas.

## Pacotes

- Perfis Studio e Headless para Linux e Windows x86-64, com hashes SHA-256.
- O ambiente Python e os modelos de voz são opcionais e são instalados separadamente.
