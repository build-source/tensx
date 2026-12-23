# TensX 3.0.16

## Exclusão segura de modelos via symlink e montagem leitura/escrita por padrão no Linux

Esta versão corrige a exclusão de modelos instalados via symlink no TensX Studio e altera a montagem automática de volumes Linux em `model-storage.json` para leitura e escrita por padrão, evitando `Read-only file system (os error 30)` ao remover pacotes `.tensx` armazenados em discos externos.

## Principais alterações

- **Exclusão segura de modelos via symlink (`engine/crates/tensx-cli/src/hub.rs`, `engine/crates/tensx-cli/src/server.rs`)**:
  - `safe_delete_model_path` agora aceita symlinks dentro de `models_dir` que apontem para pacotes `.tensx` válidos (arquivo `.tensx` ou diretório com `model.tensx.json`).
  - Bloqueia path traversal, destinos que não sejam pacotes `.tensx` válidos e symlinks que apontem para `models_dir` ou diretórios ancestrais.
  - Remove primeiro o pacote `.tensx` original no destino (liberando espaço no disco) e em seguida remove o symlink.
  - `studio_delete_model` executa a remoção em `tokio::task::spawn_blocking` para não bloquear o runtime ao excluir pacotes grandes.
- **Montagem automática de volumes Linux em leitura e escrita por padrão (`engine/crates/tensx-cli/src/model_storage.rs`, `docs/HEADLESS_STUDIO.md`)**:
  - `udisksctl mount` deixa de forçar `--options ro` por padrão, mantendo `--no-user-interaction`.
  - Adiciona a opção `"read_only": true` por volume em `model-storage.json` para quem preferir montagem somente leitura.
- **Testes adicionados**:
  - Testes unitários de path traversal, exclusão de arquivos e diretórios `.tensx` via symlink, bloqueio de symlinks inválidos ou ancestrais e parsing de `read_only` em `model-storage.json`.
