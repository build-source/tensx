#!/usr/bin/env python3
"""Publica um pacote `.tensx` verificado no Hugging Face Hub usando upload resumível paralelo."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from huggingface_hub import HfApi


def main() -> None:
    p = argparse.ArgumentParser(description="Upload de pacote .tensx para o Hugging Face Hub")
    p.add_argument("--bundle", required=True, type=Path, help="Diretório do pacote .tensx (ex.: data/artifacts/qwen3-4b-tensx)")
    p.add_argument("--repo-id", required=True, help="ID do repositório no HF (ex.: buildsource/Qwen3-4B-WMAP)")
    p.add_argument("--readme", required=True, type=Path, help="Caminho do Model Card README.md")
    p.add_argument("--license", required=True, type=Path, help="Caminho do arquivo LICENSE (Apache-2.0)")
    p.add_argument("--private", action="store_true", help="Criar repositório privado")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Token Write do Hugging Face (ou variável HF_TOKEN)")
    args = p.parse_args()

    if not args.bundle.is_dir():
        sys.exit(f"Erro: diretório do pacote não encontrado: {args.bundle}")
    if not args.readme.is_file():
        sys.exit(f"Erro: README não encontrado: {args.readme}")
    if not args.license.is_file():
        sys.exit(f"Erro: LICENSE não encontrado: {args.license}")

    # Copia README.md e LICENSE para dentro do pacote (sem alterar nenhum shard .tensx!)
    shutil.copy2(args.readme, args.bundle / "README.md")
    shutil.copy2(args.license, args.bundle / "LICENSE")

    api = HfApi(token=args.token)
    who = api.whoami()
    print(f"[hf-upload] Autenticado como: {who.get('name')} ({who.get('fullname')})")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"[hf-upload] Repositório pronto: https://huggingface.co/{args.repo_id}")
    print(f"[hf-upload] Iniciando upload resumível de {args.bundle} ...")

    api.upload_large_folder(
        folder_path=str(args.bundle),
        repo_id=args.repo_id,
        repo_type="model",
    )
    print(f"\n[hf-upload] CONCLUÍDO! Acesse: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
