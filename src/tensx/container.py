"""Contêiner experimental TensX v1 para restauração exata de Safetensors."""
import argparse
import hashlib
import json
import mmap
import os
import shutil
import struct
import tempfile
from pathlib import Path
import numpy as np
from . import exponent

MAGIC = b"TNSX\r\n\x1a\n"
HEADER = struct.Struct("<8sIIQQ32s")
FRAME = struct.Struct("<I")
ALIGN = 128
CHUNK = 1 << 20  # bytes de origem, sempre múltiplo de dois
MAX_MANIFEST = 64 << 20


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def chunks(source, start, length):
    for pos in range(start, start+length, CHUNK):
        yield source[pos:min(pos+CHUNK, start+length)]


def original_segments(source):
    if len(source) < 8:
        raise ValueError("Safetensors truncado")
    n = struct.unpack_from("<Q", source)[0]
    start = 8+n
    if start > len(source) or n > MAX_MANIFEST:
        raise ValueError("Cabeçalho Safetensors inválido")
    header = json.loads(source[8:start])
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        if not 0 <= a <= b <= len(source)-start:
            raise ValueError(f"Offsets inválidos em {name}")
        if info["dtype"] == "BF16":
            shape = info["shape"]
            if any(type(d) is not int or d < 0 for d in shape):
                raise ValueError(f"Forma inválida em {name}")
            count = 1
            for d in shape:
                count *= d
            if b-a != count*2:
                raise ValueError(f"Tamanho BF16 inválido em {name}")
        tensors.append((start+a, start+b, name, info))
    cursor = 0
    for a, b, name, info in sorted(tensors, key=lambda t: (t[0], t[1])):
        if a < cursor:
            raise ValueError("Tensores sobrepostos")
        if a > cursor:
            yield cursor, a-cursor, None, None
        yield a, b-a, name, info
        cursor = b
    if cursor < len(source):
        yield cursor, len(source)-cursor, None, None


def identical(source, a, b, length):
    return all(source[a+i:min(a+i+CHUNK, a+length)] ==
               source[b+i:min(b+i+CHUNK, b+length)] for i in range(0, length, CHUNK))


def copy_stream(source, dest):
    for part in iter(lambda: source.read(CHUNK), b""):
        dest.write(part)


def pack(source_path, output_path, resources=(), model_id=None, revision=None, license_id=None):
    source_path, output_path = Path(source_path), Path(output_path)
    if output_path.exists() or source_path.resolve() == output_path.resolve():
        raise FileExistsError("O destino já existe")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with source_path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as source:
            with tempfile.NamedTemporaryFile(dir=output_path.parent, delete=False) as out:
                temp_name = out.name
                out.write(bytes(align(HEADER.size)))
                entries, seen = [], {}
                whole = hashlib.sha256()
                for start, size, name, info in original_segments(source):
                    digest = hashlib.sha256()
                    counts = np.zeros(256, dtype=np.int64)
                    eligible = bool(info and info["dtype"] == "BF16" and size > 32)
                    for part in chunks(source, start, size):
                        whole.update(part)
                        digest.update(part)
                        if eligible:
                            x = np.frombuffer(part, dtype="<u2")
                            counts += np.bincount((x >> 7) & 255, minlength=256)
                    sha = digest.hexdigest()
                    entry = {"original_offset": start, "original_size": size, "sha256": sha,
                             "name": name, "dtype": info["dtype"] if info else None,
                             "shape": info["shape"] if info else None}
                    key = (sha, size)
                    previous = seen.get(key)
                    if previous is not None and identical(source, start, entries[previous]["original_offset"], size):
                        entry.update(codec="reference", reference=previous)
                        entries.append(entry)
                        continue
                    seen[key] = len(entries)
                    with tempfile.TemporaryFile() as spool:
                        codec = "raw"
                        if eligible:
                            table = np.argsort(-counts, kind="stable")[:7].astype(np.uint8)
                            for part in chunks(source, start, size):
                                frame = exponent.encode(np.frombuffer(part, dtype="<u2"), table, 3)
                                spool.write(FRAME.pack(len(frame)))
                                spool.write(frame)
                            if spool.tell() + 64 < size:
                                codec = "exponent3"
                        padding = align(out.tell()) - out.tell()
                        out.write(bytes(padding))
                        offset = out.tell()
                        if codec == "exponent3":
                            spool.seek(0)
                            copy_stream(spool, out)
                        else:
                            for part in chunks(source, start, size):
                                out.write(part)
                        entry.update(codec=codec, offset=offset, stored_size=out.tell()-offset)
                    entries.append(entry)
                assets = []
                asset_names = set()
                for resource in resources:
                    resource = Path(resource)
                    name = resource.name
                    if not valid_asset_name(name) or name in asset_names:
                        raise ValueError("Nome de recurso inválido ou repetido")
                    asset_names.add(name)
                    out.write(bytes(align(out.tell())-out.tell()))
                    offset = out.tell()
                    digest = hashlib.sha256()
                    with resource.open("rb") as f:
                        for part in iter(lambda: f.read(CHUNK), b""):
                            out.write(part)
                            digest.update(part)
                    assets.append({"name": name, "offset": offset, "size": out.tell()-offset,
                                   "sha256": digest.hexdigest()})
                manifest = {"format": "tensx-experimental", "version": 1, "alignment": ALIGN,
                            "chunk_bytes": CHUNK, "source_size": len(source),
                            "source_sha256": whole.hexdigest(), "segments": entries,
                            "model": {"id": model_id, "revision": revision, "license": license_id,
                                      "source_file": source_path.name}, "resources": assets}
                payload = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode()
                if len(payload) > MAX_MANIFEST:
                    raise ValueError("Manifesto excessivo")
                out.write(bytes(align(out.tell())-out.tell()))
                manifest_offset = out.tell()
                out.write(payload)
                out.seek(0)
                out.write(HEADER.pack(MAGIC, 1, 0, manifest_offset, len(payload), hashlib.sha256(payload).digest()))
                out.flush()
                os.fsync(out.fileno())
        # Publicação exclusiva, inclusive se outro processo criar o destino durante a compilação.
        os.link(temp_name, output_path)
    finally:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)


def valid_asset_name(name):
    return isinstance(name, str) and name not in ("", ".", "..") and "/" not in name and "\\" not in name and "\0" not in name


def read_manifest(f):
    size = os.fstat(f.fileno()).st_size
    header = f.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ValueError("Cabeçalho TensX truncado")
    magic, version, flags, offset, length, digest = HEADER.unpack(header)
    if magic != MAGIC or version != 1 or flags != 0:
        raise ValueError("Versão TensX desconhecida")
    if offset < align(HEADER.size) or offset % ALIGN or length > MAX_MANIFEST or offset+length != size:
        raise ValueError("Limites do manifesto inválidos")
    f.seek(offset)
    data = f.read(length)
    if hashlib.sha256(data).digest() != digest:
        raise ValueError("Hash do manifesto divergente")
    m = json.loads(data)
    if m.get("version") != 1 or m.get("format") != "tensx-experimental" or m.get("chunk_bytes") != CHUNK or m.get("alignment") != ALIGN:
        raise ValueError("Manifesto incompatível")
    cursor = 0
    ranges = []
    segments = m["segments"]
    for i, entry in enumerate(segments):
        n = entry["original_size"]
        if type(n) is not int or n < 0 or entry["original_offset"] != cursor:
            raise ValueError("Sequência original inválida")
        cursor += n
        codec = entry["codec"]
        if codec == "reference":
            ref = entry["reference"]
            if type(ref) is not int or not 0 <= ref < i or segments[ref]["codec"] == "reference":
                raise ValueError("Referência inválida")
            if segments[ref]["original_size"] != n or segments[ref]["sha256"] != entry["sha256"]:
                raise ValueError("Referência incompatível")
        elif codec in ("raw", "exponent3"):
            a, length = entry["offset"], entry["stored_size"]
            if type(a) is not int or type(length) is not int or a < align(HEADER.size) or a % ALIGN or length < 0 or a+length > offset:
                raise ValueError("Intervalo de dados inválido")
            if codec == "raw" and length != n:
                raise ValueError("Tamanho bruto inválido")
            if length:
                ranges.append((a, a+length))
        else:
            raise ValueError("Codec desconhecido")
    if cursor != m["source_size"]:
        raise ValueError("Tamanho original inválido")
    names = set()
    for asset in m.get("resources", []):
        name, a, length = asset["name"], asset["offset"], asset["size"]
        if not valid_asset_name(name) or name in names:
            raise ValueError("Nome de recurso inválido")
        names.add(name)
        if type(a) is not int or type(length) is not int or a < align(HEADER.size) or a % ALIGN or length < 0 or a+length > offset:
            raise ValueError("Intervalo de recurso inválido")
        if length:
            ranges.append((a, a+length))
    end = align(HEADER.size)
    for a, b in sorted(ranges):
        if a < end:
            raise ValueError("Dados sobrepostos")
        end = b
    return m


def segment_data(f, entry):
    f.seek(entry["offset"])
    remaining = entry["stored_size"]
    expected = entry["original_size"]
    if entry["codec"] == "raw":
        while remaining:
            part = f.read(min(CHUNK, remaining))
            if not part:
                raise ValueError("Dados brutos truncados")
            remaining -= len(part)
            yield part
        return
    produced = 0
    while remaining:
        if remaining < FRAME.size:
            raise ValueError("Quadro truncado")
        prefix = f.read(FRAME.size)
        if len(prefix) != FRAME.size:
            raise ValueError("Quadro truncado")
        length = FRAME.unpack(prefix)[0]
        remaining -= FRAME.size
        if not 16 <= length <= CHUNK*2+256 or length > remaining:
            raise ValueError("Tamanho de quadro inválido")
        frame = f.read(length)
        if len(frame) != length:
            raise ValueError("Quadro truncado")
        # Limitar a saída declarada antes de alocar na decodificação.
        if exponent.HEADER.unpack_from(frame)[-1] > CHUNK//2:
            raise ValueError("Quadro expandido excessivo")
        part = exponent.decode(frame).astype("<u2", copy=False).tobytes()
        produced += len(part)
        if produced > expected:
            raise ValueError("Saída excede o tensor")
        yield part
        remaining -= length
    if produced != expected:
        raise ValueError("Tensor incompleto")


def restore_stream(f, output=None):
    manifest = read_manifest(f)
    whole = hashlib.sha256()
    for entry in manifest["segments"]:
        actual = manifest["segments"][entry["reference"]] if entry["codec"] == "reference" else entry
        digest = hashlib.sha256()
        for part in segment_data(f, actual):
            digest.update(part)
            whole.update(part)
            if output is not None:
                output.write(part)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Hash divergente em {entry['name'] or 'cabeçalho'}")
    if whole.hexdigest() != manifest["source_sha256"]:
        raise ValueError("Hash do arquivo restaurado divergente")
    for asset in manifest.get("resources", []):
        for _ in asset_data(f, asset):
            pass
    return manifest


def asset_data(f, asset):
    f.seek(asset["offset"])
    remaining = asset["size"]
    digest = hashlib.sha256()
    while remaining:
        part = f.read(min(CHUNK, remaining))
        if not part:
            raise ValueError("Recurso truncado")
        remaining -= len(part)
        digest.update(part)
        yield part
    if digest.hexdigest() != asset["sha256"]:
        raise ValueError(f"Hash divergente no recurso {asset['name']}")


def restore_resources(source_path, directory):
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with open(source_path, "rb") as f:
        manifest = read_manifest(f)
        directory.mkdir()  # Criação exclusiva para evitar sobrescrita.
        try:
            for asset in manifest.get("resources", []):
                with (directory / asset["name"]).open("xb") as out:
                    for part in asset_data(f, asset):
                        out.write(part)
        except BaseException:
            shutil.rmtree(directory)
            raise


def restore(source_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError("O destino já existe")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with open(source_path, "rb") as f, tempfile.NamedTemporaryFile(dir=output_path.parent, delete=False) as out:
            temp_name = out.name
            restore_stream(f, out)
            out.flush()
            os.fsync(out.fileno())
        os.link(temp_name, output_path)
    finally:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Contêiner TensX experimental")
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("pack", "restore", "restore-resources"):
        cmd = sub.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("output", type=Path)
        if name == "pack":
            cmd.add_argument("--resource", type=Path, action="append", default=[])
            cmd.add_argument("--model-id")
            cmd.add_argument("--revision")
            cmd.add_argument("--license")
    for name in ("inspect", "verify"):
        sub.add_parser(name).add_argument("source", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.source, args.output, args.resource, args.model_id, args.revision, args.license)
    elif args.action == "restore-resources":
        restore_resources(args.source, args.output)
    elif args.action == "restore":
        restore(args.source, args.output)
    else:
        with args.source.open("rb") as f:
            m = restore_stream(f) if args.action == "verify" else read_manifest(f)
        print(json.dumps({"source_size": m["source_size"], "source_sha256": m["source_sha256"],
                          "segments": len(m["segments"]), "resources": len(m.get("resources", [])),
                          "codecs": {c: sum(e["codec"] == c for e in m["segments"])
                                     for c in ("raw", "exponent3", "reference")},
                          "verified": args.action == "verify"}, indent=2))


if __name__ == "__main__":
    main()
