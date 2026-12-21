#!/usr/bin/env python3
"""Build the offline geographic reference from GeoNames dump files.

Usage: python3 scripts/build_geographic_reference.py cities15000.zip admin1CodesASCII.txt countryInfo.txt
Data by GeoNames, CC BY 4.0. See docs/GEOGRAPHIC_REFERENCE.md.
"""
import csv
import gzip
import io
import sys
import zipfile
from pathlib import Path


def main():
    cities_zip, admin_file, country_file = map(Path, sys.argv[1:4])
    with admin_file.open(encoding="utf-8") as source:
        admins = {row[0]: row[1] for row in csv.reader(source, delimiter="\t") if len(row) >= 2}
    with country_file.open(encoding="utf-8") as source:
        countries = {row[0]: row[4] for row in csv.reader(
            (line for line in source if not line.startswith("#")), delimiter="\t") if len(row) >= 5}
    records = []
    with zipfile.ZipFile(cities_zip) as archive, archive.open("cities15000.txt") as source:
        for row in csv.reader(io.TextIOWrapper(source, encoding="utf-8"), delimiter="\t"):
            if len(row) < 15 or row[6] != "P" or row[7] not in {"PPL", "PPLC", "PPLA", "PPLA2"}:
                continue
            country = row[8]
            region = admins.get(country + "." + row[10], "")
            fields = [row[4], row[5], row[1], region, countries.get(country, country)]
            if all("\t" not in field and "\n" not in field for field in fields):
                records.append("\t".join(fields) + "\n")
    output = Path(__file__).resolve().parents[1] / "engine/crates/tensx-cli/src/geographic-reference.tsv.gz"
    with output.open("wb") as target, gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed:
        compressed.write("".join(records).encode("utf-8"))
    print(f"{len(records)} registros gravados em {output}")


if __name__ == "__main__":
    main()
