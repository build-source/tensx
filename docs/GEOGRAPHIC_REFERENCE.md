# Referência geográfica local

O contexto regional usa uma cópia reduzida do banco público [GeoNames](https://www.geonames.org/), distribuído sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os dados foram filtrados para localidades e sedes administrativas e compactados. A atribuição também se aplica ao arquivo incorporado ao executável.

O TensX procura a localidade de referência mais próxima em até 35 km. Essa referência não determina o município ou os limites administrativos do usuário. Quando não há referência próxima, o modelo recebe as coordenadas aproximadas e deve informar a incerteza.

Perguntas diretas sobre a região atual usam essa referência local para evitar que o modelo invente uma cidade a partir das coordenadas. Outras perguntas continuam a ser encaminhadas ao modelo com o contexto autorizado.

A consulta ocorre no próprio servidor. Nenhuma coordenada é enviada ao GeoNames.

Para atualizar os dados, obtenha `cities15000.zip`, `admin1CodesASCII.txt` e `countryInfo.txt` no [diretório de exportação do GeoNames](https://www.geonames.org/export/). Execute

```bash
python3 scripts/build_geographic_reference.py cities15000.zip admin1CodesASCII.txt countryInfo.txt
```
