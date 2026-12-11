# Datasets: de dónde salen y dónde guardarlos

`data/raw/` está excluido de Git porque pesa ~13 GB. Para reconstruirlo en otra
máquina, descarga cada dataset de su fuente y déjalo **exactamente** con la
estructura de abajo; los comandos de `vision` usan esas rutas por defecto.

Lo que es propio (grabaciones con webcam y guante, landmarks y modelos) **no** se
descarga: los datos van en la rama `omar/respaldo-datos` y los videos y fotos de
personas se guardan fuera de Git (ver "Datos propios" al final).

## Resumen

| Carpeta en `data/raw/` | Dataset | Fuente | Licencia | Tamaño local |
|---|---|---|---|---|
| `MSL-dynamic-signs/` | Alfabeto dinámico LSM (J, K, Ñ, Q, X, Z), vista frontal | [Zenodo 14689869](https://zenodo.org/records/14689869) | ver el registro | 8.0 GB (622 videos) |
| `MSL-dynamic-signs-profile/` | El mismo dataset, vista rotada 45° ("perfil") | [Zenodo 14689869](https://zenodo.org/records/14689869) | ver el registro | 2.3 GB (620 videos) |
| `MSL-glosses/` | Mexican Sign Language Glosses (Dynamic Signs), 121 señas en video | [Zenodo 18330565](https://zenodo.org/records/18330565) | CC BY 4.0 | 98 MB (solo 4 señas) |
| `MSL-249-mendeley/` | Mexican sign language dataset, 249 palabras en secuencias de fotos (Espejel et al.) | [Mendeley 6rj76z6y3n](https://data.mendeley.com/datasets/6rj76z6y3n/1) | ver el registro | 828 KB (solo `058-mother`) |
| `mama/` | Grabaciones propias de "mamá" | propias (respaldo fuera de Git) | — | 1.1 MB |
| `downloads/` | Archivos comprimidos tal como se bajaron (`glosses.7z`) | — | — | 2.5 GB |

Las letras estáticas (A–Y) no están en `data/raw/`: vienen de MSL-ABC, copiadas como
landmarks (`msl-abc__S<persona>.csv`) desde el proyecto Manitas, y están en
`docs/dataset-lsm-mineria-de-datos/` y `data/vision/`. El alfabeto estático
relacionado con el dinámico es [Zenodo 10067509](https://doi.org/10.5281/zenodo.10067509).

## Cómo dejar cada uno

### MSL-dynamic-signs y MSL-dynamic-signs-profile (Zenodo 14689869)

El registro trae dos archivos comprimidos (frontal y perfil). Descomprímelos así:

```
data/raw/MSL-dynamic-signs/
├── train/            # 18 participantes (S1–S19, sin S12)
│   └── S1-J-frontal-1.mp4 ...
└── test/             # 2 participantes (S20, S21)
data/raw/MSL-dynamic-signs-profile/
├── J/  K/  Q/  X/  Z/  Ñ/
│   └── S1-J-perfil-1.mp4 ...
```

Los nombres `S<persona>-<letra>-<vista>-<repetición>.mp4` son los originales; no los
renombres, el código saca la persona de ahí para separar train/test por persona.

```bash
vision import-videos --source data/raw/MSL-dynamic-signs
vision import-videos --source data/raw/MSL-dynamic-signs-profile
```

### MSL-glosses (Zenodo 18330565)

Baja el `.7z` a `data/raw/downloads/glosses.7z` y extrae solo las señas que usamos
(hola, gracias, por favor, ayuda):

```
data/raw/MSL-glosses/
└── Mexican Sign Language Glosses/
    ├── AYUDA/       AYUDA_0.mp4 ...
    ├── GRACIAS/
    ├── HOLA/
    └── POR_FAVOR/
```

```bash
vision import-glosses   # usa data/raw/MSL-glosses por defecto
```

Para agregar otra seña, extrae su carpeta del mismo `.7z` junto a las demás.

### MSL-249-mendeley (Mendeley 6rj76z6y3n)

Solo se usa la clase `058-mother` (mamá). Cada subcarpeta es una persona con su
secuencia de fotos `.jpg`:

```
data/raw/MSL-249-mendeley/
└── 058-mother/
    └── 01058/ ...
```

Son fotos sueltas (sin video) y la etiqueta está en inglés ("Mother"), así que para "mamá"
se grabaron videos propios en `data/raw/mama/`.

## Datos propios

Los videos y fotos donde salimos (`.mp4`/`.jpg` de `data/practice/captures/` y
`data/raw/mama/`) **no** están en Git: son grabaciones de personas del equipo. Se
respaldaron aparte, con la misma estructura de carpetas, en un respaldo personal de
Omar (`respaldo/mecabite-back/`). Pídeselos si los necesitas.

La rama `omar/respaldo-datos` incluye, forzados aunque `.gitignore` los excluya:

- `data/practice/`: landmarks (`.csv`), paquetes BLE del guante y metadatos (`.json`) de
  las prácticas guiadas, sin los videos
- `data/vision/`: landmarks por seña, propios e importados
- `models/vision/`: modelos entrenados y modelos de MediaPipe

Para recuperarlos en otra máquina:

```bash
git fetch origin omar/respaldo-datos
git checkout origin/omar/respaldo-datos -- data/practice data/vision models
# y copia los videos del respaldo encima, respetando las rutas:
rsync -a /ruta/al/respaldo/mecabite-back/ ./
```
