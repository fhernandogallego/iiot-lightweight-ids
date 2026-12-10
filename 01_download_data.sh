#!/usr/bin/env bash
# Descarga Edge-IIoTset (Kaggle) y WUSTL-IIoT-2021 (web de WUSTL).
# Ejecutar desde el nodo de login (los nodos de cálculo pueden no tener Internet):
#   bash 01_download_data.sh
# Requiere el token de Kaggle en ~/.kaggle/kaggle.json (ver README, paso 3).
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/tesis/data}"
RAW="$DATA_DIR/raw"
mkdir -p "$RAW/edgeiiot" "$RAW/wustl"

# --- Edge-IIoTset -----------------------------------------------------------
EDGE_SLUG="mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot"
if ! find "$RAW/edgeiiot" -name "ML-EdgeIIoT-dataset.csv" | grep -q .; then
  echo ">> Descargando Edge-IIoTset (completo, puede tardar)"
  kaggle datasets download -d "$EDGE_SLUG" -p "$RAW/edgeiiot" --unzip
fi
EDGE_CSV="$(find "$RAW/edgeiiot" -name "ML-EdgeIIoT-dataset.csv" | head -n1)"
[ -n "$EDGE_CSV" ] || { echo "ERROR: no encuentro ML-EdgeIIoT-dataset.csv en $RAW/edgeiiot"; exit 1; }
echo "   Edge-IIoTset ML: $EDGE_CSV"

# --- WUSTL-IIoT-2021 --------------------------------------------------------
if ! find "$RAW/wustl" -iname "wustl_iiot_2021.csv" | grep -q .; then
  echo ">> Descargando WUSTL-IIoT-2021 (~106 MB)"
  curl -fL -o "$RAW/wustl/wustl_iiot_2021.zip" \
    https://www.cse.wustl.edu/~jain/iiot2/ftp/wustl_iiot_2021.zip
  unzip -o -q "$RAW/wustl/wustl_iiot_2021.zip" -d "$RAW/wustl"
fi
WUSTL_CSV="$(find "$RAW/wustl" -iname "wustl_iiot_2021.csv" | head -n1)"
[ -n "$WUSTL_CSV" ] || { echo "ERROR: no encuentro wustl_iiot_2021.csv en $RAW/wustl"; exit 1; }
echo "   WUSTL-IIoT-2021: $WUSTL_CSV"

# Guardamos las rutas para que las lean los siguientes pasos
cat > "$DATA_DIR/paths.env" <<EOF
EDGE_CSV="$EDGE_CSV"
WUSTL_CSV="$WUSTL_CSV"
EOF
echo ">> Rutas guardadas en $DATA_DIR/paths.env"
du -sh "$RAW"/*
