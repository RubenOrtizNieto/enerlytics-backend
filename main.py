
import os
from flask import Flask, jsonify, send_file
import datetime
from esios_client import get_esios_data
import pandas as pd
from io import BytesIO

app = Flask(__name__)

# --- MAPA DE INDICADORES DE ESIOS ---
INDICATOR_MAP = {
    "precio_mercado_diario": 1013,
    "demanda_real": 1293,
    "generacion_programada": 1295,
    "curva_oferta_diario": 1295,
    "curva_demanda_diario": 1296,
    "precio_intradiario_1": 1040,
    "intercambio_francia_in": 1115,
    "intercambio_francia_out": 1116,
}

@app.route('/')
def hello_world():
    return 'Servidor Flask funcionando. Usa /esios/&lt;indicator_name&gt; para pedir datos.'

@app.route('/esios/indicators')
def list_indicators():
    return jsonify(list(INDICATOR_MAP.keys()))

@app.route('/esios/<indicator_name>')
def esios_indicator_data(indicator_name: str):
    if indicator_name not in INDICATOR_MAP:
        return jsonify({"error": f"Indicador '{indicator_name}' no encontrado."}), 404

    indicator_id = INDICATOR_MAP[indicator_name]
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=7)
    data = get_esios_data(indicator_id, start_date, end_date)
    return jsonify(data)

@app.route('/esios/download_all')
def download_all_indicators():
    """Obtiene los datos de todos los indicadores y los devuelve en un fichero XLSX."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=7)

        for name, indicator_id in INDICATOR_MAP.items():
            print(f"Obteniendo datos para: {name}")
            raw_data = get_esios_data(indicator_id, start_date, end_date)

            if raw_data and not raw_data.get('error'):
                indicator_details = raw_data.get('indicator', {})
                values = indicator_details.get('values', [])
                
                if values:
                    # Convertimos los datos a un DataFrame de Pandas
                    df = pd.DataFrame(values)
                    # Escribimos el DataFrame a una nueva hoja en el Excel
                    df.to_excel(writer, sheet_name=name, index=False)
                else:
                    print(f"No se encontraron valores para el indicador: {name}")
            else:
                print(f"Error al obtener datos para el indicador: {name}")
                # Opcional: escribir una hoja de error
                error_df = pd.DataFrame([{'error': raw_data.get('message', 'Error desconocido')}])
                error_df.to_excel(writer, sheet_name=f"Error_{name}", index=False)

    output.seek(0)
    
    return send_file(
        output, 
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name='esios_data.xlsx'
    )

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))




