# -*- coding: utf-8 -*-
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from esios_client import get_esios_data

# --- CONFIGURACIÓN ---
DB_FILE = "esios_ml_database.db"
TARGET_TABLE = "energy_market_data"
YEARS_TO_FETCH = 15 # ¡Modifica esto para cambiar el rango de años!

# --- LISTA EXTENDIDA DE INDICADORES RELEVANTES PARA PREDICCIÓN DE PRECIOS ---
# Selección de ~50 indicadores clave del mercado eléctrico español.
INDICATORS_TO_FETCH = {
    # --- PRECIOS Y COSTES DEL MERCADO ---
    1013: "price_pvpc",                  # PVPC (€/MWh) - NUESTRA VARIABLE OBJETIVO PRINCIPAL
    600: "price_spot_es",                # Precio del mercado spot en España (€/MWh)
    872: "price_tertiary_reserve",       # Precio reserva terciaria (€/MWh)
    886: "price_secondary_reserve_up",   # Precio reserva secundaria a subir (€/MWh)
    887: "price_secondary_reserve_down", # Precio reserva secundaria a bajar (€/MWh)
    589: "price_desvios",                # Precio de los desvíos (conceptos de liquidación) (€/MWh)
    598: "price_restricciones_up",       # Precio de subir en restricciones técnicas (€/MWh)
    599: "price_restricciones_down",     # Precio de bajar en restricciones técnicas (€/MWh)
    1742: "price_gas_mibgas",             # Precio del gas en MIBGAS (€/MWh)
    1293: "price_co2_emissions",          # Precio derechos de emisión de CO2 (€/t)

    # --- DEMANDA ---
    10260: "demand_real",                # Demanda real (MWh)
    10368: "demand_forecast_total",      # Previsión total de la demanda (MWh)
    543: "demand_programmed_pbf",        # Demanda programada en PBF (Programa Base de Funcionamiento) (MWh)

    # --- GENERACIÓN PROGRAMADA (PBF) ---
    484: "gen_programmed_pbf_total",     # Generación total programada en PBF (MWh)
    460: "gen_programmed_pbf_wind",      # Generación eólica programada PBF (MWh)
    457: "gen_programmed_pbf_solar",     # Generación solar (no especificada) programada PBF (MWh)
    448: "gen_programmed_pbf_hydro",     # Generación hidráulica programada PBF (MWh)
    451: "gen_programmed_pbf_nuclear",   # Generación nuclear programada PBF (MWh)
    454: "gen_programmed_pbf_gas_cc",    # Generación ciclo combinado programada PBF (MWh)
    445: "gen_programmed_pbf_carbon",    # Generación carbón programada PBF (MWh)

    # --- GENERACIÓN MEDIDA (Tiempo Real) ---
    10370: "gen_measured_wind",          # Generación eólica (MWh)
    10371: "gen_measured_gas_cc",        # Generación ciclo combinado (MWh)
    10372: "gen_measured_solar_pv",      # Generación solar fotovoltaica (MWh)
    10373: "gen_measured_hydro",         # Generación hidráulica (MWh)
    10374: "gen_measured_nuclear",       # Generación nuclear (MWh)
    10375: "gen_measured_carbon",        # Generación carbón (MWh)
    10389: "gen_measured_solar_thermal", # Generación solar térmica (MWh)
    10390: "gen_measured_other_renewables",# Generación otras renovables (MWh)
    10391: "gen_measured_cogen",         # Generación cogeneración y residuos (MWh)

    # --- INTERCONEXIONES INTERNACIONALES (Saldo) ---
    # Un valor positivo significa importación a España, negativo es exportación.
    10220: "inter_saldo_fr",             # Saldo físico total Francia (MWh)
    10221: "inter_saldo_pt",             # Saldo físico total Portugal (MWh)
    10222: "inter_saldo_ma",             # Saldo físico total Marruecos (MWh)
    10223: "inter_saldo_ad",             # Saldo físico total Andorra (MWh)

    # --- INTERCONEXIONES (Programado por frontera) ---
    1780: "inter_prog_fr_es_export",      # Exportación Francia -> España (MWh)
    1781: "inter_prog_es_fr_import",      # Importación España -> Francia (MWh)
    10213: "inter_prog_pt_es_export",     # Exportación Portugal -> España (MWh)
    10214: "inter_prog_es_pt_import",     # Importación España -> Portugal (MWh)
    10215: "inter_prog_ma_es_export",     # Exportación Marruecos -> España (MWh)
    10216: "inter_prog_es_ma_import",     # Importación España -> Marruecos (MWh)
    10217: "inter_prog_ad_es_export",     # Exportación Andorra -> España (MWh)
    10218: "inter_prog_es_ad_import",     # Importación España -> Andorra (MWh)
    
    # --- ENERGÍA (Volúmenes) ---
    804: "vol_energy_casada_spot",       # Energía casada en el mercado spot (MWh)
    816: "vol_energy_comprada_spot",     # Energía comprada en el mercado spot (MWh)
    828: "vol_energy_vendida_spot",      # Energía vendida en el mercado spot (MWh)
    852: "vol_energy_secondary_up",      # Energía de reserva secundaria a subir (MWh)
    853: "vol_energy_secondary_down",    # Energía de reserva secundaria a bajar (MWh)
    841: "vol_energy_tertiary_up",       # Energía de reserva terciaria a subir (MWh)
    842: "vol_energy_tertiary_down",     # Energía de reserva terciaria a bajar (MWh)
}

def create_dataset(years: int):
    """
    Orquesta la extracción, transformación y carga de datos de ESIOS 
    en una base de datos SQLite optimizada para Machine Learning.
    """
    print(f"--- Iniciando ETL para los últimos {years} años con {len(INDICATORS_TO_FETCH)} indicadores ---")
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * years)
    
    all_values = []

    print("1. Extrayendo datos de la API de ESIOS...")
    for i, (indicator_id, name) in enumerate(INDICATORS_TO_FETCH.items()):
        print(f" > ({i+1}/{len(INDICATORS_TO_FETCH)}) Obteniendo: {name} ({indicator_id})")
        
        data = get_esios_data(indicator_id, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
        
        if data and 'indicator' in data and 'values' in data['indicator']:
            for value_entry in data['indicator']['values']:
                all_values.append({
                    "datetime": value_entry.get("datetime"),
                    "indicator_id": indicator_id,
                    "value": value_entry.get("value")
                })
    
    if not all_values:
        print("Error: No se pudieron obtener datos. Finalizando el proceso.")
        return

    print("\n2. Transformando los datos...")
    
    df = pd.DataFrame(all_values)
    df = df.dropna(subset=['datetime', 'value'])
    df['datetime'] = pd.to_datetime(df['datetime'], utc=True)

    print(" > Pivotando datos para formato ML...")
    df_pivot = df.pivot_table(index='datetime', columns='indicator_id', values='value', aggfunc='mean')

    df_pivot = df_pivot.rename(columns=INDICATORS_TO_FETCH)
    
    df_resampled = df_pivot
    #print(" > Remuestreando a frecuencia horaria y rellenando huecos...")
    #df_resampled = df_pivot.resample('h').mean()
    #df_resampled = df_resampled.ffill().bfill()
    
    print("\n3. Cargando datos en la base de datos...")
    
    try:
        with sqlite3.connect(DB_FILE) as conn:
            df_resampled.to_sql(TARGET_TABLE, conn, if_exists='replace', index=True)
            print(f" > ¡Éxito! Datos guardados en la tabla '{TARGET_TABLE}' del fichero '{DB_FILE}'.")
            
            print("\n--- Resumen de la Base de Datos ---")
            print(f"Tabla: {TARGET_TABLE}")
            print("Número de filas:", df_resampled.shape[0])
            print("Número de columnas:", df_resampled.shape[1])
            print("Columnas:", list(df_resampled.columns))

    except sqlite3.Error as e:
        print(f"Error al guardar en la base de datos: {e}")

if __name__ == "__main__":
    create_dataset(years=YEARS_TO_FETCH)
