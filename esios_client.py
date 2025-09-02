# -*- coding: utf-8 -*-
import requests
import datetime
import os
import time

# --- CONFIGURACIÓN IMPORTANTE ---
# Consigue tu token personal en: https://www.esios.ree.es/es/developers
# ¡Es una buena práctica cargar esto desde una variable de entorno en lugar de tenerlo en el código!
ESIOS_API_TOKEN = os.getenv("ESIOS_API_TOKEN", "4e6cea0174772cedac97560b27acf882a530bce9f872928500323f1af1a3f4ff")
BASE_URL = "https://api.esios.ree.es"

def get_esios_data(indicator_id: int, start_date: str, end_date: str):
    """
    Obtiene datos de un indicador específico de la API de ESIOS para un rango de fechas.

    Args:
        indicator_id: El ID numérico del indicador a consultar.
        start_date: La fecha de inicio en formato YYYY-MM-DD.
        end_date: La fecha de fin en formato YYYY-MM-DD.

    Returns:
        Un diccionario con los datos de la API o None si hay un error.
    """
    if not ESIOS_API_TOKEN:
        print("Error: No se ha configurado el ESIOS_API_TOKEN.")
        return None

    headers = {
        "x-api-key": ESIOS_API_TOKEN,
        "Content-Type": "application/json"
    }
    
    # Formatear las fechas para la URL
    start_date_str = f"{start_date}T00:00:00"
    end_date_str = f"{end_date}T23:59:59"

    endpoint = f"/indicators/{indicator_id}"
    params = {
        "start_date": start_date_str,
        "end_date": end_date_str,
        "time_trunc": "hour" # Agregamos por hora para normalizar los datos
    }

    url = f"{BASE_URL}{endpoint}"

    try:
        response = requests.get(url, headers=headers, params=params)
        # Lanza una excepción para respuestas con error (4xx o 5xx)
        response.raise_for_status()
        
        # ESIOS a veces devuelve 204 No Content si no hay datos
        if response.status_code == 204:
            print(f"  > Info: No hay contenido (204) para el indicador {indicator_id} en las fechas seleccionadas.")
            return None
            
        data = response.json()
        
        # Espera para no saturar la API
        time.sleep(0.5) 
        
        return data

    except requests.exceptions.HTTPError as e:
        print(f"  > Error HTTP para indicador {indicator_id}: {e}")
        # Si el error es 429 (Too Many Requests), esperamos un poco más
        if e.response.status_code == 429:
            print("  > Rate limit alcanzado. Esperando 5 segundos...")
            time.sleep(5)
    except requests.exceptions.RequestException as e:
        print(f"  > Error de conexión para indicador {indicator_id}: {e}")
    except ValueError: # Captura errores de JSON si la respuesta no es válida
        print(f"  > Error: La respuesta para el indicador {indicator_id} no es un JSON válido.")

    return None
