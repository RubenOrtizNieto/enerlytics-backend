
import requests
import json

# Define la URL base de tu servidor local
BASE_URL = "http://localhost:8080"

def run_api_calls():
    """Llama a todos los endpoints de la API y muestra los resultados."""

    print(f"--- Probando el servidor en {BASE_URL} ---\n")

    # 1. Endpoint: /
    try:
        print("1. Probando endpoint: /")
        response = requests.get(f"{BASE_URL}/")
        response.raise_for_status()  # Lanza un error si la petición falla
        print(f"  Status: {response.status_code}")
        print(f"  Respuesta: {response.text}")
    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {e}")
    print("-" * 20)

    # 2. Endpoint: /esios/indicators
    try:
        print("2. Probando endpoint: /esios/indicators")
        response = requests.get(f"{BASE_URL}/esios/indicators")
        response.raise_for_status()
        print(f"  Status: {response.status_code}")
        print(f"  Respuesta JSON: {json.dumps(response.json(), indent=2)}")
    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {e}")
    print("-" * 20)

    # 3. Endpoint: /esios/<indicator_name> (usando el primer indicador de la lista)
    try:
        print("3. Probando endpoint: /esios/<indicator_name>")
        # Primero obtenemos un nombre de indicador válido
        indicator_name = requests.get(f"{BASE_URL}/esios/indicators").json()[0]
        print(f"  Usando el indicador: '{indicator_name}'")
        
        response = requests.get(f"{BASE_URL}/esios/{indicator_name}")
        response.raise_for_status()
        print(f"  Status: {response.status_code}")
        # La respuesta puede ser larga, imprimimos solo una parte o un resumen
        data = response.json()
        values_count = len(data.get('indicator', {}).get('values', []))
        print(f"  Respuesta: Se han recibido {values_count} registros para el indicador.")
        # Descomenta la siguiente línea si quieres ver el JSON completo:
        # print(json.dumps(data, indent=2))

    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {e}")
    except IndexError:
        print("  ERROR: No se pudo obtener la lista de indicadores para la prueba.")
    print("-" * 20)

    # 4. Endpoint: /esios/download_all
    try:
        print("4. Probando endpoint: /esios/download_all")
        response = requests.get(f"{BASE_URL}/esios/download_all")
        response.raise_for_status()
        print(f"  Status: {response.status_code}")
        print(f"  Tipo de Contenido: {response.headers.get('Content-Type')}")
        # Guardamos el fichero para verificarlo
        filename = "esios_data_from_command.xlsx"
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"  Fichero guardado como '{filename}'")

    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {e}")
    print("-" * 20)

if __name__ == "__main__":
    run_api_calls()
