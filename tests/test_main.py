
import pytest
from main import app, INDICATOR_MAP
import json

# --- Fixture para crear un cliente de test de Flask ---
@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

# --- Tests para las rutas de la API ---

def test_hello_world(client):
    """Testea la ruta raíz."""
    response = client.get('/')
    assert response.status_code == 200
    assert b'Servidor Flask funcionando' in response.data

def test_list_indicators(client):
    """Testea la ruta que lista los indicadores."""
    response = client.get('/esios/indicators')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert isinstance(data, list)
    assert set(data) == set(INDICATOR_MAP.keys())

def test_esios_indicator_data(client, mocker):
    """Testea la ruta de un indicador específico, mockeando la llamada a la API."""
    # 1. Preparamos el mock
    indicator_name = "demanda_real"
    mock_response_data = {
        'indicator': {
            'name': 'Demanda real de energía',
            'values': [{'value': 25000, 'datetime': '2023-10-27T10:00:00'}]
        }
    }
    mocker.patch('main.get_esios_data', return_value=mock_response_data)

    # 2. Hacemos la llamada a nuestra API
    response = client.get(f'/esios/{indicator_name}')

    # 3. Verificamos el resultado
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['indicator']['name'] == 'Demanda real de energía'
    assert data['indicator']['values'][0]['value'] == 25000

def test_esios_indicator_not_found(client):
    """Testea el caso de un indicador no válido."""
    response = client.get('/esios/indicador_falso')
    assert response.status_code == 404
    data = json.loads(response.data)
    assert 'error' in data

def test_download_all_indicators(client, mocker):
    """Testea la descarga del fichero XLSX, mockeando la llamada a la API."""
    # 1. Preparamos el mock para que devuelva datos para cualquier indicador
    mock_response_data = {
        'indicator': {
            'name': 'Datos Falsos',
            'values': [{'value': 123, 'datetime': '2023-10-27T12:00:00'}]
        }
    }
    mocker.patch('main.get_esios_data', return_value=mock_response_data)

    # 2. Hacemos la llamada
    response = client.get('/esios/download_all')

    # 3. Verificamos la respuesta
    assert response.status_code == 200
    assert response.mimetype == 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    assert response.headers['Content-Disposition'] == 'attachment; filename=esios_data.xlsx'

