# Carga de datos

# Importar librerías necesarias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def load_data_from_db(db_path, table_name):
    """
    Carga los datos de la base de datos SQLite y los pivota a un formato ancho.
    """
    # Definimos los indicadores que queremos cargar
    INDICATORS_TO_FETCH = {
        # --- PRECIOS Y COSTES DEL MERCADO ---
        1013: "price_pvpc",                  # PVPC (€/MWh) - NUESTRA VARIABLE OBJETIVO PRINCIPAL
        600: "price_spot_es",                # Precio del mercado spot en España (€/MWh)
        872: "price_tertiary_reserve",
        886: "price_secondary_reserve_up",
        887: "price_secondary_reserve_down",
        589: "price_desvios",
        598: "price_restricciones_up",
        599: "price_restricciones_down",
        1742: "price_gas_mibgas",
        1293: "price_co2_emissions",
        # --- DEMANDA ---
        10260: "demand_real",
        10368: "demand_forecast_total",
        543: "demand_programmed_pbf",
        # --- GENERACIÓN PROGRAMADA (PBF) ---
        484: "gen_programmed_pbf_total",
        460: "gen_programmed_pbf_wind",
        457: "gen_programmed_pbf_solar",
        448: "gen_programmed_pbf_hydro",
        451: "gen_programmed_pbf_nuclear",
        454: "gen_programmed_pbf_gas_cc",
        445: "gen_programmed_pbf_carbon",
        # --- GENERACIÓN MEDIDA (Tiempo Real) ---
        10370: "gen_measured_wind",
        10371: "gen_measured_gas_cc",
        10372: "gen_measured_solar_pv",
        10373: "gen_measured_hydro",
        10374: "gen_measured_nuclear",
        10375: "gen_measured_carbon",
        10389: "gen_measured_solar_thermal",
        10390: "gen_measured_other_renewables",
        10391: "gen_measured_cogen",
        # --- INTERCONEXIONES INTERNACIONALES (Saldo) ---
        10220: "inter_saldo_fr",
        10221: "inter_saldo_pt",
        10222: "inter_saldo_ma",
        10223: "inter_saldo_ad",
        # --- INTERCONEXIONES (Programado por frontera) ---
        1780: "inter_prog_fr_es_export",
        1781: "inter_prog_es_fr_import",
        10213: "inter_prog_pt_es_export",
        10214: "inter_prog_es_pt_import",
        10215: "inter_prog_ma_es_export",
        10216: "inter_prog_es_ma_import",
        10217: "inter_prog_ad_es_export",
        10218: "inter_prog_es_ad_import",
        # --- ENERGÍA (Volúmenes) ---
        804: "vol_energy_casada_spot",
        816: "vol_energy_comprada_spot",
        828: "vol_energy_vendida_spot",
        852: "vol_energy_secondary_up",
        853: "vol_energy_secondary_down",
        841: "vol_energy_tertiary_up",
        842: "vol_energy_tertiary_down",
    }
    
    conn = sqlite3.connect(db_path)
    # La tabla correcta es 'data', no 'energy_market_data'
    df = pd.read_sql(f'SELECT * FROM {table_name}', conn)
    conn.close()

    # Mapear los IDs de indicadores a nombres de columna
    df['indicator_name'] = df['indicator'].map(INDICATORS_TO_FETCH)
    df = df.dropna(subset=['indicator_name'])
    
    # Pivotar la tabla
    df_pivoted = df.pivot_table(index='datetime', columns='indicator_name', values='value')
    df_pivoted.columns.name = None
    df_pivoted.index = pd.to_datetime(df_pivoted.index)
    
    return df_pivoted

# Definir la ruta de la base de datos
DB_PATH = '/esios_ml_database.db'
TABLE_NAME = 'energy_market_data'

print("Cargando el dataset...")
try:
    df = load_data_from_db(DB_PATH, TABLE_NAME)
except Exception as e:
    print(f"Error al cargar la base de datos: {e}")
    df = pd.DataFrame()

if df.empty:
    print("No se pudo cargar un DataFrame válido. Terminando el script.")
    exit()

print("Dimensiones del dataset:", df.shape)
print("\nPrimeras 5 filas del dataset:")
print(df.head())

## Preprocesamiento de Datos

print("\nInformación general del dataset:")
df.info()

print("\nResumen estadístico:")
print(df.describe())

# Calcular el porcentaje de datos faltantes por columna
missing_pct = df.isnull().mean() * 100
print("\nPorcentaje de valores faltantes por columna:")
print(missing_pct.sort_values(ascending=False))

# Identificar y eliminar columnas con más del 50% de datos faltantes
cols_to_drop = missing_pct[missing_pct > 50].index.tolist()
print("\nColumnas a eliminar (más del 50% de datos faltantes):", cols_to_drop)
df = df.drop(columns=cols_to_drop)
print("Nuevas dimensiones del dataset:", df.shape)

# Para las columnas que aún tienen valores faltantes, imputar con la mediana
print("\nImputando valores faltantes con la mediana...")
for col in df.columns:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
print("Valores faltantes restantes:", df.isnull().sum().sum())

# Se eliminan las columnas categóricas, ya que no se tienen en este dataset
# (El código original era para un dataset de préstamos con variables categóricas)

# Separar la variable objetivo (price_pvpc) de las variables predictoras
if 'price_pvpc' not in df.columns:
    print("\nError: La variable 'price_pvpc' no se encuentra en el dataset. No se puede entrenar el modelo.")
    exit()

X = df.drop('price_pvpc', axis=1)
y = df['price_pvpc']

print("\nDimensiones de las variables predictoras (X):", X.shape)
print("Dimensiones de la variable objetivo (y):", y.shape)

# Dividir los datos en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nDimensiones de X_train:", X_train.shape)
print("Dimensiones de X_test:", X_test.shape)

## Escalado de Datos

# Se aplica StandardScaler para escalar las variables numéricas
scaler = StandardScaler().fit(X_train)
X_train = pd.DataFrame(scaler.transform(X_train), index=X_train.index, columns=X_train.columns)
X_test = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)

# Eliminar valores NaN de los conjuntos de entrenamiento y prueba
# Se incluye la función para mantener la robustez, aunque con la imputación previa no debería ser necesaria
def remove_nans(X_train, X_test, y_train, y_test):
    train_indices_to_drop = X_train[X_train.isna().any(axis=1)].index.union(y_train[y_train.isna()].index)
    test_indices_to_drop = X_test[X_test.isna().any(axis=1)].index.union(y_test[y_test.isna()].index)

    if not train_indices_to_drop.empty:
        X_train = X_train.drop(train_indices_to_drop)
        y_train = y_train.drop(train_indices_to_drop)
    
    if not test_indices_to_drop.empty:
        X_test = X_test.drop(test_indices_to_drop)
        y_test = y_test.drop(test_indices_to_drop)
        
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = remove_nans(X_train, X_test, y_train, y_test)

print("\nDimensiones de los conjuntos tras el escalado y limpieza:")
print("Dimensiones de X_train:", X_train.shape)
print("Dimensiones de X_test:", X_test.shape)

## Modelo de Machine Learning - Random Forest Regressor

# Se entrena un modelo de Random Forest para regresión, ya que es el tipo de problema a resolver
print("\nEntrenando el modelo de Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Modelo entrenado con éxito.")

# Realizar predicciones sobre el conjunto de prueba
y_pred = model.predict(X_test)

# Evaluar el modelo con métricas de regresión
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMétricas de Evaluación del Modelo:")
print(f"Error Cuadrático Medio (MSE): {mse:.2f}")
print(f"Raíz del Error Cuadrático Medio (RMSE): {rmse:.2f}")
print(f"Coeficiente de Determinación (R^2): {r2:.4f}")

# Visualización de la importancia de las características
feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(12, 8))
sns.barplot(x=feature_importances, y=feature_importances.index)
plt.title('Importancia de las características para la predicción del precio del PVPC')
plt.xlabel('Importancia')
plt.ylabel('Característica')
plt.tight_layout()
plt.show()