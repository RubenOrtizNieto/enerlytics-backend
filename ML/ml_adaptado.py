# Carga de datos

# Importar librerías necesarias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3


# Cargar el dataset
conn = sqlite3.connect('/Users/RubenOrtiz/Desktop/Master IA y Ciencia Datos/TFM/Backend/esios_ml_database.db')
df = pd.read_sql('SELECT * FROM energy_market_data', conn)
conn.close()

print("Dimensiones del dataset:", df.shape)
display(df.head())



# Mostrar información general del dataset y resumen estadístico
df.info()
display(df.describe(include='all'))

# Calcular el porcentaje de datos faltantes por columna
missing_pct = df.isnull().mean() * 100
print("Porcentaje de valores faltantes por columna:")
display(missing_pct.sort_values(ascending=False))



# Identificar y eliminar columnas con más del 50% de datos faltantes
cols_to_drop = missing_pct[missing_pct > 50].index.tolist()
print("Columnas a eliminar (más del 50% de datos faltantes):", cols_to_drop)
df = df.drop(columns=cols_to_drop)
print("Nuevas dimensiones del dataset:", df.shape)



# Para las columnas que aún tienen valores faltantes:
# - Si la columna es numérica, se imputa con la mediana.
# - Si es categórica, se imputa asignando el valor "Missing".
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Missing")


#[markdown]
# ## La variable objetivo, loan_status, ha sido transformada en valores binarios:
# 
#  - 1 para préstamos pagados ("Fully Paid").
# 
#  - 0 para préstamos impagos ("Charged Off").
# 
# Esto permite que los modelos de clasificación trabajen con una variable objetivo bien definida.

#
# Recodificar la variable target "loan_status" a formato binario.
# Se asume que "Fully Paid" indica préstamo pagado (1) y "Charged Off" impago (0).
df['loan_status'] = df['loan_status'].map({"Fully Paid": 1, "Charged Off": 0})
print("Distribución de la variable objetivo:")
print(df['loan_status'].value_counts())


#[markdown]
# ## Reducción de Dimensionalidad mediante IV.
# 
# Determinar qué tan bien cada una de las variables separa clases mediante el information value (IV) para eliminar las columnas que tengan demasiado poco (<0.1) o demasiado alto (>0.5) impacto en el modelo, dejando de esta manera solo variabels optimas para el modelo.

#
# Función para calcular el Information Value (IV)
def calc_iv(df, feature, target, bins=10):
    """
    Calcula el IV de 'feature' respecto al 'target'.
    Para variables numéricas se realiza un binning (pd.qcut o pd.cut) y para categóricas se utiliza directamente.
    """
    temp = df[[feature, target]].copy()

    # Realizar binning si la variable es numérica
    if np.issubdtype(temp[feature].dtype, np.number):
        try:
            temp['bin'] = pd.qcut(temp[feature].fillna(-9999), q=bins, duplicates='drop')
        except Exception as e:
            temp['bin'] = pd.cut(temp[feature].fillna(-9999), bins=bins)
    else:
        temp['bin'] = temp[feature]

    total_good = (temp[target] == 1).sum()
    total_bad  = (temp[target] == 0).sum()

    iv = 0
    for grp, sub in temp.groupby('bin'):
        good = (sub[target] == 1).sum()
        bad  = (sub[target] == 0).sum()

        rate_good = good / total_good if total_good > 0 else 0.0001
        rate_bad  = bad / total_bad if total_bad > 0 else 0.0001

        # Evitar división por cero
        if rate_good == 0: rate_good = 0.0001
        if rate_bad == 0: rate_bad = 0.0001

        woe = np.log(rate_good / rate_bad)
        iv += (rate_good - rate_bad) * woe
    return iv

# Definir las variables candidatas (excluyendo la variable target y posibles identificadores)
exclude_features = ['loan_status', 'loan_id', 'addr_state'] if 'loan_id' in df.columns else ['loan_status']
features = [col for col in df.columns if col not in exclude_features]

# Calcular IV para cada variable candidata
iv_dict = {}
for feature in features:
    try:
        iv_dict[feature] = calc_iv(df, feature, 'loan_status')
    except Exception as e:
        print("Error al calcular IV para", feature, ":", e)

iv_df = pd.DataFrame.from_dict(iv_dict, orient='index', columns=['IV']).sort_values(by='IV', ascending=False)
print("Valores de Information Value (IV):")
display(iv_df)


#
# Seleccionar las variables con IV entre 0.1 y 0.5 (indicativas de discriminación útil sin riesgo de "leakage")
selected_features = iv_df[(iv_df['IV'] >= 0.1) & (iv_df['IV'] <= 0.5)].index.tolist()
print("Variables seleccionadas según IV:", selected_features)

# Crear un DataFrame que contenga las variables seleccionadas y la variable target
df_iv = df[selected_features + ['loan_status']]
print("Dimensiones del dataset tras la selección por IV:", df_iv.shape)


#[markdown]
# ## Reducción de Dimensionalidad mediante Correlacion.
# 
# Se ha calculado la matriz de correlación para identificar posibles redundancias entre variables. Posteriormente, se aplicó Análisis de Componentes Principales (PCA) para reducir la dimensionalidad, conservando el 95% de la varianza. Esto ayuda a mejorar la eficiencia computacional y reducir el riesgo de sobreajuste.

#
# Identificar variables numéricas dentro de las seleccionadas
numeric_features = [col for col in selected_features if df_iv[col].dtype in [np.float64, np.int64]]

# Calcular la matriz de correlación absoluta
corr_matrix = df_iv[numeric_features].corr().abs()

# Crear una máscara para la parte superior de la matriz
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Identificar variables con correlación mayor a 0.8
high_corr_features = [column for column in upper.columns if any(upper[column] > 0.8)]
print("Variables con alta correlación (>0.8) a eliminar:", high_corr_features)

# Eliminar las variables con alta correlación
df_final = df_iv.drop(columns=high_corr_features)
print("Dimensiones finales tras eliminar variables altamente correlacionadas:", df_final.shape)


#[markdown]
# Las variables categóricas han sido convertidas en valores numéricos utilizando codificación ordinal (mapeo a valores enteros). Esto facilita su uso en modelos como Árbol de Decisión y Random Forest, que pueden manejar variables categóricas de manera eficiente

#
# Identificar las variables categóricas en el DataFrame final
cat_features = [col for col in df_final.columns if df_final[col].dtype == 'object']
print("Variables categóricas identificadas:", cat_features)

# Transformaciones específicas:
# Para variables ordinales (por ejemplo, "grade" o "emp_length") es buena práctica mapear a valores numericos.
if 'grade' in df_final.columns:
    grade_mapping = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
    df_final['grade'] = df_final['grade'].map(grade_mapping)

if 'emp_length' in df_final.columns:
    # Función para extraer la duración en años del empleo
    import re
    def parse_emp_length(x):
        if isinstance(x, str):
            if '<' in x:
                return 0
            elif '10+' in x:
                return 10
            else:
                num = re.findall(r'\d+', x)
                return int(num[0]) if num else 0
        return x
    df_final['emp_length'] = df_final['emp_length'].apply(parse_emp_length)

#Para el resto de variables categóricas nominales, aplicar one-hot encoding
df_final = pd.get_dummies(df_final, columns=cat_features, drop_first=True)
print("Dimensiones finales tras la codificación:", df_final.shape)


#
# Visualizar las primeras filas del dataset final procesado
display(df_final.head())


#
from sklearn.model_selection import train_test_split

# Separar la variable objetivo de las variables predictoras
X = df_final.drop('loan_status', axis=1)
y = df_final['loan_status']

# Dividir los datos en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Verificar las dimensiones de los conjuntos resultantes
print("Dimensiones de X_train:", X_train.shape)
print("Dimensiones de X_test:", X_test.shape)
print("Dimensiones de y_train:", y_train.shape)
print("Dimensiones de y_test:", y_test.shape)


#[markdown]
# ## Division de conjuntos
# Se ha aplicado StandardScaler para escalar las variables numéricas. Esto estandariza la distribución de los datos con media 0 y desviación estándar 1, beneficiando modelos como Regresión Logística y AdaBoost, que son sensibles a la escala de las variables.
# 
# Además se eliminan todos los valores NaN de lso conjutnso de entrenamiento para evitar entrenar el modelo con la mejor calidad de datos.

#
# Escalado de datos
from sklearn import preprocessing
scaler = preprocessing.StandardScaler().fit(X_train)
X_train = pd.DataFrame(scaler.transform(X_train), index=X_train.index, columns=X_train.columns)
X_test = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)


#
# Función para eliminar NaNs de los conjuntos de entrenamiento y prueba
def remove_nans(X_train, X_test, y_train, y_test):
    # Encontrar índices donde y_train es NaN
    nan_indices_y_train = y_train[y_train.isna()].index
    # Encontrar índices donde X_train tiene filas con NaN
    nan_indices_X_train = X_train[X_train.isna().any(axis=1)].index
    # Combinar índices de NaN para los conjuntos de entrenamiento
    common_indices_train = set(nan_indices_y_train) | set(nan_indices_X_train)

    # Encontrar índices donde y_test es NaN
    nan_indices_y_test = y_test[y_test.isna()].index
    # Encontrar índices donde X_test tiene filas con NaN
    nan_indices_X_test = X_test[X_test.isna().any(axis=1)].index
    # Combinar índices de NaN para los conjuntos de prueba
    common_indices_test = set(nan_indices_y_test) | set(nan_indices_X_test)

    # Eliminar filas de los conjuntos de entrenamiento
    if common_indices_train:
        X_train = X_train.drop(common_indices_train)
        y_train = y_train.drop(common_indices_train)

    # Eliminar filas de los conjuntos de prueba
    if common_indices_test:
        X_test = X_test.drop(common_indices_test)
        y_test = y_test.drop(common_indices_test)

    return X_train, X_test, y_train, y_test

# Eliminar NaNs de los conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = remove_nans(X_train, X_test, y_train, y_test)

#
# Volvemos a Verificar las dimensiones de los conjuntos resultantes
print("Dimensiones de X_train:", X_train.shape)
print("Dimensiones de X_test:", X_test.shape)
print("Dimensiones de y_train:", y_train.shape)
print("Dimensiones de y_test:", y_test.shape)


#[markdown]
# # MODELOS DE APRENDIZAJE AUTOMATICO
# Se han entrenado cuatro modelos de clasificación para comparar su desempeño:

#[markdown]
# # REGRESIÓN LOGISTICA
# Modelo lineal que asigna probabilidades a las clases mediante una función sigmoide. Es simple y eficiente para datasets donde las clases son linealmente separables.
# 
# Fortalezas: Fácil interpretación, rápido entrenamiento.
# 
# Debilidades: Baja capacidad para capturar relaciones no lineales.

#
from sklearn.linear_model import LogisticRegression

# Crear el modelo de regresión logística; se aumenta max_iter para asegurar la convergencia
modelo = LogisticRegression(max_iter=1000)

# Entrenar el modelo con los datos de entrenamiento
modelo.fit(X_train, y_train)

print("Modelo entrenado con éxito.")


#
from sklearn.metrics import confusion_matrix, classification_report

# Realizar predicciones sobre el conjunto de prueba
y_pred = modelo.predict(X_test)

# Calcular la matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("Matriz de Confusión:")
print(cm)

# Generar el reporte de clasificación con métricas de precisión, recall y F1-score
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))


#
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Calcular las probabilidades de predicción para la clase positiva
y_prob = modelo.predict_proba(X_test)[:, 1]

# Calcular la curva ROC y el AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Graficar la curva ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='Curva ROC (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo de Regresión Logística')
plt.legend(loc="lower right")
plt.show()


#[markdown]
# # **MODELO DE ARBOL DE DECISIÓN**
# Modelo basado en particiones recursivas de los datos según criterios de entropía o ganancia de información.
# 
# Fortalezas: Captura relaciones no lineales, fácil interpretación.
# 
# Debilidades: Puede sobreajustar si no se poda adecuadamente.

#
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Crear el modelo de árbol de decisión
arbol = DecisionTreeClassifier(random_state=42)

# Entrenar el modelo con los datos de entrenamiento
arbol.fit(X_train, y_train)

# Realizar predicciones sobre el conjunto de prueba
y_pred_arbol = arbol.predict(X_test)

# Evaluar el modelo (ejemplo: precisión)
precision_arbol = accuracy_score(y_test, y_pred_arbol)
print(f"Precisión del modelo de árbol de decisión: {precision_arbol}")


#
from sklearn.metrics import confusion_matrix, classification_report

# Calcular la matriz de confusión
cm = confusion_matrix(y_test, y_pred_arbol)
print("Matriz de Confusión:")
print(cm)

# Generar el reporte de clasificación con métricas de precisión, recall y F1-score
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred_arbol))

#
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Calcular las probabilidades de predicción para la clase positiva
y_prob = arbol.predict_proba(X_test)[:, 1]

# Calcular la curva ROC y el AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Graficar la curva ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='Curva ROC (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo de Arbol de Decisión')
plt.legend(loc="lower right")
plt.show()


#[markdown]
# ## Búsqueda de parametrización Opitima
# Realizamos una busqueda entre varias opciones de parametros, para obtener la que mejor ajusta el modelo a los datos.
# y tras la busqueda se vuelve a evaluar el modelo y comparamos resultados.

#
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
# Definimos la cuadrícula de hiperparámetros
param_grid = {
    'max_depth': [3, 5, 10, None],  # Explorar diferentes profundidades del árbol
    'min_samples_split': [2, 5, 10],  # Número mínimo de muestras para dividir un nodo
    'min_samples_leaf': [1, 2, 4],  # Número mínimo de muestras en una hoja
    'criterion': ['gini', 'entropy']  # Función para medir la calidad de la división
}

# Create a new Decision Tree classifier for grid search
arbol_grid = DecisionTreeClassifier(random_state=42)

# Configuramos el Grid Search con validación cruzada
grid_search = GridSearchCV(
    estimator=arbol_grid,  # Modelo base
    param_grid=param_grid,  # Cuadrícula de hiperparámetros
    cv=5,  # Número de pliegues para validación cruzada
    scoring='accuracy',  # Métrica a optimizar
    verbose=1,  # Mostrar progreso del proceso
    n_jobs=-1  # Usar todos los núcleos disponibles
)

# Perform grid search on the training data
grid_search.fit(X_train, y_train)

# Store the best estimator (the best model found by grid search)
best_tree_grid = grid_search.best_estimator_

# Mejores hiperparámetros encontrados
print("Mejores parámetros elegidos:", grid_search.best_params_)

#
from sklearn.metrics import accuracy_score
# Evaluate the best model on the training data
y_train_pred_grid = best_tree_grid.predict(X_train)
print("Accuracy en el conjunto de entrenamiento:", accuracy_score(y_train, y_train_pred_grid))

#
from sklearn.metrics import confusion_matrix, classification_report
# Realizar predicciones sobre el conjunto de prueba con el mejor arbol
y_pred_grid = best_tree_grid.predict(X_test)

# Calcular la matriz de confusión
cm_grid = confusion_matrix(y_test, y_pred_grid)
print("Matriz de Confusión:")
print(cm_grid)

# Generar el reporte de clasificación con métricas de precisión, recall y F1-score
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred_grid))

#
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Calcular las probabilidades de predicción para la clase positiva (Optimized Decision Tree)
y_prob_best_tree = best_tree_grid.predict_proba(X_test)[:, 1]

# Calcular la curva ROC y el AUC
fpr_best_tree, tpr_best_tree, thresholds_best_tree = roc_curve(y_test, y_prob_best_tree)
roc_auc_best_tree = auc(fpr_best_tree, tpr_best_tree)

# Graficar la curva ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr_best_tree, tpr_best_tree, color='darkorange', lw=2, label='Curva ROC (AUC = %0.2f)' % roc_auc_best_tree)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo de Arbol de Decisión Optimizada')
plt.legend(loc="lower right")
plt.show()

#[markdown]
# Como se puede ver, la optimización de parametros resulta ser muy costosa computacionalmente, pero proporciona una mejora sustancial en el entrenamiento del modelo.

#[markdown]
# # RANDOM FOREST
# Agrupamiento de múltiples árboles de decisión entrenados sobre muestras aleatorias del dataset.
# 
# Fortalezas: Reduce el sobreajuste, mayor estabilidad que un árbol único.
# 
# Debilidades: Mayor costo computacional.

#
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Crear el modelo de árbol de decisión
forest = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=50)

# Entrenar el modelo con los datos de entrenamiento
forest.fit(X_train, y_train)

# Realizar predicciones sobre el conjunto de prueba
y_pred_forest = arbol.predict(X_test)

# Evaluar el modelo (ejemplo: precisión)
precision_forest = accuracy_score(y_test, y_pred_forest)
print(f"Precisión del modelo de Random Forest: {precision_forest}")


#
from sklearn.metrics import confusion_matrix, classification_report

# Realizar predicciones sobre el conjunto de prueba
y_pred = forest.predict(X_test)

# Calcular la matriz de confusión
cm = confusion_matrix(y_test, y_pred_forest)
print("Matriz de Confusión:")
print(cm)

# Generar el reporte de clasificación con métricas de precisión, recall y F1-score
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred_forest))

#
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Calcular las probabilidades de predicción para la clase positiva
y_prob = forest.predict_proba(X_test)[:, 1]

# Calcular la curva ROC y el AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Graficar la curva ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='Curva ROC (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo de Random Forest')
plt.legend(loc="lower right")
plt.show()

#
test_prediccion_1 = forest.predict(X_test)
test_prediccion_1

#
test_predic_prob_1 = forest.predict_proba(X_test)
test_predic_prob_1

#
cm = confusion_matrix(y_test, test_prediccion_1)
sns.heatmap(cm, annot=True, fmt="d")

#[markdown]
# Con dimensiones tan grandes es posible que se gaste toda la memoria en la representación del árbol.

#
# Guardamos el primer árbol de random forest
#tree_1 = forest.estimators_[1]

#
from sklearn import tree
#Visualización del primero

#fig = plt.figure(figsize=(25,20))
#tree.plot_tree(tree_1, feature_names=df_final.columns, filled=True)

#[markdown]
# # ADA BOOST
# Algoritmo de boosting que combina múltiples clasificadores débiles (generalmente árboles de decisión) para mejorar la precisión.
# 
# Fortalezas: Excelente desempeño en datasets con ruido, buen manejo del desbalance de clases.
# 
# Debilidades: Sensible a datos atípicos y ruidosos.

#
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier

# Crear el modelo AdaBoost
ada_boost = AdaBoostClassifier(random_state=42)

# Entrenar el modelo
ada_boost.fit(X_train, y_train)

# Realizar predicciones
y_pred_ada = ada_boost.predict(X_test)

# Evaluar el modelo
precision_ada = accuracy_score(y_test, y_pred_ada)
print(f"Precisión del modelo AdaBoost: {precision_ada}")

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred_ada)
print("Matriz de Confusión:")
print(cm)

# Reporte de clasificación
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred_ada))

# Curva ROC y AUC
y_prob = ada_boost.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Graficar la curva ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='Curva ROC (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo AdaBoost')
plt.legend(loc="lower right")
plt.show()

# Heatmap de la matriz de confusión
sns.heatmap(cm, annot=True, fmt="d")
plt.show()


#[markdown]
# # BONUS - SUPPORT VECTOR MACHINE (SVM)
# No se ha podido copilar este modelo, ya que se trata de algoritmo muy complejo y muy costoso, el tiempo de fitting de los datos consume demasiado tiempo (>2h) para ser ejecutado.
# Pero adjunto el código de los pasos realizados.

#
from sklearn import svm
from sklearn.metrics import accuracy_score

# Crear el modelo de árbol de decisión
svm_model = svm.SVC(kernel='rbf',probability=True)

# Entrenar el modelo con los datos de entrenamiento
svm_model.fit(X_train, y_train)

# Realizar predicciones sobre el conjunto de prueba
y_pred_svm_model = arbol.predict(X_test)

# Evaluar el modelo (ejemplo: precisión)
precision_svm_model = accuracy_score(y_test, y_pred_svm_model)
print(f"Precisión del modelo de SVM Classifier: {precision_svm_model}")

#
from sklearn.metrics import confusion_matrix, classification_report

# Realizar predicciones sobre el conjunto de prueba
y_pred = svm_model.predict(X_test)

# Calcular la matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("Matriz de Confusión:")
print(cm)

# Generar el reporte de clasificación con métricas de precisión, recall y F1-score
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))

#
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Calcular las probabilidades de predicción para la clase positiva
y_prob = svm_model.predict_proba(X_test)[:, 1]

# Calcular la curva ROC y el AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Graficar la curva ROC
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='Curva ROC (AUC = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('Tasa de Falsos Positivos')
plt.ylabel('Tasa de Verdaderos Positivos')
plt.title('Curva ROC del Modelo de SVM Classifier')
plt.legend(loc="lower right")
plt.show()

#[markdown]
# # Conclusión
# 
# Si el objetivo es detectar impagos (clase 0): Árbol de Decisión o Random Forest son más efectivos, con un recall del 15%.
# 
# Si el objetivo es una clasificación global precisa: Regresión Logística o AdaBoost ofrecen un mejor rendimiento general.
# 
# Dado el desbalance del dataset, se recomienda Random Forest como modelo final, ya que logra un equilibrio razonable entre precisión y recall. Además, puede mejorarse con ajuste de hiperparámetros y técnicas de balanceo (como SMOTE) comentadas en el último webinar.


