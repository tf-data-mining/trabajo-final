# Propósito del proyecto
Este proyecto construye un prototipo analítico reproducible para descubrir segmentos de clientes y patrones de compra en el caso sintético Retail Andino, sin desarrollar una aplicación web ni un sistema productivo. El objetivo es transformar datos crudos heterogéneos en evidencia estructurada y verificable que respalde recomendaciones, separando claramente hallazgos, hipótesis y decisiones.

# Qué se va a hacer y cómo
1. Auditoría y preparación trazable: diagnosticar la calidad inicial de los datos crudos (clientes, productos, tickets y detalle_compras), aplicar reglas de limpieza y dominio de forma selectiva—como normalizar categorías, corregir valores fuera de rango o negativos donde corresponda e imputar faltantes sin eliminar atípicos automáticamente—y registrar cada modificación en una bitácora conservando los originales.

2. Reserva previa para validación: apartar un 20 % de los clientes (con todos sus tickets y compras) antes de minar patrones, registrando el reparto por periodo y canal para evaluar la estabilidad de las reglas seleccionadas sin reajustar umbrales.

3. Segmentación y reducción dimensional: analizar las variables numéricas del perfil 2025, aplicar reducción de dimensionalidad examinando varianza retenida y cargas, y comparar enfoques de agrupamiento sobre datos escalados y transformados evaluando tamaños, perfiles, tiempos, ruido y métricas válidas.

4. Patrones frecuentes y reglas de asociación: construir canastas por ticket, contrastar algoritmos de minería bajo idénticas condiciones y umbrales acotados a longitud máxima de tres productos, verificar equivalencia de resultados, analizar métricas de asociación (filtrando reglas débiles o engañosas) e identificar conjuntos cerrados y maximales dentro de ese universo acotado.

5. Patrones emergentes y skypatterns: contrastar grupos relevantes (Campaña frente a Referencia y Online frente a Tienda) usando soportes relativos, conteos y tasas de crecimiento controlando denominadores cero, y calcular patrones no dominados según dominancia de Pareto sobre soporte, tamaño y margen de referencia en el universo candidato filtrado.

6. Verificación y síntesis: validar las reglas en la reserva separada, generar visualizaciones con títulos, unidades, escalas y lectura analítica, y formular recomendaciones acotadas por sus límites y sin atribuir causalidad.