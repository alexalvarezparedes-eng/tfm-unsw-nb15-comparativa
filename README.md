# Comparativa de modelos de aprendizaje automático para la detección de intrusiones en red (UNSW-NB15)

Código y registros del Trabajo Fin de Máster de Álex Ricardo Álvarez Paredes (Máster Universitario en Inteligencia Artificial, UNIR, 2026). Descritos en el Anexo A de la memoria.

## Estructura

- `codigo/`: módulos de Python de los experimentos E1 a E9 y E2b, análisis, referencias y figuras.
- `registros/`: registros y métricas resumidas de cada experimento, de los que proceden las cifras de la memoria.
- `datos/MANIFIESTO.txt`: origen y huellas SHA-256 de los ficheros de UNSW-NB15 (no se redistribuyen).

## Requisitos y ejecución

Requisitos: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1,
statsmodels 0.15.0, Matplotlib 3.11.2.

Datos (véase datos/MANIFIESTO.txt): UNSW_NB15_training-set.csv y UNSW_NB15_testing-set.csv en la carpeta indicada por la variable de
entorno UNSW_DATA (por defecto /home/claude/data). Huellas SHA-256:
  training: bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa
  testing:  734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559
Los resultados se escriben en la carpeta indicada por UNSW_RES (por defecto /home/claude/res).

Orden de ejecución (desde la carpeta codigo/):
```
  1. e1_preparacion.py         limpieza y particiones (E1)
  2. e2_ajuste.py              búsqueda de hiperparámetros (E2)
     (o e2_desde_log.py ../registros/e2.log para reutilizar las configuraciones registradas)
  3. e3_evaluacion.py test     protocolo A (E3); registra también las probabilidades sobre la prueba sin limpiar (E9)
     e3_evaluacion.py cv       protocolo B (E3)
  4. analisis.py               métricas, bootstrap y contrastes de la evaluación principal
  5. e4_protocolos.py          diagnóstico de protocolos (E4)
  6. e5_interpretabilidad.py   dependencia de atributos y diagnóstico de TTL (E5)
  7. analisis_e45.py           resumen de E4 y E5
  8. e6_umbral.py              umbral fijado en validación (E6)
  9. e7_desplazamiento.py      validación adversarial (E7)
 10. e9_sensibilidad.py        particiones oficiales sin limpiar (E9)
 11. E8 (sin atributos de tiempo de vida), en una carpeta propia con las particiones y configuraciones copiadas:
       UNSW_RES=<res_sinttl> UNSW_DROP=sttl,dttl,ct_state_ttl python3 e3_evaluacion.py test
       UNSW_RES=<res_sinttl> UNSW_DROP=sttl,dttl,ct_state_ttl python3 e3_evaluacion.py cv
 12. E2b (espacios ampliados), en otra carpeta con las particiones y configuraciones copiadas:
       UNSW_RES=<res_v2> python3 e2b_ampliacion.py
       UNSW_RES=<res_v2> python3 e3_evaluacion.py test
 13. referencia_sttl.py y referencia_mayoritaria.py   referencias del apartado 5.3.6
     recuento_duplicados.py   duplicados según su definición (apartado 6.2); escribe duplicados.json
 14. verificacion.py           comprobación de recuentos y probabilidades
 15. analisis_v2.py            análisis de E2b y E6-E9 (variables UNSW_RES, UNSW_RES_SINTTL, UNSW_RES_V2)
 16. fig_*.py                  figuras (carpeta de salida: UNSW_FIG)
```

Duración aproximada en una máquina de 2 núcleos y 7 GB: seis horas.

Los ficheros intermedios (particiones, predicciones y probabilidades por ejecución) no se incluyen por su tamaño;
se regeneran de forma determinista con los scripts. La carpeta registros/ contiene los logs y las métricas resumidas;
registros/sinttl/ y registros/e2b/ contienen los del escenario sin atributos de tiempo de vida (E8) y de la
ampliación de los espacios de búsqueda (E2b).
