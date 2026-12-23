# Implantar un software de análisis en un laboratorio

Lista de trabajo propia, pensada para cualquier software de citometría. Hay que adaptarla a cada laboratorio.

## Antes de empezar

- [ ] Objetivo acordado: qué debe mejorar y cómo se medirá (tiempo por caso, concordancia…)
- [ ] Una persona responsable en el laboratorio y otra en TI
- [ ] Citómetros, versiones de software y formato de exportación (FCS 3.0 o 3.1)
- [ ] Paneles: marcador, fluorocromo y nombre exacto de cada canal
- [ ] Qué datos de pacientes salen del laboratorio, adónde van y quién lo autoriza
- [ ] LIS: formato, códigos de cada prueba y un entorno de pruebas

## Comprobación con muestras del laboratorio

- [ ] Casos normales **y** patológicos, elegidos antes de ver ningún resultado
- [ ] Diferencia aceptable por población, acordada **antes** de comparar
- [ ] Gating manual hecho sin ver el resultado del software
- [ ] Cada discrepancia revisada y con su causa anotada
- [ ] Decisión firmada por la dirección del laboratorio

## Puesta en marcha

- [ ] Formación hecha y evaluada ([guion del taller](taller_90_minutos.md))
- [ ] Qué hacer si el sistema no está disponible
- [ ] Contacto para dudas y tiempo de respuesta
- [ ] Revisión a las 2 semanas y a los 3 meses

## Problemas frecuentes

| Lo que dice el laboratorio | Causas probables | Primera comprobación |
|---|---|---|
| «Una población ha desaparecido» | Cambio de voltaje, lote o canal mal asignado | Ver el gráfico sin gates. ¿Está la población, pero desplazada? |
| «Salen dobles positivos que no existen» | Compensación incorrecta o dobletes | Matriz usada y fecha; gate de singletes |
| «La IA no coincide con nosotros» | Definición distinta de la población, o señal distinta a la del entrenamiento | Comparar los dos gates en el mismo gráfico |
| «El archivo no se abre» | Exportación incompleta, o falta la matriz | Tamaño del archivo, versión FCS y clave `$SPILLOVER` |
| «El resultado no llega al LIS» | ID de muestra o código distintos | Mensaje enviado y respuesta (ACK) |
| «Los resultados cambian de un día a otro» | Control de calidad del citómetro o tiempo desde la extracción | Registro de calidad de ese día |

## Qué enviar a ingeniería

Un aviso útil ahorra días. Incluye siempre:

1. Qué se esperaba y qué ocurrió.
2. Un archivo de ejemplo **anonimizado** (revisa también las palabras clave del FCS: pueden llevar el nombre del paciente).
3. Desde cuándo pasa, y si pasa siempre o a veces.
4. Panel, citómetro y versión del software.
5. A cuántos casos afecta y si bloquea el trabajo.
