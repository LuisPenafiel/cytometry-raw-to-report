# Taller: primeros pasos con el análisis asistido por IA

**Para:** personal técnico y médico que ya hace gating manual.
**Duración:** 90 minutos, en línea o presencial. **Grupo:** hasta 8 personas.
**Material:** la app de este repositorio (`streamlit run app.py`).

## Al terminar, cada participante sabrá

1. Seguir un tubo desde los datos sin procesar hasta el informe.
2. Comparar su gating con el del modelo y explicar las diferencias.
3. Reconocer cuándo no debe fiarse del resultado automático.
4. Liberar un resultado y saber qué le llega al LIS.

## Guion

| Min | Qué se hace | Quién habla |
|---|---|---|
| 0–10 | Cada persona cuenta qué paneles usa y qué le preocupa de la IA | El grupo |
| 10–30 | **Pestaña 1.** Cada persona mueve los cortes y busca la mayor concordancia | El grupo, por parejas |
| 30–40 | Por qué dos personas expertas no obtienen el mismo CD8 | Formador y grupo |
| 40–55 | **Pestaña 2.** Bajar la señal de CD4 hasta que el modelo falle, y arreglarlo | El grupo |
| 55–75 | **Pestaña 3.** Tres casos simulados cada persona. ¿Hay clon? | Individual |
| 75–85 | **Pestaña 4.** De borrador a final, y qué recibe el LIS | Formador |
| 85–90 | Una duda pendiente por persona y próximos pasos | El grupo |

## Consejos para quien forma

- Pregunta antes de explicar: «¿qué ves aquí?» funciona mejor que «esto es…».
- Deja que el modelo falle delante del grupo. La confianza viene de conocer los límites.
- Si alguien no está de acuerdo con el modelo, trata el caso como interesante, no como un error de esa persona.
- Con personal de TI, empieza por la pestaña 4. Con personal médico, por la 3.

## ¿Se ha aprendido?

Cada participante resuelve un caso nuevo sin ayuda y contesta:

1. ¿Qué población mirarías si el cociente kappa/lambda global es normal pero sospechas un clon?
2. El modelo duda en el 12 % de los eventos. ¿Qué haces?
3. ¿Qué diferencia hay entre un resultado `P` y uno `F`?

<details><summary>Respuestas</summary>

1. Los linfocitos B CD5+ (o la población B que parezca anómala), no el total.
2. No libero el resultado. Reviso el gating, la señal y la compensación, y consulto si no encuentro la causa.
3. `P` es preliminar; `F` lo ha revisado y firmado una persona.

</details>
