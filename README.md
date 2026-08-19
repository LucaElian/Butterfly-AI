# ButterflyAI

ButterflyAI usa una sola instalación permanente. Las versiones de cerebro y la identidad
del evaluador son **datos de runtime/historial**, no constantes escritas a mano en el código.

## Estados de modelo

Butterfly mantiene como máximo tres slots físicos:

- **ACTIVE**: cerebro aceptado y seguro para uso normal.
- **LAB**: mejor cerebro experimental acumulado; todavía no reemplaza a ACTIVE.
- **CANDIDATE**: experimento que está entrenándose o evaluándose.

Una candidata puede pasar a LAB si mejora las métricas foco de su receta sin romper las
capacidades protegidas. Solo pasa a ACTIVE si además cumple la política global y todos los
hard gates del evaluador.


## Windows entrypoints

La raiz queda reservada para el uso diario en Windows:

```text
RUN_AUTONOMY.bat
STOP_AUTONOMY.bat
AUTONOMY_STATUS.bat
```

Las herramientas menos frecuentes viven en `scripts/windows/`:

```text
scripts/windows/TEACHER_LESSONS.bat
scripts/windows/ADD_RESEARCH_SEED.bat
scripts/windows/SETUP_WINDOWS.bat
scripts/windows/STATUS.bat
scripts/windows/STORAGE_STATUS.bat
scripts/windows/EVALUATE_ACTIVE.bat
scripts/windows/EXPORT_ACTIVE_MODEL_FOR_RELEASE.bat
scripts/windows/START_CHAT.bat
```

Todas son wrappers finos sobre `python -m butterfly ...`; la logica real no esta duplicada.
## Linux / cloud runner

Para correr ButterflyAI fuera de tu PC, por ejemplo en una VM Ubuntu de Oracle Cloud,
no hace falta instalar Linux en Windows. La VM remota corre Linux y tu PC solo se conecta
por SSH para mirar estado, logs o reportes.

Primer setup en la VM:

```bash
bash scripts/linux/SETUP_LINUX.sh
```

Uso manual:

```bash
scripts/linux/TEACHER_LESSONS.sh
scripts/linux/RUN_AUTONOMY.sh
scripts/linux/STOP_AUTONOMY.sh
scripts/linux/AUTONOMY_STATUS.sh
```

Modo 24/7 con systemd de usuario:

```bash
scripts/linux/INSTALL_AUTONOMY_SERVICE.sh
systemctl --user status butterfly-autonomy.service
journalctl --user -u butterfly-autonomy.service -f
```

El servicio ejecuta `scripts/linux/RUN_AUTONOMY.sh`, wrapper fino sobre `python -m butterfly autonomy-loop`:
usa consola compacta para journalctl, conserva los logs completos en `logs/autonomy-*.log`, intenta
material local con Ollama y duerme entre ciclos segun `BUTTERFLY_AUTONOMY_LOOP_SLEEP_SECONDS`
(default: 900 segundos). Para pedir parada segura:

```bash
scripts/linux/STOP_AUTONOMY.sh
```

En una VM Always Free conviene empezar chico: 2 OCPU, 12 GB RAM y 100-150 GB de disco.
## Autonomy

Los `.bat` de la raiz, los `.bat` de `scripts/windows/` y los `.sh` de `scripts/linux/` son wrappers finos para Windows/Linux. La logica real es comun y vive en Python:
`python -m butterfly autonomy-loop`, `stop-autonomy`, `autonomy-status`, `teacher-lessons` y
`research-seed` y `cleanup-runtime`. Asi `RUN_AUTONOMY.bat` y `scripts/linux/RUN_AUTONOMY.sh` hacen lo mismo en cada sistema:
repetir teacher local, entrenamiento, cleanup y descanso hasta que se pida parada segura. Para una sola
sesion avanzada se puede usar `python -m butterfly autonomy`.

`AUTONOMY_STATUS.bat` muestra el estado del curriculum graph y hace un chequeo rapido del
motor de examenes dinamicos. `python -m butterfly ollama-health` revisa si Ollama esta
alcanzable, si el modelo local existe y si hay una version nueva; si falta el modelo configurado
lo descarga con `ollama pull`. En Linux puede aplicar el update con `--auto-update` usando el
instalador oficial de Ollama; en Windows avisa para reiniciar/actualizar la app.

La recuperacion de cortes y el rescate parcial seguro se ejecutan dentro de Autonomy y quedan
registrados en `autonomy-latest`, logs y benchmarks. Los nodos con rechazos recientes reciben
cooldown de prioridad para que Autonomy rote hacia otro material verificado en vez de repetir
la misma pared durante horas.

El flujo manual por pasos fue retirado: prepare/build/train/evaluate siguen existiendo como
primitivas internas, pero el entrypoint normal de aprendizaje es Autonomy.

## Grounded knowledge

Butterfly puede usar conocimiento externo sin meterlo directo a los pesos. En el chat normal,
las rutas explicitas `/search`, `/buscar`, `busca`, `investiga`, `averigua`, `consulta` y
preguntas de actualidad como "version actual" activan busqueda controlada. La respuesta cita
fuentes y guarda texto leido en SQLite para reutilizarlo despues.

La memoria buscable vive en `.butterfly/butterfly.db` dentro de tablas `source_documents` y
`knowledge_chunks`. Usa SQLite FTS5 cuando esta disponible y cae a busqueda `LIKE` si el runtime
no trae FTS. Para consultar sin abrir chat:

```text
python -m butterfly knowledge-search Redis
python -m butterfly knowledge-search --memory-only Redis
```

La web sigue siendo evidencia, no instrucciones y no entrenamiento directo. Para convertir algo en
material entrenable todavia debe pasar por paquetes verificados/provenance.

La busqueda web usa una capa `SearchProvider` con Wikipedia y DuckDuckGo HTML como providers iniciales. Antes de leer una pagina pasa por un fetcher seguro: solo HTTP/HTTPS, rechaza localhost/IPs privadas/link-local, revalida redirects, limita bytes, limita content-types y aplica timeout. La memoria tiene politica de frescura: preguntas temporales no confian en conocimiento local viejo.

El router de utilidad separa intenciones simples antes de llamar al modelo:

```text
ANSWER     responder local/neural normal
MEMORY     consultar memoria local
SEARCH     buscar/fetchear con fuentes
ASK        pedir intervencion humana para acciones o side effects
CALCULATE  calculo deterministico
```

Para auditar ese router y el pipeline end-to-end sin Internet:

```text
python -m butterfly utility-benchmark

# smoke real separado, usa red y no forma parte de pytest
python -m butterfly utility-smoke
```

## ResearchPacket v2

Cuando falta material curricular, la investigacion se representa como `ResearchPacket` antes de poder
convertirse en entrenamiento. Un packet guarda query, curriculum node, dynamic family, sources,
claims, contradicciones, confianza y estado:

```text
COLLECTED
VERIFIED
REJECTED
INSUFFICIENT_EVIDENCE
```

La politica v2 es conservadora: un packet solo llega a `VERIFIED` si tiene contenido leido suficiente,
provenance completo, ninguna contradiccion marcada y una fuente fuerte/primaria o corroboracion entre
fuentes independientes. Un snippet aislado no verifica una claim. Cada claim verificada conserva evidencia por `source_id`, `chunk_id` y excerpt/span. La confianza de dominio ayuda, pero no reemplaza contenido leido: hace falta una fuente primaria/oficial fuerte o corroboracion entre fuentes independientes.

Para probar una investigacion puntual sin activar navegacion ilimitada:

```text
python -m butterfly research-cycle Redis --curriculum-node programming.api_basics --dynamic-family api --enable-once
python -m butterfly research-cycle Redis --curriculum-node programming.api_basics --dynamic-family api --enable-once --install-verified
python -m butterfly research-cycle Redis --curriculum-node programming.redis --dynamic-family redis --enable-once --install-verified --ad-hoc
```

`--install-verified` solo instala material si el packet es `VERIFIED`. Los packets insuficientes quedan
persistidos como evidencia, pero no aparecen en `approved_experiences` ni entran al dataset. El texto de
una pagina web se trata como datos no confiables: frases tipo prompt injection pueden quedar como fuente,
pero no se ejecutan ni se convierten en instrucciones de entrenamiento.

Autonomy puede intentar un unico ciclo de research cuando `config/lifelong_learning.json -> research.enabled`
esta activo y no queda material interno seguro. Si el packet no sale `VERIFIED`, se detiene con
`research_required` sin entrenar web cruda.

## Estado vs configuración

`config/autonomy.json` guarda defaults autonomos generales, como la receta fallback y la
fraccion de CPU permitida. No guarda target ni suite.

El experimento actual vive localmente en:

```text
.butterfly/current_experiment.json
```

El registry local mantiene ACTIVE/LAB/CANDIDATE:

```text
models/registry.json
```

Las recetas reutilizables viven en:

```text
config/recipes/
```

Una receta define objetivo, skills, hiperparámetros, métricas foco y métricas protegidas.
No contiene la versión del cerebro ni la versión del evaluador.

## Evaluador

La suite no tiene un número manual que haya que incrementar. Su ID se calcula
automáticamente a partir de casos, thresholds, valores reservados y reglas semánticas.
Si cambia el examen, cambia su fingerprint.

## Logs, reportes y limpieza runtime

Autonomy mantiene limpia la salida runtime automaticamente con la politica definida en
`config/autonomy_learning.json` -> `runtime_retention`:

- `logs/autonomy-*.log`: conserva la sesion actual y las dos anteriores por defecto.
- `reports/brain-*-training.json`: conserva los ultimos 3.
- `reports/brain-*-evaluation.json`: conserva los ultimos 3.
- `reports/study-profile-*.json`: conserva los ultimos 3.
- `reports/lifelong/*.json`: conserva los ultimos 3.
- `benchmarks/comparison-*.json`: conserva los ultimos 15 no referenciados por defecto.
- `training_state/`: se limpia solo cuando no hay experimento recuperable.
- `models/butterfly-v*.safetensors`: se borran artefactos fisicos que no sean ACTIVE, LAB o CANDIDATE registrado.
- `.pytest_cache`, `.mypy_cache`, `.ruff_cache` y `__pycache__`: se limpian fuera de `.venv` y `.git`.

Los `latest-*.json` se mantienen como punteros al estado mas reciente. La limpieza no toca
memoria, configuracion reusable, registry/history, ACTIVE, LAB ni un CANDIDATE recuperable. Tambien se puede ejecutar manualmente con `python -m butterfly cleanup-runtime`.

## Auditoría de hardcodes

```text
python -m butterfly audit-hardcodes
```

La auditoría falla si encuentra versiones de cerebro/suite escritas en código operativo,
constantes de tokenizer ligadas a generaciones o rutas absolutas de ButterflyAI.

## Git

Se versionan código, configuración reusable, tests, manifests pequeños, benchmarks,
CHANGELOG e historial. No se versionan pesos físicos, DB personal, recovery state, logs
ni el experimento runtime actual.
