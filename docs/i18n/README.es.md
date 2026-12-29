![Una mano sostiene un océano de bolsillo con dos ballenas azules entre reflejos de luz solar](../pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

Sirve DeepSeek desde dos equipos Spark de 128 GB conectados por un solo cable ConnectX, con un único punto de acceso compatible con la API de OpenAI.

[![Python 3.11+](../badges/python.svg)](../setup.md#before-the-first-run) [![Licencia: Apache 2.0](../badges/license.svg)](../../LICENSE) [![Patrocinar en GitHub](../badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español** · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

TensorFold reparte el modelo entre las dos GPU. Cada Spark lee su mitad de las tablas de Engram desde su propia unidad NVMe. El texto y las llamadas a herramientas comparten dos espacios de 131,072 tokens cada uno. La visión y el guardado de sesiones están desactivados.

Esta versión de la [receta de Mia para dos equipos Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md) usa un solo enlace RoCE, el checkpoint **2.92 bpw EXL3**, el enrutamiento completo de expertos y DSpark.

## Inicio rápido

- [Configura los dos equipos Spark y el enlace directo](../setup.md). Usa como controlador un Mac o un equipo Linux con Python 3.11+ y claves SSH para ambos equipos Spark.
- Para la primera compilación, deja **900 GiB libres en el nodo principal** y **650 GiB en el secundario**.
- Ambas GPU deben estar inactivas. Cada Spark necesita al menos 110 GiB de memoria disponible.

Desde la raíz del repositorio en el controlador, copia el archivo de ejemplo una sola vez:

```sh
cp scripts/local.example.toml local.toml
```

En `local.toml`, asigna a `leader` y `follower` sus respectivos alias SSH. Cada alias debe coincidir con el nombre de host corto del Spark correspondiente. Comprueba los dos equipos antes de descargar los pesos:

```sh
./prepare.sh --check
```

Si la comprobación es satisfactoria, prepara los dos equipos e inicia el servidor. El nodo principal descarga los pesos, compila el motor y envía el modelo por el cable.

```sh
./prepare.sh
./start.sh
```

En nuestros dos equipos, la primera carga tardó unos 9½ minutos. El controlador inicia primero el nodo secundario y comprueba RoCE en ambos procesos distribuidos (ranks). Para abrir las tablas de Engram, le pide al modelo que calcule 17 + 25. Después comprueba que ambos procesos lean los datos localmente.

Espera a que aparezca `Ready. The leader serves http://127.0.0.1:8888/v1`. Tras detener el servicio o reiniciar los equipos, ejecuta únicamente `./start.sh` desde la misma copia del repositorio.

Para entradas largas, ejecuta `./prepare.sh --prefill-4k` en el paso de preparación. Con [bloques de 4K](../tuning.md#long-prompts), la mediana del tiempo hasta recibir el primer texto bajó un **12,64 %** en entradas de 32K tokens.

## Enviar una solicitud

Ejecuta lo siguiente en el nodo principal o [redirige el puerto](../setup.md#remote-clients) y ejecútalo en el controlador:

```sh
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Write a Python function to reverse a list."}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

Busca la función de Python en `choices[0].message.content`.

## Comandos de uso diario

| Comando | Función |
| --- | --- |
| `./start.sh status` | Comprueba ambos procesos y la API del nodo principal. |
| `./start.sh bench` | Prueba una búsqueda en un contexto de 32K tokens con ambos equipos inactivos. Muestra si la respuesta es correcta, el tiempo hasta el primer fragmento de texto, la velocidad de procesamiento de la entrada (prefill) y el tiempo total. |
| `./stop.sh` | Detiene el servicio en los dos equipos cuando están inactivos, empezando por el nodo principal. |
| `./start.sh` | Vuelve a iniciar el servicio tras una parada o un reinicio del sistema. |
| `./start.sh restart` | Reinicia ambos procesos sin reiniciar ninguno de los equipos. |

## Rendimiento medido

Con [lotes de 4K](../../README.md#measured-performance), la mediana del tiempo hasta el primer texto con entradas de 32K bajó de 12,962 s a **11,324 s**. En seis rondas por configuración con un solo enlace de 200 Gb/s, la generación de prosa con 4K alcanzó **55,1 tokens/s** con un cliente y **85,8 tokens/s en total** con dos.

En una prueba independiente, el modelo encontró el código correcto de 12 caracteres en una entrada de 122 923 tokens.

Para estas pruebas en hardware usamos el lanzador propio de nuestra instalación. Los scripts portátiles usan los mismos datos de entrada para el modelo y el motor, con la versión estándar de OpenSSH. Probamos el controlador portátil por separado.

[Resultados y límites](../results.md) · [Solución de problemas](../setup.md#troubleshooting) · [Código original y ajustes](../tuning.md)

## Créditos

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) aporta la configuración,
el [paquete EXL3](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
y los parches. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
aporta Engram. El entorno de ejecución combina [TensorFold](https://github.com/ashhart/TensorFold),
[el trabajo de jayleaton para Spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
y [NVIDIA NCCL](https://github.com/NVIDIA/nccl). Consulta [NOTICE](../../NOTICE) y [LICENSE](../../LICENSE).
