![Eine Hand hält einen Ozean im Taschenformat mit zwei Blauwalen im gefleckten Sonnenlicht](../pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

Stelle DeepSeek auf zwei Sparks mit je 128 GB über einen einzigen OpenAI-kompatiblen Endpunkt bereit. Ein einziges ConnectX-Kabel verbindet die beiden Geräte.

[![Python 3.11+](../badges/python.svg)](../setup.md#before-the-first-run) [![Lizenz: Apache 2.0](../badges/license.svg)](../../LICENSE) [![Auf GitHub unterstützen](../badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · **Deutsch** · [Русский](README.ru.md)

TensorFold verteilt das Modell auf beide GPUs. Jeder Spark liest seine Hälfte der Engram-Tabellen vom eigenen NVMe-Laufwerk. Text und Werkzeugaufrufe teilen sich zwei Slots mit jeweils 131,072 Tokens. Bildverarbeitung und das Speichern von Sitzungen sind deaktiviert.

Diese Variante von [Mias Anleitung für zwei Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md) nutzt eine einzelne RoCE-Verbindung, den Checkpoint **2.92 bpw EXL3**, vollständiges Experten-Routing und DSpark.

## Schnellstart

- [Richte die Sparks und die Direktverbindung ein](../setup.md). Verwende als Steuerrechner einen Mac oder einen Linux-Rechner mit Python 3.11+ und SSH-Schlüsseln für beide Sparks.
- Halte für den ersten Build **900 GiB auf dem Leader** und **650 GiB auf dem Follower** frei.
- Beide GPUs müssen im Leerlauf sein. Jeder Spark benötigt mindestens 110 GiB verfügbaren Arbeitsspeicher.

Kopiere die Beispieldatei einmalig im Stammverzeichnis des Repositorys auf dem Steuerrechner:

```sh
cp scripts/local.example.toml local.toml
```

Trage in `local.toml` unter `leader` und `follower` die jeweiligen SSH-Aliase ein. Jeder Alias muss mit dem kurzen Hostnamen des jeweiligen Spark übereinstimmen. Prüfe beide Sparks, bevor du die Modellgewichte herunterlädst:

```sh
./prepare.sh --check
```

Wenn die Prüfung erfolgreich war, bereite beide Sparks vor und starte den Server. Der Leader lädt die Gewichte herunter, kompiliert die Engine und überträgt das Modell über das Kabel.

```sh
./prepare.sh
./start.sh
```

Auf unseren beiden Sparks dauerte das erste Laden etwa 9½ Minuten. Der Steuerrechner startet zuerst den Follower und prüft RoCE auf beiden Ranks. Um die Engram-Tabellen zu öffnen, lässt er das Modell 17 + 25 berechnen. Anschließend prüft er, ob beide Ranks die Daten lokal lesen.

Warte, bis `Ready. The leader serves http://127.0.0.1:8888/v1` erscheint. Führe nach einem Stopp des Dienstes oder einem Systemneustart nur `./start.sh` aus demselben Checkout aus.

Bei langen Eingaben kannst du für die Vorbereitung `./prepare.sh --prefill-4k` verwenden. Mit [4K-Prefill](../tuning.md#long-prompts) sank die mediane Wartezeit bis zum ersten Text bei 32K Tokens um **12,64 %**.

## Eine Anfrage senden

Führe den folgenden Befehl auf dem Leader aus oder [leite den Port weiter](../setup.md#remote-clients) und führe den Befehl auf dem Steuerrechner aus:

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

Die Python-Funktion findest du in `choices[0].message.content`.

## Befehle für den täglichen Gebrauch

| Befehl | Funktion |
| --- | --- |
| `./start.sh status` | Prüft beide Ranks und die API des Leaders. |
| `./start.sh bench` | Testet eine Suche in einem Kontext von 32K Tokens, wenn beide Sparks im Leerlauf sind. Gibt an, ob die Antwort stimmt, und zeigt die Zeit bis zum ersten Textfragment, den Prefill-Durchsatz und die Gesamtdauer an. |
| `./stop.sh` | Stoppt den Dienst auf beiden Sparks im Leerlauf, zuerst auf dem Leader. |
| `./start.sh` | Startet den Dienst nach einem Stopp oder Systemneustart erneut. |
| `./start.sh restart` | Startet beide Ranks neu, ohne einen der beiden Rechner neu zu starten. |

## Gemessene Leistung

Mit [4K-Prefill](../../README.md#measured-performance) kam der erste Text bei 32K Eingabetokens im Median nach **11,324 s** statt nach 12,962 s mit 2K. In je sechs Messrunden auf einer einzelnen 200-Gb/s-Verbindung erreichten wir bei der Textgenerierung mit 4K **55,1 Tokens/s** für einen Client und **insgesamt 85,8 Tokens/s** für zwei Clients.

In einem separaten Test fand das Modell den richtigen Code aus 12 Zeichen in einer Eingabe mit 122.923 Tokens.

Für diese Tests auf der Hardware haben wir das Startprogramm unserer lokalen Installation verwendet. Die portablen Skripte verwenden dieselben Eingaben für Modell und Engine und die Standardversion von OpenSSH. Die portable Steuerungssoftware haben wir separat getestet.

[Ergebnisse und Grenzen](../results.md) · [Fehlerbehebung](../setup.md#troubleshooting) · [Upstream-Code und Optimierung](../tuning.md)

## Mitwirkende

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) stellt die Konfiguration,
das [EXL3-Paket](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
und die Patches bereit. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
stellt Engram bereit. Die Laufzeitumgebung kombiniert [TensorFold](https://github.com/ashhart/TensorFold),
[jayleatons Arbeit für Spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
und [NVIDIA NCCL](https://github.com/NVIDIA/nccl). Siehe [NOTICE](../../NOTICE) und [LICENSE](../../LICENSE).
