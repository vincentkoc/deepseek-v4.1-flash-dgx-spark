![Une main tient un océan de poche où nagent deux baleines bleues sous les reflets du soleil](../pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

Déployez DeepSeek sur deux Spark de 128 GB reliés par un seul câble ConnectX, avec un point d’accès unique compatible avec l’API d’OpenAI.

[![Python 3.11+](../badges/python.svg)](../setup.md#before-the-first-run) [![Licence : Apache 2.0](../badges/license.svg)](../../LICENSE) [![Soutenir le projet sur GitHub](../badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · **Français** · [Deutsch](README.de.md) · [Русский](README.ru.md)

TensorFold répartit le modèle entre les deux GPU. Chaque Spark lit sa moitié des tables Engram sur son propre disque NVMe. Le texte et les appels d’outils se partagent deux emplacements de 131,072 tokens chacun. La vision et l’enregistrement des sessions sont désactivés.

Cette version de la [recette de Mia pour deux Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md) utilise une seule liaison RoCE, le checkpoint **2.92 bpw EXL3**, le routage complet des experts et DSpark.

## Démarrage rapide

- [Configurez les deux Spark et la liaison directe](../setup.md). Utilisez comme contrôleur un Mac ou une machine Linux avec Python 3.11+ et des clés SSH pour les deux Spark.
- Pour la première compilation, prévoyez **900 GiB d’espace libre sur le nœud principal** et **650 GiB sur le nœud secondaire**.
- Les deux GPU doivent être au repos. Chaque Spark doit disposer d’au moins 110 GiB de mémoire disponible.

À la racine du dépôt sur le contrôleur, copiez le fichier d’exemple une seule fois :

```sh
cp scripts/local.example.toml local.toml
```

Dans `local.toml`, indiquez les alias SSH respectifs dans `leader` et `follower`. Chaque alias doit correspondre au nom d’hôte court du Spark concerné. Vérifiez les deux machines avant de télécharger les poids :

```sh
./prepare.sh --check
```

Une fois la vérification réussie, préparez les deux machines et démarrez le serveur. Le nœud principal télécharge les poids, compile le moteur et transmet le modèle par le câble.

```sh
./prepare.sh
./start.sh
```

Sur nos deux Spark, le premier chargement a pris environ 9½ minutes. Le contrôleur démarre d’abord le nœud secondaire et vérifie RoCE sur les deux processus distribués (rangs). Pour ouvrir les tables Engram, il demande au modèle de calculer 17 + 25. Il vérifie ensuite que les deux processus lisent les données localement.

Attendez que le message `Ready. The leader serves http://127.0.0.1:8888/v1` s’affiche. Après un arrêt du service ou un redémarrage du système, exécutez uniquement `./start.sh` depuis la même copie de travail du dépôt.

Pour les requêtes longues, utilisez `./prepare.sh --prefill-4k` lors de la préparation. Avec le [préremplissage par blocs de 4K](../tuning.md#long-prompts), le délai médian avant l’affichage du premier texte a diminué de **12,64 %** pour une entrée de 32K jetons.

## Envoyer une requête

Exécutez la commande suivante sur le nœud principal ou [redirigez le port](../setup.md#remote-clients) et exécutez-la sur le contrôleur :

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

Vous trouverez la fonction Python dans `choices[0].message.content`.

## Commandes courantes

| Commande | Fonction |
| --- | --- |
| `./start.sh status` | Vérifie les deux processus et l’API du nœud principal. |
| `./start.sh bench` | Teste une recherche dans un contexte de 32K tokens lorsque les deux Spark sont au repos. Indique si la réponse est correcte, le délai avant le premier fragment de texte, le débit de traitement de l’entrée (prefill) et la durée totale. |
| `./stop.sh` | Arrête le service sur les deux Spark au repos, en commençant par le nœud principal. |
| `./start.sh` | Relance le service après un arrêt ou un redémarrage du système. |
| `./start.sh restart` | Relance les deux processus sans redémarrer les machines. |

## Performances mesurées

Avec le [préremplissage par lots de 4K](../../README.md#measured-performance), le délai médian avant le premier texte pour une entrée de 32K est passé de 12,962 s à **11,324 s**. Sur une seule liaison à 200 Gb/s, nous avons mesuré en six essais par configuration un débit médian de **55,1 tokens/s** avec un client et de **85,8 tokens/s au total** avec deux clients pour la génération de texte en 4K.

Lors d’un test distinct, le modèle a retrouvé le bon code de 12 caractères dans une entrée de 122 923 tokens.

Pour ces essais sur le matériel, nous avons utilisé le lanceur propre à notre installation. Les scripts portables utilisent les mêmes données d’entrée pour le modèle et le moteur, avec la version standard d’OpenSSH. Nous avons testé le contrôleur portable séparément.

[Résultats et limites](../results.md) · [Dépannage](../setup.md#troubleshooting) · [Code en amont et réglages](../tuning.md)

## Crédits

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) fournit la configuration,
le [paquet EXL3](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
et les correctifs. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
fournit Engram. L’environnement d’exécution associe [TensorFold](https://github.com/ashhart/TensorFold),
[les travaux de jayleaton sur Spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)
et [NVIDIA NCCL](https://github.com/NVIDIA/nccl). Voir [NOTICE](../../NOTICE) et [LICENSE](../../LICENSE).
