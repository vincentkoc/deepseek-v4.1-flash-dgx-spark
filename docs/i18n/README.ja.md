![手のひらにのせた小さな海で、まだらに差し込む陽光を浴びる2頭のシロナガスクジラ](../pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

メモリ 128 GB の Spark 2 台を ConnectX ケーブル 1 本で直結し、単一の OpenAI 互換エンドポイントから DeepSeek の推論サービスを提供します。

[![Python 3.11+](../badges/python.svg)](../setup.md#before-the-first-run) [![ライセンス：Apache 2.0](../badges/license.svg)](../../LICENSE) [![GitHub でスポンサーになる](../badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · **日本語** · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

TensorFold がモデルを 2 基の GPU に分割して配置します。各 Spark は、Engram テーブルのうち自分が担当する半分をローカルの NVMe ドライブから読み込みます。テキスト生成とツール呼び出しは 2 つのスロットを共有し、各スロットは 131,072 トークンを扱えます。画像認識とセッションの保存は無効です。

この構成は [Mia の Spark 2 台構成](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md)をベースに、RoCE リンク 1 本、**2.92 bpw EXL3** チェックポイント、フルエキスパートルーティング、DSpark を使用します。

## クイックスタート

- [Spark 2 台と直結リンクを設定します](../setup.md)。コントローラーには Mac または Linux マシンを使い、Python 3.11+ と両方の Spark に接続するための SSH 鍵を用意してください。
- 初回ビルド用に、**リーダーに 900 GiB**、**フォロワーに 650 GiB** のディスク空き容量を確保してください。
- 両方の GPU がアイドル状態で、各 Spark に少なくとも 110 GiB の空きメモリが必要です。

コントローラー上のリポジトリのルートで、初回のみ設定例をコピーします。

```sh
cp scripts/local.example.toml local.toml
```

`local.toml` の `leader` と `follower` に、それぞれの SSH エイリアスを指定します。各エイリアスは、対応する Spark の短いホスト名と一致させてください。重みをダウンロードする前に、2 台の構成を確認します。

```sh
./prepare.sh --check
```

チェックに合格したら、2 台のセットアップを行い、サーバーを起動します。リーダーが重みをダウンロードし、推論エンジンをビルドしてから、直結ケーブル経由でモデルをフォロワーに転送します。

```sh
./prepare.sh
./start.sh
```

私たちの環境では、初回の読み込みに約 9½ 分かかりました。コントローラーは先にフォロワーを起動し、両ランクの RoCE 接続を確認します。次に、Engram テーブルを開くためにモデルに 17 + 25 を計算させ、両ランクでローカルからの読み込みが行われているかを確認します。

`Ready. The leader serves http://127.0.0.1:8888/v1` と表示されるまで待ちます。サービスの停止後やマシンの再起動後は、同じ作業ディレクトリから `./start.sh` を実行するだけです。

長いプロンプトを使う場合は、準備の段階で `./prepare.sh --prefill-4k` を実行します。[4K プリフィル](../tuning.md#long-prompts) によって、32K トークンの入力で最初のテキストが返るまでの時間の中央値が **12.64%** 短縮されました。

## リクエストの送信

次のコマンドはリーダー上で実行するか、[ポート転送を設定](../setup.md#remote-clients)してからコントローラー上で実行してください。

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

`choices[0].message.content` に Python 関数が返っていることを確認します。

## よく使うコマンド

| コマンド | 動作 |
| --- | --- |
| `./start.sh status` | 両ランクとリーダーの API の状態を確認します。 |
| `./start.sh bench` | 2 台ともアイドル状態のときに 32K の検索テストを行い、回答の正誤、最初のテキストが出るまでの時間、プリフィル速度、総所要時間を報告します。 |
| `./stop.sh` | 2 台ともアイドル状態のときに、リーダーから順にサービスを停止します。 |
| `./start.sh` | サービスの停止後やマシンの再起動後に、サービスを再び起動します。 |
| `./start.sh restart` | どちらのホストも再起動せずに両ランクを再起動します。 |

## 性能の実測値

[プリフィルを 2K から 4K に変更](../../README.md#measured-performance)すると、32K トークンの入力で最初のテキストが届くまでの時間の中央値は 12.962 秒から **11.324 秒** に短縮されました。200 Gb/s のリンク 1 本で各条件を 6 回測定したところ、4K での文章生成速度の中央値は、クライアント 1 台で **55.1 トークン/秒**、2 台で **合計 85.8 トークン/秒** でした。

別のテストでは、モデルは 122,923 トークンの入力から正しい 12 文字のコードを見つけました。

これらの実機テストでは、私たちの環境専用のランチャーを使用しました。ポータブル版のスクリプトでは、モデルと推論エンジンへの入力は同じまま、接続に標準の OpenSSH を使います。ポータブル版のコントローラーは別途テストしました。

[測定結果と制約](../results.md) · [トラブルシューティング](../setup.md#troubleshooting) · [上流のコードとチューニング](../tuning.md)

## 謝辞

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) は設定、[EXL3 パッケージ](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)、パッチを、[DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) は Engram を提供しています。ランタイムには [TensorFold](https://github.com/ashhart/TensorFold)、[jayleaton による Spark 向けの開発成果](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)、[NVIDIA NCCL](https://github.com/NVIDIA/nccl) が組み込まれています。[NOTICE](../../NOTICE) と [LICENSE](../../LICENSE) をご覧ください。
