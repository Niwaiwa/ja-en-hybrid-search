# ja-en-hybrid-search

日本語と英語が混ざる社内検索を、OpenSearch の BM25・k-NN・組み込み RRF・Python 側の再ランキングで通す実験リポジトリです。採用担当者と検索・RAG・エージェントを見るエンジニアが、設計判断と再現手順をコードから追えることを目的にしています。

## English summary

Local hybrid retrieval for Japanese and English. OpenSearch 3.5.0 analyzes Japanese with the official Sudachi plugin and English with the built-in `english` analyzer. Dense retrieval is a pluggable embedding (`BAAI/bge-m3` or gated `google/embeddinggemma-300m`, plus a hashing embedder so CI never downloads weights). Lexical and vector hits are fused by OpenSearch's `score-ranker-processor` (`technique: rrf`). `BAAI/bge-reranker-v2-m3` reranks the top 50 fused hits in Python. The harness scores BM25, vector, hybrid, and hybrid+rerank with nDCG@10, Recall@10, Recall@100, and latency on a committed sample, on [JQaRA](https://huggingface.co/datasets/hotchpotch/JQaRA), and on a MIRACL `ja`/`en` subsample. Quality numbers below are blank until they are measured. The sample run, when filled in, is a pipeline smoke test and is labeled as such.

## 背景

社内の検索は、マニュアル、チケット、仕様、ログの説明文が日本語と英語で混ざる。語の一致だけでは「再ランキングは何件にかけるか」のような言い換えを拾えず、ベクトルだけでは製品名やエラーコードの完全一致を落としやすい。実運用で欲しいのは、語彙検索と密ベクトルを同じインデックスで融合し、その上位だけを交差エンコーダで並べ替える二段構成である。

このリポジトリは、知っている検索の技術を個人の実験として形にしたものである。OpenSearch を選んだのは、クエリ DSL とクラスタの考え方が Elasticsearch 系と揃っていて、ライセンスが Apache-2.0 であり、k-NN と検索パイプラインが本体に入っているからである。

生成はしない。検索結果の並びまでを対象にし、RAG に渡す前段として読めるようにしてある。

## アーキテクチャ

クエリの文字種で日本語か英語かを決め、その言語の BM25 フィールドと、言語をまたぐ 1 本の k-NN フィールドを OpenSearch の `hybrid` クエリに載せる。融合はクライアントでは計算しない。検索パイプラインの RRF が順位を足す。返ってきた上位 50 件だけを Python の再ランカーが並べ替え、評価と API は先頭 10 件を返す。Recall@100 を測るため、融合の深さ自体は 100 件取っている。

```mermaid
flowchart LR
  subgraph client [Python]
    Q[Query]
    D[Script language detect]
    E[Embedder]
    RR[Reranker top 50]
  end
  subgraph os [OpenSearch 3.5.0]
    JA[BM25 text_ja Sudachi]
    EN[BM25 text_en english]
    KNN[k-NN HNSW Lucene]
    RRF[score-ranker-processor rrf]
  end
  Q --> D
  D -->|ja| JA
  D -->|en| EN
  Q --> E --> KNN
  JA --> RRF
  EN --> RRF
  KNN --> RRF
  RRF --> RR
  RR --> OUT[Top 10 plus metrics]
```

一インデックスに言語別フィールドを置く。`hybrid` クエリと `score-ranker-processor` は単一インデックスの中でしか動かない。言語別にインデックスを割ると、融合をクライアントに書くことになる。それはこのリポジトリが避ける点である。ベクトルは多言語モデルの共通空間なのでフィールドは 1 本にする。英語クエリが日本語文書を語彙では拾わなくても、ベクトル側では拾える、という分担になる。

| フィールド | 役割 |
| --- | --- |
| `text_ja` | Sudachi。C 単位のトークナイザに `sudachi_split` の `search` を足し、原形・正規化・品詞除去・日本語ストップ・lowercase |
| `text_en` | 組み込み `english`。standard tokenizer、lowercase、ストップワード、Porter stem |
| `embedding` | `knn_vector`。Lucene HNSW、`cosinesimil`。次元はモデル設定と一致させる |
| `title`, `text`, `lang` | 表示と再ランキング用。BM25 の対象にはしない。タイトルは解析フィールドへ連結して入れる |

`_source` からは `embedding` と解析用フィールド `text_ja` / `text_en` を外し、検索応答を小さくしている。除外した値は `_source` に残らないので、`_reindex` や部分更新では元のベクトルと解析用テキストを復元できない。表示用の `title` と `text` は残る。インデックスを作り直すときは、元データから埋め込みと解析フィールドを計算し直す。シャード数の既定は 1。BM25 の文書頻度と k-NN の `k` はシャード単位で効くため、シャードを増やすと RRF の順位が変わる。手元の再現では 1 シャードに固定する。

## 技術選定

### OpenSearch

RRF は 2.19 で入った `score-ranker-processor` を使う。スコアを min-max 正規化して平均する `normalization-processor`（2.10 以降）は、BM25 とコサインの分布を測ってからでないと重みが安定しない。RRF は順位だけを使うので、最初の融合として扱いやすい。重みは既定の等重みのままにする。開発セットで測ってから変えるもので、勘では置かない。

バージョンは **OpenSearch 3.5.0** と **analysis-sudachi 3.6.0** を対で固定する。プラグインの zip はエンジンの版そのものに紐づく。3.6.0 が公式に支える OpenSearch は 3.0 から 3.5 までで、公開物の新しい端が `opensearch-3.5.0-analysis-sudachi-3.6.0.zip` である。パッチ版へ浮動させない。プラグイン内部の Sudachi は 0.8.0。辞書はプラグインに含まれないので、**SudachiDict core 20260428** を `config/sudachi/system_core.dic` に置く。20261015 以降の core 辞書は先頭が `SudachiBinaryDic` になっており、Sudachi 0.8.0 は `invalid dictionary` で拒否する。20260428 は、ヘッダが system dictionary version 2 のままの新しい core である。

k-NN エンジンは Lucene。FAISS の方が大規模では速いが、ネイティブライブラリとメモリの面倒が増える。ラップトップと CI では Lucene HNSW を既定にする。nmslib は使わない。

イメージは `node.store.allow_mmap: false` を書き足す。`vm.max_map_count` が 262144 未満だと OpenSearch は起動を拒否し、手元の VM では 65530 のままであることが多い。mmap を切ると I/O は遅くなる。本番では `sudo sysctl -w vm.max_map_count=262144` を入れて mmap を戻す。セキュリティプラグインはローカル検証では切る。認証付きクラスタへそのまま持っていかない。

Dashboards は Compose の `dashboards` プロファイルに隔離してある。検索の動作確認には要らない。

### Sudachi

Kuromoji は OpenSearch に同梱されていて導入は楽だが、分割単位が一段である。Sudachi は A（短単位）、B（中単位）、C（長単位）を持ち、`sudachi_split` の `search` は C の複合語を残したまま A の部分トークンを同じ位置に足す。`関西国際空港` のような複合語を、長い一致と短い一致の両方で拾える。辞書を差し替えれば新語へ追随できる。解析はインデックスの中で行い、取り込み側で別トークナイザを回さない。

### RRF のあとで再ランキングする理由

交差エンコーダはクエリと文書の組を毎回見るので、10 万件にはかけられない。融合で 100 件まで絞り、その先頭 50 件だけを `bge-reranker-v2-m3` に渡す。51 件目以降は融合順位のまま残す。Recall@100 は再ランキングでは増えない。nDCG@10 だけが並び替えの効果を見る。

融合そのものは次のパイプラインに閉じる。実装は `src/hybrid_search/resources/rrf_pipeline.json` で、インストール時に `search.rank_constant` だけを上書きする。

```json
{
  "description": "Fuse one BM25 clause and one k-NN clause with reciprocal rank fusion. search.rank_constant overwrites combination.rank_constant when the pipeline is installed.",
  "phase_results_processors": [
    {
      "score-ranker-processor": {
        "combination": {
          "technique": "rrf",
          "rank_constant": 60
        }
      }
    }
  ]
}
```

検索リクエストは `hybrid.pagination_depth` を `retrieval_depth`（既定 100）にする。`size` だけを 10 にすると、融合の前に各節が 10 件へ切られ、両方に出た文書が順位に残らない。OpenSearch のドキュメントが示している落とし穴なので、ページサイズと融合深さを分けてある。

クライアント側の RRF 実装は置いていない。テストは、ハイブリッドのリクエストボディに `rank_constant` が無く、パイプライン名だけが渡ることを確認する。

## 埋め込みモデル

どちらも Sentence Transformers 経由で差し替える。インデックスの次元がモデルと違うときは作り直す（`index --recreate`）。比較の各モデルは別インデックスになる。

| | BGE-M3 | EmbeddingGemma |
| --- | --- | --- |
| Hugging Face ID | `BAAI/bge-m3` | `google/embeddinggemma-300m` |
| 次元 | 1024 固定 | 768。Matryoshka で 512 / 256 / 128 に切って再正規化できる |
| 入力長 | 8192 トークン。この設定の `max_length` はラップトップ向けに 512 | 2048 トークン。同じく既定 512 |
| クエリプロンプト | 検索では付けない（BGE-M3 の指定） | `task: search result \| query: ` を付ける |
| 文書プロンプト | `title` と本文を改行で連結 | `title: {title or none} \| text: ` |
| 重み | 公開。gated ではない | **gated**。モデルカードで Gemma の利用条件に同意し、`HF_TOKEN` か `hf auth login` が要る |
| ライセンス | MIT | Gemma。Hugging Face の `license` は `gemma`。Apache-2.0 ではない |
| dtype | ライブラリ既定 | **float16 は不可**。float32 か bfloat16。このコードは dtype を float16 に落とさない |
| 向き | 多言語の密ベクトルとして強い。モデルは大きい | 約 300M でオンデバイス向け。8GB GPU や CPU ではこちらが軽い |

`config/sample.yaml` と `config/quick.yaml` の embedder は `hashing` である。トークンを符号付きにハッシュして L2 正規化するだけで、意味検索ではない。CI とサンプル経路が重みを落とさないための実装である。この経路の数値を BGE や Gemma の品質として読まない。

再ランカーは `BAAI/bge-reranker-v2-m3`（Apache-2.0、公開、多言語の交差エンコーダ）。スコアは CrossEncoder の出力（既定は sigmoid 後、0〜1）で、RRF のスコアと桁を比較しない。サンプル設定の `overlap` はクエリ語の重なりで並べ替える代替品で、交差エンコーダの品質ではない。

デバイスは `auto` にすると CUDA が見えれば CUDA、なければ CPU。8GB GPU を想定し、見えない環境では CPU のまま動く。

## データセット

| データ | ID | このリポジトリでの使い方 | ライセンス |
| --- | --- | --- | --- |
| 同梱サンプル | `data/sample` | 22 文書、10 クエリ。インデックスと評価の疎通 | このリポジトリの MIT。文章はこのリポジトリのために書いたもので、Wikipedia からのコピーではない |
| JQaRA | `hotchpotch/JQaRA` | `dev` / `test` / `unused` の parquet。質問は JAQKET、パッセージは日本語 Wikipedia の約 400 字チャンク | 質問と回答は CC-BY-SA-4.0。`title` と `text` は Wikipedia の CC BY-SA 4.0 または GFDL。gated ではない |
| MIRACL topics/qrels | `miracl/miracl` | `dev` のみ。ファイル名は `topics.miracl-v1.0-{ja,en}-dev.tsv` と `qrels.miracl-v1.0-{ja,en}-dev.tsv` | 論文は注釈を Apache-2.0 としている。データセットカードも apache-2.0 |
| MIRACL コーパス | `miracl/miracl-corpus` | `miracl-corpus-v1.0-ja` と `miracl-corpus-v1.0-en` の `docs-*.jsonl.gz` | カードは apache-2.0。中身は Wikipedia 由来なので、本文の利用は CC BY-SA 側の条件も見る |

`datasets` のロードスクリプトは使わない。JQaRA は parquet を直接読む。MIRACL 公式のロードスクリプトはコーパス全文を結合するため、日本語だけで約 700 万パッセージを一度に抱える。こちらは topics と qrels を先に取り、jsonl.gz を走査して必要な文書だけ残す。

評価プロトコルは設定の `protocol` で切り替える。

- `pooled`（既定）: 選んだ質問の候補を合わせたコーパスを普通に検索する。BM25 とベクトルとハイブリッドを比べるのはこちら。
- `candidate_pool`: 質問ごとに、その質問へ付いた候補 ID だけでフィルタする。JQaRA の公開手順（dev は約 50 件、test は約 100 件の再ランキング、指標は nDCG@10）に近い。

どちらも公式の全件検索ではない。JQaRA の候補は複数の埋め込み（その中に `BAAI/bge-m3` がある）で掘ったプールなので、BGE-M3 に有利な偏りがある。MIRACL は関連文書をスキャン中に注入し、`max_docs`（目標 10 万）まで無関係文書で埋める。正解文書を必ずコーパスに入れるこの注入方式は、ランダムに切ったコーパスや公式の全件コーパスより Recall も nDCG も高く出やすい。スキャン上限で関連文書が見つからなかったクエリは母集団から外し、インデックスに無い関連文書は qrels からも外す。Recall はそのサブセットの中の話であり、公式の full-corpus MIRACL とは比較できない。`eval` が印刷する dataset note に、落としたクエリ数と走査件数が入る。

`config/full.yaml` はデータセットあたり最大 10 万文書、クエリは JQaRA 400・MIRACL 各 200。`max_scan_passages: null` は、選んだ関連文書が見つかるまでシャードを読む。初回は言語コーパスのダウンロードが走る（日本語で約 1GB 強、英語はそれより大きい）。`config/quick.yaml` は 20〜30 クエリ、最大 2000 文書、MIRACL の走査は 5 万パッセージで止める。クエリが 0 件になったら `max_scan_passages` を上げる。

## ディレクトリ

```text
config/                  sample.yaml, quick.yaml, full.yaml
data/sample/             同梱の文書、クエリ、qrels
docker/opensearch/       Sudachi 入りイメージ
src/hybrid_search/
  embeddings/            hashing と Sentence Transformers
  ingest/                sample, JQaRA, MIRACL
  index/                 マッピング、投入、クライアント
  search/                hybrid ボディと RRF パイプライン
  rerank/                overlap と bge-reranker-v2-m3
  eval/                  nDCG, Recall, レイテンシ
  resources/rrf_pipeline.json
locust/locustfile.py     段階的な負荷
tests/                   モデルを落とさない単体テスト
```

## 動作環境

- Docker と Docker Compose v2
- Python 3.11 以上（開発時は 3.12）
- サンプル: ヒープ 1GB の OpenSearch と CPU。GPU は不要
- 10 万件と BGE-M3: ヒープ 2GB 以上を推奨。埋め込みは CPU でも動くが遅い。GPU があれば `device: cuda`
- 任意: `vm.max_map_count=262144`

## セットアップとサンプル評価

リポジトリのルートで実行する。Compose はセキュリティプラグインを切った HTTP を `127.0.0.1:9200` だけに出す。Dashboards を有効にしたときは `127.0.0.1:5601` だけである。`opensearch.verify_certs` の既定は `false` で、このローカル HTTP 向けである。HTTPS でサーバ証明書を検証するときは `true` にする。環境変数 `OPENSEARCH_VERIFY_CERTS`（`true` または `false`）があれば YAML より優先する。`false` のあいだクライアントは証明書を検証しない。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

docker compose up --build --wait
make index CONFIG=config/sample.yaml
make eval CONFIG=config/sample.yaml
make analyze CONFIG=config/sample.yaml
```

`make index` はインデックスを作り直し、サンプルを hashing で投入する。`make eval` は BM25、vector、hybrid、hybrid_rerank を流し、`results/` に JSON を書く。標準出力の表が測定値である。`make analyze` は `関西国際空港で検索する` を Sudachi にかけてトークンを出す。

Dashboards を足す場合:

```bash
docker compose --profile dashboards up --build --wait
```

ブラウザは `http://localhost:5601`。検索 API の確認には使わない。

ヒープを変える場合:

```bash
OPENSEARCH_JAVA_OPTS="-Xms2g -Xmx2g" docker compose up --build --wait
```

止める:

```bash
docker compose down
```

### クイック設定と本評価

```bash
pip install -e ".[eval]"          # JQaRA の parquet（pyarrow）
make index CONFIG=config/quick.yaml
make eval CONFIG=config/quick.yaml
```

```bash
pip install -e ".[models,eval]"
# EmbeddingGemma を使うときだけ:
# https://huggingface.co/google/embeddinggemma-300m で Gemma の条件に同意し、
# hf auth login または HF_TOKEN を設定する。BGE-M3 に同意は要らない。
OPENSEARCH_JAVA_OPTS="-Xms2g -Xmx2g" docker compose up --build --wait
make index CONFIG=config/full.yaml
make eval CONFIG=config/full.yaml
```

`full.yaml` は BGE-M3 と EmbeddingGemma の両方を投入する。次元が違うのでインデックスは分かれる。BM25 は最初の embedder のインデックスで 1 回だけ測る。語彙フィールドはモデルに依存しない。

1 件を見る:

```bash
python -m hybrid_search search \
  --config config/sample.yaml \
  --query "Sudachi の分割モード" \
  --mode hybrid_rerank
```

## 検索 API と負荷

```bash
pip install -e ".[api,load]"
python -m hybrid_search serve --config config/sample.yaml --port 8000
```

既定の待ち受けは `127.0.0.1:8000` である。`GET /health` と `POST /search`。ボディは `{"query": "...", "mode": "hybrid", "lang": "auto", "size": 10}`。`mode` は `bm25`、`vector`、`hybrid`、`hybrid_rerank`。

別ターミナルで Locust。ユーザ数は 5 → 15 → 30 と 120 秒で上がり、失敗率とレイテンシのパーセンタイルは Locust が集計する。

```bash
locust -f locust/locustfile.py --headless --host http://localhost:8000
```

`LoadTestShape` を使っているので `-u` と `-r` は効かない。

## 評価結果

品質比較は未計測である。測っていないセルに数値を置かない。実行後の JSON から、データセット note と一緒に転記する。

| dataset | embedder | method | nDCG@10 | R@10 | R@100 | p50 ms | p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| jqara-dev pooled ≤100k | bge-m3 | bm25 | — | — | — | — | — |
| jqara-dev pooled ≤100k | bge-m3 | vector | — | — | — | — | — |
| jqara-dev pooled ≤100k | bge-m3 | hybrid | — | — | — | — | — |
| jqara-dev pooled ≤100k | bge-m3 | hybrid_rerank | — | — | — | — | — |
| jqara-dev pooled ≤100k | embeddinggemma | vector | — | — | — | — | — |
| jqara-dev pooled ≤100k | embeddinggemma | hybrid | — | — | — | — | — |
| jqara-dev pooled ≤100k | embeddinggemma | hybrid_rerank | — | — | — | — | — |
| miracl-ja subsample ≤100k | bge-m3 | bm25 | — | — | — | — | — |
| miracl-ja subsample ≤100k | bge-m3 | vector | — | — | — | — | — |
| miracl-ja subsample ≤100k | bge-m3 | hybrid | — | — | — | — | — |
| miracl-ja subsample ≤100k | bge-m3 | hybrid_rerank | — | — | — | — | — |
| miracl-ja subsample ≤100k | embeddinggemma | vector | — | — | — | — | — |
| miracl-ja subsample ≤100k | embeddinggemma | hybrid | — | — | — | — | — |
| miracl-ja subsample ≤100k | embeddinggemma | hybrid_rerank | — | — | — | — | — |
| miracl-en subsample ≤100k | bge-m3 | bm25 | — | — | — | — | — |
| miracl-en subsample ≤100k | bge-m3 | vector | — | — | — | — | — |
| miracl-en subsample ≤100k | bge-m3 | hybrid | — | — | — | — | — |
| miracl-en subsample ≤100k | bge-m3 | hybrid_rerank | — | — | — | — | — |
| miracl-en subsample ≤100k | embeddinggemma | vector | — | — | — | — | — |
| miracl-en subsample ≤100k | embeddinggemma | hybrid | — | — | — | — | — |
| miracl-en subsample ≤100k | embeddinggemma | hybrid_rerank | — | — | — | — | — |

`—` は未計測。BM25 はモデルに依らないので、データセットごとに 1 行だけ置く。JQaRA の候補生成が BGE-M3 を含んでいること、MIRACL が関連文書を注入したサブセットであることを、数値の横に残す。

### サンプル経路の実測

2026-12-01T16:30:16Z に、この環境（Linux、Docker 上の OpenSearch 3.5.0、analysis-sudachi 3.6.0、SudachiDict core 20260428、シャード 1、ヒープ 1GB、`allow_mmap: false`、Python 3.12、GPU なし）で `make eval CONFIG=config/sample.yaml` を実行した。embedder は hashing（64 次元）、再ランカーは overlap。22 文書、10 クエリ。パイプラインの疎通であり、検索品質ではない。JQaRA や MIRACL の数字ではない。

| dataset | embedder | method | nDCG@10 | R@10 | R@100 | mean ms | p50 ms | p95 ms | queries |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sample | lexical | bm25 | 1.0000 | 1.0000 | 1.0000 | 7.5 | 4.8 | 19.8 | 10 |
| sample | hashing | vector | 0.8962 | 1.0000 | 1.0000 | 6.2 | 4.5 | 14.1 | 10 |
| sample | hashing | hybrid | 0.9877 | 1.0000 | 1.0000 | 9.3 | 6.6 | 22.5 | 10 |
| sample | hashing | hybrid_rerank | 0.9877 | 1.0000 | 1.0000 | 6.2 | 6.2 | 7.1 | 10 |

読み方。取得深さが 100 で文書が 22 件なので、Recall@100 はインデックスに入っていれば 1 になる。この 10 クエリでは Recall@10 も全手法で 1.0000 だった。関連文書が先頭 10 件に残った、という以上の意味はない。差が出たのは nDCG@10 で、BM25 が 1.0000、hashing のベクトルが 0.8962、RRF が 0.9877。overlap による再ランキングは、このサンプルでは hybrid の nDCG を変えなかった。レイテンシは各クエリのクライアント計測（ベクトル化を含む）で、手法ごとの先頭クエリが遅い。10 件の p95 は安定した性能値ではない。

同じ実行で `_analyze` に `関西国際空港で検索する` を渡すと、トークンは `関西国際空港`、`関西`、`国際`、`空港`、`検索`、`為る` だった。C 単位を残したまま A 単位が足され、`する` が終止形になっている。英語アナライザは `running shoes` を `shoe` を含む列に倒す（統合テストで確認）。BM25 の `Sudachi の分割モード` は `ja-sudachi-modes` が先頭だった。同じインデックスへの `POST /search`（`mode=hybrid`、クエリ `pagination depth for hybrid fusion`）は `en-depth` を先頭に返した。

## 開発と CI

```bash
pip install -e ".[dev]"
make lint
make test
```

`make test` は `pytest -m "not integration"`。OpenSearch へ繋ぐテストは `OPENSEARCH_URL=http://127.0.0.1:9200 pytest -m integration`。GitHub Actions は ruff と単体テストに加え、イメージをビルドして OpenSearch を起動し、Sudachi・RRF パイプライン・k-NN マッピングを統合テストで確認する。モデルの重みは CI でも落とさない。

単体テストが守っていること:

- nDCG と Recall の定義
- パイプライン JSON が `score-ranker-processor` / `technique: rrf` であること
- hybrid ボディが融合深さと `pagination_depth` を持ち、RRF 定数をクライアントに持たないこと
- 日本語アナライザが Sudachi の search 分割、英語が `english`、ベクトルが Lucene であること
- JQaRA の質問を `max_docs` の途中で割らないこと
- MIRACL のサブセットが、スキャンで見つからなかったクエリを落とすこと
- BGE-M3 は 1024 次元、EmbeddingGemma は 768/512/256/128 と Gemma 用プロンプト、再ランカー ID は `BAAI/bge-reranker-v2-m3` であること

## 制限と次の段階

- **100 万文書**。シャードを増やすと BM25 の文書頻度と k-NN の `k`（シャードごと）が変わる。RRF の実験は本番と同じシャード数でやり直す。ヒープ、HNSW の `ef_construction`、バルクサイズ、埋め込みのバッチを別々に見る。1 シャードの 10 万件の数字を 100 万件へ外挿しない。
- **テナントと ACL**。フィルタは hybrid の各節（`bool.filter` と `knn.filter`）の両方に入れる。インデックスを顧客ごとに割ると、組み込み RRF が使えなくなる。フィルタの付け忘れは情報漏えいに直結するので、検索サービスの入口でテナント ID を必須にする。
- **RAG**。このリポジトリはランキングで終わる。次は上位 10 件を根拠として生成し、引用の有無と、検索の nDCG が答えの正しさにどこまで効くかを分ける。生成モデルは検索の比較表に混ぜない。
- 言語判定は文字種だけである。英語文に漢字が 1 文字あると日本語フィールドへ寄る。
- 類義語辞書（SudachiDict の `synonyms.txt`）はまだフィルタに繋いでいない。
- 再ランキングは OpenSearch の外で動く。50 件の本文がアプリへ戻ってからスコアが付く。
- ローカル Compose は認証なし、レプリカ 0、mmap オフである。
- EmbeddingGemma は利用条件への同意が必要で、同意していない環境では `full.yaml` のそのモデルだけ落ちる。BGE-M3 は公開されている。

## ライセンス

このリポジトリのコードは MIT（`LICENSE`、Copyright 2026 Niwaiwa）。モデルとデータのライセンスは上記の表に従い、この MIT には含まれない。EmbeddingGemma は Gemma の利用条件、JQaRA と Wikipedia 由来の本文は CC BY-SA 4.0（Wikipedia 本文は GFDL とのデュアルライセンスの場合がある）、BGE-M3 は MIT、`bge-reranker-v2-m3` は Apache-2.0、OpenSearch は Apache-2.0 である。analysis-sudachi 3.6.0 は Apache-2.0。SudachiDict core 20260428 の配布物は Apache-2.0（Works Applications）で、同梱の `LEGAL` にある通り語彙の一部は UniDic（UniDic Consortium）と NEologd（はてなキーワード、日本郵便の郵便番号データなどを含む）に由来する。
