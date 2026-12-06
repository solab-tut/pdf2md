# pdf2md

[English](README.md) | 日本語

**PDFを、手直しできるMarkdownへ。ローカルLLMで、データは外に出さない。**
日本語の論文・資料をVision LLMで変換し、図表の切り出しや数式も含めてブラウザ上で仕上げる。出力はそのままObsidianの保管庫（vault）に入れられる。

![デモ：PDFを選び、Vision LLMで変換し、数式・図・表を確認、表を手動で切り出して、Obsidianにそのまま入れられるZIPをダウンロード](docs/demo_ja.gif)

英語文書でのデモは [docs/demo_en.gif](docs/demo_en.gif) を参照してください。

## pdf2md の特長

- **人が仕上げることを前提にした編集画面**：多くのPDF→Markdown変換ツールは、一度変換して終わりです。pdf2md はプレビュー付きの編集画面をブラウザで提供します。モデルが拾い損ねた図や表は、ページのサムネイルをクリックして切り出せます。保存したZIPを後から読み込み直して、編集を続けることもできます。
- **自前のLLMサーバーで動き、データを外に出さない**：OpenAI互換APIに対応しているので、llama.cpp（`llama-server`）、vLLM、LM Studio、LocalAI などで立てたLLMサーバーをそのまま使えます。機密性の高い論文、社内資料、医療・法務文書なども、学外・社外に出さずに変換できます。[Ollama](https://ollama.com) と Azure OpenAI にも対応していて、変換ごとに切り替えられます。
- **日本語（と英語）の文書向け**：プロンプトは日本語の論文・行政文書に合わせて調整しています。数式は `$...$` / `$$...$$` に統一します。結合セルのある複雑な表は、崩れたMarkdownにする代わりに画像として残せます。
- **出力はそのままObsidianへ**：出力は1文書ごとのフォルダ（`<name>/<name>.md` と `<name>/assets/`）で、画像は相対パスでリンクされます。保管庫に展開するだけで、図・表・数式がそのまま表示されます。
- **コマンド1つで起動**：`docker compose up -d` を実行して、ブラウザで開くだけです。

## 必要なもの

- Docker と Docker Compose
- vision（画像入力）対応のモデルを、次のいずれかで使えること：
  - **OpenAI互換API**：llama.cpp（`llama-server`）、vLLM、LM Studio、LocalAI、OpenAI など
  - [Ollama](https://ollama.com)（ローカルでもリモートでも可）
  - Azure OpenAI

## クイックスタート

```bash
# 1. リポジトリを取得
git clone https://github.com/solab-tut/pdf2md.git
cd pdf2md

# 2. テンプレートから .env を作り、使うLLMサーバーを設定する
#    （OpenAI互換APIなら OPENAI_BASE_URL、Ollama なら OLLAMA_URL、または Azure の設定）
cp .env.example .env

# 3. 起動
docker compose up -d

# 4. ブラウザで開く
open http://localhost:3200
```

すぐに試すなら、デモで使った2ページのサンプル（数式、ベクターのグラフ、結合セル付きの表を含む）を変換してみてください。

- 日本語：[`docs/heat_conduction_notes.pdf`](docs/heat_conduction_notes.pdf)
- 英語：[`docs/heat_conduction_notes_en.pdf`](docs/heat_conduction_notes_en.pdf)（**Lang** を English にする）

## 構成

```
┌─────────────────────────────────────────┐
│  Browser  http://localhost:3200         │
│  ┌───────────────────────────────────┐  │
│  │  Web UI (single-page app)         │  │
│  └──────────────┬────────────────────┘  │
└─────────────────┼───────────────────────┘
                  │ API
┌─────────────────┼───────────────────────┐
│  pdf2md         │            port 3200  │
│  ┌──────────────┴────────────────────┐  │
│  │  Flask backend                    │  │
│  │  - PDF rasterization (PyMuPDF)    │  │
│  │  - LLM provider abstraction       │  │
│  │  - Asset extraction pipeline      │  │
│  └──────────────┬────────────────────┘  │
│                 │                        │
│  ┌──────────────┴────────────────────┐  │
│  ┌──────────────┴────────────────────┐  │
│  │  Providers                        │  │
│  │  ├ openai_compat                  │  │
│  │  ├ ollama                         │  │
│  │  └ azure_openai                   │  │
│  └──────┬────────────────┬─────────┬─┘  │
└─────────┼────────────────┼─────────┼────┘
          │                │         │
 ┌────────┴──────────┐ ┌───┴────┐ ┌──┴───────┐
 │ OpenAI-compatible │ │ Ollama │ │ Azure    │
 │ API (llama.cpp,   │ │        │ │ OpenAI   │
 │ vLLM, LM Studio…) │ │        │ │          │
 └───────────────────┘ └────────┘ └──────────┘
```

### サービス

| コンテナ | ポート | 説明 |
|---|---|---|
| `pdf2md` | 3200 | Web UI と APIサーバー（Flask） |

## 使い方

### 基本の変換

1. `http://localhost:3200` を開く
2. PDFファイルを選ぶ
3. オプションを設定する（下表）
4. **Convert** をクリック
5. 結果を Markdown または Preview で確認する
6. **Download** でZIP（Markdownと画像）を保存する

### 変換オプション

| オプション | 値 | 説明 |
|---|---|---|
| **Lang** | Japanese / English | 文書の言語。OCRとプロンプトのルールが切り替わる |
| **Model** | ドロップダウン | 使用するVision LLM。括弧内はプロバイダ |
| **Pages** | 例：`1-3,5,8` | 変換するページ範囲。空欄なら全ページ |
| **DPI** | 150 / 200 / 300 | ページを画像化する解像度。高いほど高品質だが遅い |
| **Thinking** | on / off | モデルの推論（thinking）を有効にする。遅くなるが精度が上がる場合がある |
| **Figures** | MD only / Extract as image | `MD only`：図を文章で説明する。`Extract as image`：図を切り出してPNGで埋め込む |
| **Tables** | MD only / Complex as image / All as image | `MD only`：すべての表をMarkdownの表にする。`Complex as image`：単純な表はMarkdown、結合セルのある複雑な表は画像にする。`All as image`：すべての表を画像にする |
| **Also save as image** | on / off | 表をMarkdownにする場合も、切り出した画像を併せて保存する。「All as image」選択時は自動でオンになり固定される |

### キャンセル

進捗バーの **Cancel** ボタンで、実行中の変換を中止できます。処理済みのページは残り、途中までの結果として表示されます。

### 出力

結果欄の上のボタンで、2つの表示を切り替えます。

- **Markdown**：Markdownのソース。直接編集できる
- **Preview**：KaTeXで数式を描画し、画像も表示したプレビュー

**Download** で `<name>.zip` を保存します（`<name>` はPDFのファイル名から拡張子を除いたもの）。

```
<name>/
├── <name>.md              Markdown本文（画像は assets/... でリンク）
├── manifest.json          Reload で使うページ・画像の情報
└── assets/
    ├── p{N}-figure{M}.png 切り出した図
    ├── p{N}-table{M}.png  切り出した表
    └── p{N}-page.jpg      ページ全体の画像
```

### Obsidianで使う

ダウンロードしたZIPを、保管庫の中の好きな場所に展開してください。`<name>/` フォルダにノートと画像がまとまっていて、画像は相対パス（`assets/...`）でリンクされているため、

- 図や表はリンクを直さずにそのまま表示され、
- `$...$` / `$$...$$` の数式はObsidian標準のMathJaxで表示され、
- 複数の文書を並べて置いても、`assets/` がぶつかりません。

### 読み込み直して再編集

**Download** で保存したZIP（`<name>.zip`）は、**Reload** 欄から読み込み直して、編集の続き、図の切り直し、内容の修正ができます。

### 手動切り出し

**Pages** に並ぶページのサムネイルをクリックすると、手動切り出しの画面が開きます。範囲をドラッグで選び、種類（Figure/Table）とキャプションを指定します。切り出した画像は、`<!-- manual crop: p.N -->` という目印付きでMarkdownの末尾に追加されるので、必要な位置に移動してください。

## 設定

`.env.example` を `.env` にコピーし、下のLLMバックエンドを**1つ以上**設定します。設定したバックエンドのモデルは、**Model** の選択肢に括弧付きのバックエンド名とともに表示され、変換ごとに切り替えられます。

### OpenAI互換API

OpenAI の Chat Completions API に対応したサーバーなら使えます。llama.cpp（`llama-server`）、vLLM、LM Studio、LocalAI、OpenAI 本体などです。

```bash
OPENAI_BASE_URL=http://192.168.0.x:8080  # /v1 を含まないベースURL
OPENAI_API_KEY=                          # キーが不要なサーバーなら空欄
OPENAI_MODELS=                           # 任意。カンマ区切り（下記参照）
```

モデルの一覧は `GET {OPENAI_BASE_URL}/v1/models` から取得します。

- `OPENAI_MODELS` を設定した場合は、そのうちサーバーが返したモデルだけを表示します。
- 空欄の場合は、明らかにチャット用でないモデル（埋め込み、TTS など）を除いたすべてを表示します。
- `/v1/models` の取得に失敗した場合は、`OPENAI_MODELS` をそのまま表示します。

これらのモデルは `(openai)` 付きで表示されます。選ぶモデルが画像入力に対応していることを確認してください。

### Ollama

```bash
OLLAMA_URL=http://192.168.0.x:11434   # Ollama のエンドポイント（別のDockerで動かしている場合はLAN IPを指定）
PDF2MD_OLLAMA_KEEP_ALIVE=15m          # Ollama がモデルをメモリに保持する時間
PDF2MD_OLLAMA_LOAD_TIMEOUT=300        # Ollama がモデルを読み込む間、1ページ目に追加する待ち時間（秒）
```

先に vision 対応モデルを pull しておいてください（例：`ollama pull qwen2.5vl:32b`）。モデルは `(ollama)` 付きで表示されます。

### Azure OpenAI

```bash
AZURE_OPENAI_ENDPOINT=https://your-instance.openai.azure.com
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_DEPLOYMENTS=gpt-4o,gpt-4o-mini    # デプロイ名をカンマ区切りで
AZURE_OPENAI_API_VERSION=2024-10-21
```

デプロイは `(azure)` 付きで表示されます。

### その他の設定

```bash
# 既定値
PDF2MD_MODEL=your-vision-model       # 画面で最初に選ばれるモデル
LLM_PROVIDER=openai                  # API で provider を省略したときに使うプロバイダ（未設定なら ollama）

# 画像処理
PDF2MD_DEFAULT_DPI=150               # ページを画像化する既定のDPI
PDF2MD_MAX_IMAGE_EDGE=1800           # 縮小する前の最大辺（ピクセル）
PDF2MD_JPEG_QUALITY=75               # OCR用画像のJPEG品質（0-100）
PDF2MD_PAGE_ASSET_DPI=200            # ページ全体画像の出力DPI
PDF2MD_PAGE_ASSET_JPEG_QUALITY=90    # ページ全体画像のJPEG品質

# LLMのパラメータ
PDF2MD_MAX_TOKENS=8192               # 1ページあたりの最大応答トークン数
PDF2MD_OLLAMA_TIMEOUT=600            # 1ページあたりのHTTPタイムアウト（秒）。名前に反して全バックエンドに適用
PDF2MD_DEFAULT_THINKING=off          # thinking の既定値（on/off）
```

## セキュリティ上の注意

pdf2md には**認証機能がありません**。`localhost` か信頼できるLAN内だけで使い、ポート3200をインターネットに公開しないでください。

## APIエンドポイント

| メソッド | エンドポイント | 説明 |
|---|---|---|
| `GET` | `/api/pdf2md/health` | ヘルスチェック |
| `GET` | `/api/pdf2md/models` | 使えるvisionモデルの一覧（全プロバイダ） |
| `POST` | `/api/pdf2md/convert` | PDFをMarkdownに変換（SSEストリーム） |

### POST /api/pdf2md/convert

**リクエスト**：`multipart/form-data`

| フィールド | 型 | 既定値 | 説明 |
|---|---|---|---|
| `pdf` | file | （必須） | PDFファイル |
| `lang` | string | `ja` | `ja` または `en` |
| `model` | string | .env の値 | モデル名 |
| `provider` | string | `LLM_PROVIDER`（未設定なら `ollama`） | プロバイダ名（`openai`、`ollama`、`azure`） |
| `dpi` | int | `150` | 画像化のDPI |
| `thinking` | string | `off` | `on` または `off` |
| `extract_figures` | string | `off` | `on` または `off` |
| `tables` | string | `md` | `md`、`complex`、`all` |
| `table_also_image` | string | `off` | `on` または `off` |
| `pages` | string | （全ページ） | ページ範囲。例：`1-3,5,8` |

**レスポンス**：Server-Sent Events（SSE）ストリーム

```
data: {"type": "start", "total_pages": 11, "format": "md"}
data: {"type": "page", "page": 1, "page_label": 1, "content": "# Title\n...", "metrics": {...}, "assets": [...]}
data: {"type": "asset", "filename": "p1-figure1.png", "data": "<base64>"}
data: {"type": "done"}
```

## 開発

ソースファイルはコンテナにマウントされているので、その場で編集できます。

```
backend/app.py        → /app/app.py
backend/static/       → /app/static/
backend/providers/    → /app/providers/
```

Pythonファイルを変更したら、コンテナを再起動します。

```bash
docker compose restart pdf2md
```

`index.html` の変更は、ブラウザを再読み込みすれば反映されます。

## ライセンス

[MIT](LICENSE)
