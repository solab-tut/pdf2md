# pdf2md

English | [日本語](README.ja.md)

**Turn PDFs into editable Markdown, locally.**
Vision-LLM conversion with an editor where you finish the job yourself: crop figures, fix tables, keep LaTeX math, and drop the result straight into your Obsidian vault.

![demo: pick a PDF, convert with a Vision LLM, review math/figures/tables, crop a table manually, download an Obsidian-ready ZIP](docs/demo_en.gif)

See also the [demo with a Japanese document](docs/demo_ja.gif).

## Why pdf2md

- **Built for a person to finish the result**: Most PDF-to-Markdown tools convert in one pass and stop there. pdf2md gives you a browser editor with a live preview. Click a page thumbnail to crop any figure or table the model missed. Reload a saved ZIP later to keep editing.
- **Runs on your own LLM server**: Works with any server that speaks the OpenAI-compatible API, such as llama.cpp (`llama-server`), vLLM, LM Studio or LocalAI. Confidential papers, internal reports and medical or legal documents never leave your network. [Ollama](https://ollama.com) and Azure OpenAI are supported as well, and you can pick the backend per conversion.
- **Made for Japanese (and English) documents**: Prompts are tuned for Japanese academic and administrative PDFs. Math is normalized to `$...$` / `$$...$$`. Complex tables with merged cells can be kept as images instead of broken Markdown.
- **Obsidian-ready output**: Each export is a self-contained folder (`<name>/<name>.md` + `<name>/assets/`) that uses relative image links. Unzip it into your vault and the figures, tables and equations render as-is.
- **One command to run**: `docker compose up -d`, then open the browser.

## Requirements

- Docker & Docker Compose
- A vision-capable (image input) model served through at least one of:
  - an **OpenAI-compatible API**: llama.cpp (`llama-server`), vLLM, LM Studio, LocalAI, OpenAI, ...
  - [Ollama](https://ollama.com), local or remote
  - Azure OpenAI

## Quick Start

```bash
# 1. Clone and enter the directory
git clone https://github.com/solab-tut/pdf2md.git
cd pdf2md

# 2. Create .env from the template and point it at your LLM server
#    (OPENAI_BASE_URL for an OpenAI-compatible API, or OLLAMA_URL / Azure settings)
cp .env.example .env

# 3. Start services
docker compose up -d

# 4. Open in browser
open http://localhost:3200
```

To try it right away, convert one of the 2-page samples used in the demos (equations, a vector chart and a table with merged cells):

- English: [`docs/heat_conduction_notes_en.pdf`](docs/heat_conduction_notes_en.pdf) (set **Lang** to English)
- Japanese: [`docs/heat_conduction_notes.pdf`](docs/heat_conduction_notes.pdf)

## Architecture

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

### Services

| Container | Port | Description |
|---|---|---|
| `pdf2md` | 3200 | Web UI + API server (Flask) |

## Usage

### Basic Conversion

1. Open `http://localhost:3200`
2. Select a PDF file
3. Configure options (see below)
4. Click **Convert**
5. View results in Markdown or Preview mode
6. Click **Download** to save as ZIP (Markdown + assets)

### Conversion Options

| Option | Values | Description |
|---|---|---|
| **Lang** | Japanese / English | OCR language and prompt rules |
| **Model** | dropdown | Vision LLM model. Shows provider in parentheses |
| **Pages** | e.g. `1-3,5,8` | Page range to convert. Empty = all pages |
| **DPI** | 150 / 200 / 300 | Page rasterization resolution. Higher = better quality, slower |
| **Thinking** | on / off | Enable model reasoning (slower but may improve accuracy) |
| **Figures** | MD only / Extract as image | `MD only`: describe figures in text. `Extract as image`: crop and embed as PNG |
| **Tables** | MD only / Complex as image / All as image | `MD only`: all tables as Markdown pipes. `Complex as image`: simple tables as MD, complex (merged cells) as image. `All as image`: all tables as images |
| **Also save as image** | on / off | When tables are rendered as Markdown, also save a cropped image copy. Automatically enabled and locked when "All as image" is selected |

### Cancel

Click the **Cancel** button on the progress bar to abort a running conversion. Pages already processed are preserved and displayed as partial results.

### Output

Switch between two views with the buttons above the result:

- **Markdown**: Raw Markdown source, editable
- **Preview**: Rendered HTML with KaTeX math formulas and inline images
- **Download**: `<name>.zip`, where `<name>` is the PDF filename without its extension:

  ```
  <name>/
  ├── <name>.md              Full Markdown (images linked as assets/...)
  ├── manifest.json          Page/asset metadata used by Reload
  └── assets/
      ├── p{N}-figure{M}.png Extracted figures
      ├── p{N}-table{M}.png  Extracted tables
      └── p{N}-page.jpg      Full page images
  ```

### Using with Obsidian

Unzip the downloaded archive anywhere inside your vault. The `<name>/` folder holds both the note and its images, and image links are relative (`assets/...`), so:

- figures and tables display without any link fixing,
- `$...$` / `$$...$$` math renders with Obsidian's built-in MathJax,
- several converted documents can live side by side without their `assets/` colliding.

### Reload & Re-edit

Previously downloaded ZIP files (`<name>.zip` as produced by **Download**) can be reloaded via the **Reload** field to continue editing, re-crop figures, or adjust content.

### Manual Crop

Click any page thumbnail in the **Pages** strip to open the manual crop tool. Select a region, choose the asset type (figure/table), and add a caption. The cropped image is appended to the end of the Markdown (with a `<!-- manual crop: p.N -->` marker), from where you can move it as needed.

## Configuration

Copy `.env.example` to `.env`, then configure **at least one LLM backend** below. Each configured backend adds its models to the **Model** dropdown, with the backend name in parentheses, and you can switch between them per conversion.

### OpenAI-compatible API

Any server that implements the OpenAI Chat Completions API can be used: llama.cpp (`llama-server`), vLLM, LM Studio, LocalAI, OpenAI itself, and so on.

```bash
OPENAI_BASE_URL=http://192.168.0.x:8080  # Base URL without /v1
OPENAI_API_KEY=                          # Leave empty if the server needs no key
OPENAI_MODELS=                           # Optional, comma-separated (see below)
```

Models are listed from `GET {OPENAI_BASE_URL}/v1/models`:

- if `OPENAI_MODELS` is set, only those models (that the server reports) are shown;
- if it is empty, all models except obviously non-chat ones (embeddings, TTS, etc.) are shown;
- if the `/v1/models` call fails, `OPENAI_MODELS` is shown as-is.

These models appear with the `(openai)` suffix. Make sure the model you pick accepts image input.

### Ollama

```bash
OLLAMA_URL=http://192.168.0.x:11434   # Ollama endpoint (use a LAN IP if Ollama runs in another Docker stack)
PDF2MD_OLLAMA_KEEP_ALIVE=15m          # How long Ollama keeps the model loaded
PDF2MD_OLLAMA_LOAD_TIMEOUT=300        # Extra timeout for the first page while Ollama loads the model
```

Pull a vision model first (e.g. `ollama pull qwen2.5vl:32b`). Models appear with the `(ollama)` suffix.

### Azure OpenAI

```bash
AZURE_OPENAI_ENDPOINT=https://your-instance.openai.azure.com
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_DEPLOYMENTS=gpt-4o,gpt-4o-mini    # Comma-separated deployment names
AZURE_OPENAI_API_VERSION=2024-10-21
```

Deployments appear with the `(azure)` suffix.

### Other Settings

```bash
# Defaults
PDF2MD_MODEL=your-vision-model       # Model selected by default in the UI
LLM_PROVIDER=openai                  # Provider used by API calls that omit `provider` (default: ollama)

# Image processing
PDF2MD_DEFAULT_DPI=150               # Default page rasterization DPI
PDF2MD_MAX_IMAGE_EDGE=1800           # Max pixel dimension before downscaling
PDF2MD_JPEG_QUALITY=75               # JPEG quality for OCR images (0-100)
PDF2MD_PAGE_ASSET_DPI=200            # Full-page export DPI
PDF2MD_PAGE_ASSET_JPEG_QUALITY=90    # Full-page export JPEG quality

# LLM parameters
PDF2MD_MAX_TOKENS=8192               # Max response tokens per page
PDF2MD_OLLAMA_TIMEOUT=600            # HTTP timeout per page in seconds (applies to every backend, despite the name)
PDF2MD_DEFAULT_THINKING=off          # Default thinking mode (on/off)
```

## Security Note

pdf2md has **no authentication**. Run it on `localhost` or a trusted LAN only. Do not expose port 3200 to the internet.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/pdf2md/health` | Health check |
| `GET` | `/api/pdf2md/models` | List available vision models (all providers) |
| `POST` | `/api/pdf2md/convert` | Convert PDF to Markdown (SSE stream) |

### POST /api/pdf2md/convert

**Request**: `multipart/form-data`

| Field | Type | Default | Description |
|---|---|---|---|
| `pdf` | file | (required) | PDF file |
| `lang` | string | `ja` | `ja` or `en` |
| `model` | string | from .env | Model name |
| `provider` | string | `LLM_PROVIDER` (`ollama` if unset) | Provider name (`openai`, `ollama`, or `azure`) |
| `dpi` | int | `150` | Rasterization DPI |
| `thinking` | string | `off` | `on` or `off` |
| `extract_figures` | string | `off` | `on` or `off` |
| `tables` | string | `md` | `md`, `complex`, or `all` |
| `table_also_image` | string | `off` | `on` or `off` |
| `pages` | string | (all) | Page range, e.g. `1-3,5,8` |

**Response**: Server-Sent Events (SSE) stream

```
data: {"type": "start", "total_pages": 11, "format": "md"}
data: {"type": "page", "page": 1, "page_label": 1, "content": "# Title\n...", "metrics": {...}, "assets": [...]}
data: {"type": "asset", "filename": "p1-figure1.png", "data": "<base64>"}
data: {"type": "done"}
```

## Development

Source files are volume-mounted into the container for live editing:

```
backend/app.py        → /app/app.py
backend/static/       → /app/static/
backend/providers/    → /app/providers/
```

Changes to Python files require a container restart:

```bash
docker compose restart pdf2md
```

Changes to `index.html` take effect on browser reload.

## License

[MIT](LICENSE)
