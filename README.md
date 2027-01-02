# Insanely Fast Whisper (ROCm)

A comprehensive Whisper-based speech recognition toolkit designed specifically to provide **AMD GPU (ROCm) support** for high-performance (video to) audio transcription and translation. This package extends the capabilities of the original [insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper) by providing multiple interfaces and ROCm compatibility.

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org)
[![Version](https://img.shields.io/badge/Version-v2.3.0-informational)](#insanely-fast-whisper-rocm)
[![ROCm Version](https://img.shields.io/badge/ROCm-v6.4%20%7C%20v7.0-informational)](https://repo.radeon.com/rocm/)
[![API](https://img.shields.io/badge/API-FastAPI-green)](#api-server)
[![CLI](https://img.shields.io/badge/CLI-Click-yellow)](#cli-command-line-interface)
[![WebUI](https://img.shields.io/badge/WebUI-Gradio-orange)](#webui-gradio-interface)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE.txt)

## 🚀 What's Included

- **🔌 FastAPI Server**: RESTful API with OpenAI-compatible endpoints
- **🎛️ Gradio WebUI**: Web-based interface for batch file processing with live progress tracking
- **⚡ CLI Tools**: Command-line interface for single-file or watched-folder processing
- **📦 Model Management**: Automatic Hugging Face model downloading and caching
- **🏗️ Docker Support**: Full containerization with development and production configurations (now using PDM for dependency management in Docker builds)
- **🎯 ROCm Integration**: AMD GPU [(ROCm v6.4 & v7.0)](https://repo.radeon.com/rocm/) support for accelerated inference

## Table of Contents

- [Key Features](#key-features)
- [Installation](#installation)
  - [Model Download](#model-download)
- [Configuration](#configuration)
- [Usage](#usage)
  - [API Server](#api-server)
  - [WebUI (Gradio Interface)](#webui-gradio-interface)
  - [CLI (Command Line Interface)](#cli-command-line-interface)
  - [Docker Usage](#recommended-docker-compose-production--development)
  - [Output Files and Filename Conventions](#output-files-and-filename-conventions)
  - [API Parameters](#api-parameters)
- [Development](#development)
- [License](#license)
- [Contributing](#contributing)

## Key Features

- **AMD GPU (ROCm) Support**: Primary focus on enabling Whisper models on AMD GPUs
- **Multiple Interfaces**: Choose between API, WebUI, or CLI based on your workflow
- **Batch Processing**: Handle multiple audio **and video** files simultaneously via WebUI
- **High Performance**: Optimized processing with configurable batch sizes and model parameters
- **Multiple Output Formats**: Support for JSON, TXT, and SRT subtitle formats
- **Standardized Filenames**: Consistent, timestamped output naming across all interfaces
- **Readable Subtitles (SRT/VTT)**: Advanced segmentation pipeline that creates well-formed, readable subtitles by default, respecting line length, duration, and characters-per-second (CPS) constraints. This can be toggled with the `USE_READABLE_SUBTITLES` environment variable.
- **Word-level Timestamp Stabilization (CLI, API & WebUI)**: Optional `--stabilize` flag (powered by [stable-ts](https://github.com/jianfch/stable-ts)) greatly refines chunk timestamps, producing accurate word-aligned SRT/VTT output
- **Noise Reduction & Voice Activity Detection (CLI, API & WebUI)**: Optional `--demucs` and `--vad` flags provide Demucs-based denoising and intelligent speech-region detection (adjustable `--vad-threshold`) for cleaner, more accurate transcripts

______________________________________________________________________

## Additional Features

- **Modern Acceleration**: Uses native PyTorch 2.0 Scaled Dot Product Attention (`sdpa`) for optimized performance, which is the modern successor to `BetterTransformer`.
- **Video & Audio Support**: Process standard audio formats (.wav, .flac, .mp3) **and** video files (.mp4, .mkv, .webm, .mov) thanks to automatic audio extraction via FFmpeg
- **OpenAI-Compatible API**: Drop-in replacement for OpenAI's audio endpoints (v1)
- **Environment-based Configuration**: Flexible configuration via `.env` files.
- **Real-time Progress**: Live progress tracking in WebUI for batch operations
- **ZIP Downloads**: Bundle multiple transcription formats for easy download
- **Robust Error Handling**: Comprehensive error management across all interfaces
- **Docker-first Deployment**: Production-ready containerization

## Why This Package?

This package was created to address the lack of **AMD GPU (ROCm) support** in the original [insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper) package. While the original focuses on NVIDIA CUDA and CPU inference, this package provides:

- **Native ROCm Support**: Optimized PyTorch and ONNX runtime configurations for AMD GPUs
- **Extended Interface Options**: Beyond the CLI-only approach of the original package
- **Production-Ready Architecture**: Modular design with proper error handling and logging
- **Batch Processing Capabilities**: Handle multiple files efficiently through the WebUI
- **Docker-first Deployment**: Easy setup and deployment with Docker Compose

Whether you're using AMD GPUs or need the additional interfaces (API, WebUI), this package provides a comprehensive solution for Whisper-based Automatic Speech Recognition (ASR).

## Installation

### Recommended: Docker Compose (Production & Development)

The recommended way to run the application is using Docker Compose:

1. Clone the repository:

   ```bash
   git clone https://github.com/beecave-homelab/insanely-fast-whisper-rocm.git
   cd insanely-fast-whisper-rocm
   ```

2. Set up configuration (see [Configuration](#configuration)) for more details:

   ```bash
   # Create your user configuration file and guides you which settings to adjust
   # This generates `~/.config/insanely-fast-whisper-rocm/.env` with sensible defaults
   python scripts/setup_config.py
   # or run `cp .env.example ~/.config/insanely-fast-whisper-rocm/.env`

   ```

3. Start the application:

   ```bash
   docker compose up --build -d
   ```

### Alternative: Local Development with PDM

For local development, PDM (Python Development Master) is used to manage dependencies and run scripts. Ensure you have Python 3.10+ installed.

1. Clone the repository:

   ```bash
   git clone https://github.com/beecave-homelab/insanely-fast-whisper-rocm.git
   cd insanely-fast-whisper-rocm
   ```

2. Install PDM (if you haven't already):

   ```bash
   curl -sSL https://pdm-project.org/install-pdm.py | python3 -
   ```

   Use PDM 2.30.x or newer to read the version 4.6.0 lockfiles. Refer to the [official PDM documentation](https://pdm-project.org/latest/installation/) for other installation methods.

3. Install project dependencies using PDM:

   ```bash
   # To install ROCm support
   pdm install -G rocm-6-4-1
   # or swap `rocm-6-4-1` for `rocm-7-0` if you want to use a different ROCm version

   # To include development tools and ROCm support
   pdm install -G dev -G rocm-6-4-1 -G bench
   ```

### Model Download

The application will automatically download the specified Whisper model on first use. You can also pre-download models using the included script (add these commands to the [`docker-compose.yaml`](./docker-compose.yaml) file to run them on startup):

```bash
# Download the default model (specified in .env or WHISPER_MODEL env var)
python -m insanely_fast_whisper_rocm.utils.download_hf_model

# Download a specific model
python -m insanely_fast_whisper_rocm.utils.download_hf_model --model openai/whisper-large-v3

# Force re-download of the model
python -m insanely_fast_whisper_rocm.utils.download_hf_model --force

# Use a custom cache directory
python -m insanely_fast_whisper_rocm.utils.download_hf_model --cache_dir /path/to/cache
```

For private or gated models, set the `HF_TOKEN` environment variable with your API token.

## Configuration

The API can be configured using environment variables in `~/.config/insanely-fast-whisper-rocm/.env`. A template with all available options is generated automatically by the configuration setup script mentioned above.

Key configuration options include:

- `WHISPER_MODEL`: The Whisper model to use (e.g., `openai/whisper-large-v3`).
- `WHISPER_DEVICE`: The device to run on (`0` for CUDA, `mps` for Apple Silicon, `cpu`).
- `USE_READABLE_SUBTITLES`: `true` or `false`. Enables the new readable subtitle segmentation pipeline. Defaults to `true`.
- `DIARIZATION_DEVICE`: The pyannote diarization device. Keep `cpu` for maximum compatibility, or set `cuda` for faster ROCm GPU diarization after validating your GPU stack.
- `DIARIZATION_PRELOAD_AUDIO`: Keep `true` on ROCm. The app preloads audio with torchaudio/ffmpeg and passes a waveform to pyannote instead of relying on TorchCodec.
- `DIARIZATION_ALLOW_CPU_FALLBACK`: Keep `true` unless benchmarking strict GPU-only behavior. Known ROCm/MIOpen GPU failures retry diarization on CPU.
- `DIARIZATION_FFMPEG_TIMEOUT_SECONDS`: Timeout for ffmpeg audio decode during diarization preload. Defaults to `30`.

> [!NOTE]
> **Attention implementation:**
>
> The application uses native PyTorch Scaled Dot Product Attention (`sdpa`) automatically for GPU inference. The historical `WHISPER_BETTER_TRANSFORMER` option has been removed; it had no runtime effect because SDPA was already the default.

> [!NOTE]
> **PyTorch Allocator Configuration:**
>
> The application automatically detects your PyTorch version and sets the correct allocator configuration:

- PyTorch < 2.9.0: Uses `PYTORCH_HIP_ALLOC_CONF`
- PyTorch >= 2.9.0: Uses `PYTORCH_ALLOC_CONF`

This eliminates deprecation warnings and ensures compatibility across different PyTorch versions. You can customize the allocator settings in your `.env` file if needed (e.g., for different VRAM sizes).

For a detailed explanation of the configuration system, including hierarchical loading and key files, please see the [`Configuration System` section in `project-overview.md`](./project-overview.md#configuration-system).

### Initial User Configuration Setup

To create or update your user-specific configuration file (`~/.config/insanely-fast-whisper-rocm/.env`), you can use the provided setup script.

1. **Run the setup script:**

   This script helps you create the `~/.config/insanely-fast-whisper-rocm/.env` file.

   If you are using PDM (recommended for managing dependencies and scripts):

   ```bash
   pdm run setup-config
   ```

   Alternatively, you can run the script directly from the project root:

   ```bash
   python scripts/setup_config.py
   ```

2. **Edit your configuration file:**

   After running the script, open `~/.config/insanely-fast-whisper-rocm/.env` with your preferred text editor and customize the settings. Pay special attention to `HF_TOKEN` if using gated models. Refer to [`.env.example`](./.env.example) in the project root for a full list of available options and their descriptions.

   > [!IMPORTANT]
   > **ROCm / AMD GPU compatibility (check your `gfx` target):**
   >
   > Some AMD GPUs are not officially supported by a given ROCm release (for example, an RX 6600 is `gfx1032`, while many ROCm builds only ship kernels for `gfx1030`). If ROCm can’t find a matching code object for your card, GPU inference may fail.
   >
   > In that case, you can often work around this by **uncommenting** `HSA_OVERRIDE_GFX_VERSION` in your `.env` file and setting it to a supported target.
   >
   > To discover your GPU target:
   >
   > ```bash
   > rocm_agent_enumerator -name
   > rocminfo  # look for a GPU agent line like: Name: gfxXXXX
   > ```
   >
   > To choose a supported target for your ROCm version:
   >
   > - [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
   >
   > GPU-to-`gfx` reference table:
   >
   > - [GPU hardware specifications (gfx targets)](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html)
   >
   > Example: forcing `gfx1030` corresponds to `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
   >
   > [!TIP]
   > **Fast ROCm diarization path:**
   >
   > For performance testing, set `DIARIZATION_DEVICE=cuda` and pass `--num-speakers` when the speaker count is known. If only a range is known, prefer `--min-speakers` and `--max-speakers` over fully unconstrained auto-detection. TorchCodec remains intentionally excluded from the ROCm dependency path; use the default audio preload path instead.
   >
   > The maintained reliable route is the `rocm/pytorch` image with
   > `MIOPEN_FIND_MODE=2`. On the RX 6600 test host, this route completed
   > CLI/API/WebUI chunk and word diarization with six GPU pyannote inference
   > starts, zero CPU fallbacks, no MIOpen warnings, and TorchCodec absent. The
   > matching JIT route also stayed on GPU but was slower on cold diarization
   > (`56.457s` vs `24.838s`) and emitted MIOpen workspace warnings, so it stays
   > a comparison experiment rather than the recommended path.

   If no configuration file exists, the API will use these default values. The configuration file will be automatically created with default values on first run.

## Usage

The application provides three main interfaces: **API**, **WebUI**, and **CLI**.

### API Server

The FastAPI server can be started with:

```bash
python -m insanely_fast_whisper_rocm.api
```

This launches the server (typically at `http://0.0.0.0:8000`). Interactive API documentation is available at `/docs`.

Key Endpoints:

- `/v1/audio/transcriptions`: Transcribe audio in its source language.
- `/v1/audio/translations`: Translate audio to English.

For detailed launch options and API parameters, see [`project-overview.md`](./project-overview.md#api-server-details).

### WebUI (Gradio Interface)

The Gradio WebUI provides a user-friendly interface for batch processing. Start it with:

```bash
python -m insanely_fast_whisper_rocm.webui
```

Access it at `http://localhost:7860` (default). Features include:

- Multi-file batch processing (audio & video)
- Real-time progress tracking
- ZIP downloads (TXT, JSON, SRT)

Browser submissions are queued on the server, independently of the connection.
Refreshing the page or reopening the WebUI in the same browser profile restores
the latest job, including its status and result if it completed while
disconnected. A browser can have one queued or running job at a time; submitting
again while it is active does not restart it. Use **Cancel active job** to
request cooperative cancellation.

Recovery requires browser local storage and the same running WebUI server.
It does not survive a server restart, clearing site data, or switching browser
profiles. Treat shared browser profiles as shared access to their jobs. Completed
job state is retained for one hour by default (or until a newer job is submitted
in that browser); configure `WHISPER_WEBUI_JOB_RETENTION_SECONDS` to change this.
The registry also bounds retained results to the most recent 32 completed jobs.
Browser job exports are isolated in per-job subdirectories of
`WHISPER_TRANSCRIPTS_DIR/webui-jobs`; when saving is off, temporary exports in
those directories are removed after expiry or replacement, with a short grace
period for downloads already being prepared. The job count limit includes
temporary directories waiting for cleanup; it is not a byte-size quota. Saved
exports are outside this temporary-job limit. A server crash can leave exports
on disk. Gradio also copies downloadable files to its own cache; this registry's
retention does not remove those copies or revoke previously issued file URLs.
Existing browser download links are not an authentication mechanism; keep this
local service behind your normal access controls.

The existing `/transcribe_audio_v2` Gradio client endpoint remains synchronous/
streamed and does not participate in browser reconnection.

For detailed launch options, see [`project-overview.md`](./project-overview.md#webui-gradio-interface-details).

#### Review speaker labels

After transcribing with diarization enabled, download the result JSON (or extract
one JSON from a batch ZIP). Open **Speakers** in the result monitor and
load that file. Rename existing speaker IDs, add a speaker when splitting a
misidentified label, retag individual numbered turns, or merge two speakers.
The reviewed TXT uses display names; the reviewed JSON preserves the original
IDs and the new assignments and can be reopened to continue the review. The
original transcription and downloads are untouched. This workflow does not
require inference and cannot show confidence or overlapping speech because
those data are not included in the exported transcription.

### CLI (Command Line Interface)

The CLI supports single-file transcription and translation, as well as automatic folder transcription.

Basic usage:

```bash
# Transcribe with word-level timestamp stabilization
python -m insanely_fast_whisper_rocm.cli transcribe audio_file.mp3 --stabilize

# Transcribe and get a JSON file (default)
python -m insanely_fast_whisper_rocm.cli transcribe audio_file.mp3

# Transcribe and get a TXT file
python -m insanely_fast_whisper_rocm.cli transcribe audio_file.mp3 --export-format txt

# Transcribe and get all formats (JSON, SRT, TXT)
python -m insanely_fast_whisper_rocm.cli transcribe audio_file.mp3 --export-format all

# Translate and get an SRT file
python -m insanely_fast_whisper_rocm.cli translate audio_file.mp3 --export-format srt
```

For detailed commands and options, see [`project-overview.md`](./project-overview.md#cli-command-line-interface-details).

#### Watch folders (`--watch`)

Run the transcription pipeline continuously on one or more files, directories, or
quoted glob patterns. A directory is searched recursively. Do not supply a
positional audio file or `--output` in watch mode; use `--output-dir` instead.

```bash
# Process existing recordings, then wait for new files
insanely-fast-whisper-cli transcribe --watch /srv/incoming \
  --output-dir /srv/transcriptions --export-format srt

# Multiple source roots, with explicit polling and settling intervals
insanely-fast-whisper-cli transcribe --watch /srv/incoming \
  --watch '/srv/recordings/**/*.m4a' --output-dir /srv/transcriptions \
  --poll-interval 5 --stable-for 10 --export-format all --debug
```

All normal transcription settings (model, language, device, timestamps,
batching, etc.) apply to each file. `--output-format` is an alias for the existing
`--export-format`; `all` generates JSON, TXT and SRT from a single transcription.

- By default a scan runs every 5 seconds and media must have unchanged size and
  modification time for at least 10 seconds before it is opened. Increase
  `--stable-for` for slow transfers; no polling heuristic can detect a writer that
  pauses longer than the settling period. Prefer copying to a temporary file with
  an unsupported suffix and atomically renaming it to the final name when done.
- Outputs mirror the source path, keeping the media suffix to avoid collisions.
  `/srv/incoming/team/meeting.wav` becomes `team/meeting.wav.srt` under the
  configured destination. With multiple distinct roots, each root gets a unique
  `<directory-name>-<path-hash>` subdirectory. Overlapping sources are deduplicated.
- A file is skipped when every requested output is a regular file, including after
  restart. Existing output paths are never overwritten, even if a concurrent
  writer creates one. The output filesystem must support hard links for atomic,
  no-clobber publication. Occupied non-regular paths (such as symbolic links or
  directories) are reported and skipped until they are removed. To transcribe a
  replaced source or change model settings, remove its old outputs or use a new
  destination. Keep the same source
  configuration across restarts and run only one watcher per output tree.
- Failed decodes or exports are retried with exponential backoff from 5 to 60
  seconds. A failed task does not publish partially written transcripts. Files
  that change during processing are reconsidered after they settle again.
- `--debug` shows scanning, detection, skips and retry details. `SIGINT` (Ctrl+C)
  and `SIGTERM` stop polling and request cooperative cancellation of active work.

##### systemd example

Install the CLI and its model dependencies in a dedicated environment, then
adjust the user and paths in this example service to match your installation. The
service user needs read access to the incoming files, write access to the output
folder and access to the ROCm devices when configured for GPU inference.

```ini
[Unit]
Description=Whisper folder transcription watcher
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=whisper
WorkingDirectory=/srv/whisper
ExecStart=/srv/whisper/.venv/bin/insanely-fast-whisper-cli transcribe --watch /srv/incoming --output-dir /srv/transcriptions --export-format srt --no-progress
Restart=on-failure
KillSignal=SIGTERM
TimeoutStopSec=120

[Install]
WantedBy=multi-user.target
```

For containers, mount incoming and output paths as separate volumes, with the
input mount read-only where practical and the output mount writable and persistent.
Override the image's API-server command with the CLI watcher command and the
container paths. Retain the deployment's normal ROCm device configuration.

#### Quiet mode (`--quiet`)

Use `--quiet` to minimize console output. In quiet mode, only the Rich progress bar (when attached to a TTY) and the final saved-path line(s) are shown. Intermediate logs/messages are suppressed. This also hides third-party Demucs/VAD progress and HIP/MIOpen warnings when stabilization is enabled. See the CLI section in [`project-overview.md`](./project-overview.md#quiet-mode---quiet) for details.

### Speaker diarization (who spoke when)

Diarization is available in the API, WebUI and CLI. It is opt-in by default.

1. For a local PDM installation, include the `diarization` group alongside your ROCm group, for example `pdm install -G rocm-7-0 -G diarization`. The maintained container already includes the diarization dependencies.
2. Accept the access conditions for [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) on Hugging Face.
3. Set `HF_TOKEN` in the application's server/local `.env` and restart the API or WebUI if already running. Do not send the token in an API request.

**API:** pass `diarize=true` as a multipart form field, not as transcription-prompt text. Choose `verbose_json` for timestamped segments with speaker labels. The default `json` response contains only the transcription text.

```bash
# Use port 8888 for the default Docker Compose API, or 8000 for local defaults.
curl http://localhost:8888/v1/audio/transcriptions \
  -F 'file=@audio_file.wav' \
  -F 'response_format=verbose_json' \
  -F 'diarize=true' \
  -F 'num_speakers=2'
```

Omit `num_speakers` to let the model estimate the count, or use `min_speakers` and `max_speakers` instead. Successful diarization adds `diarized: true` and a `speaker` field (e.g. `SPEAKER_00`) to labeled segments. The same form options work on `/v1/audio/translations`.

**WebUI:** expand **Speaker Diarization**, enable the checkbox, and choose automatic speaker detection or enter a known count/range. Download the JSON, TXT or SRT result to retain speaker labels.

**CLI:**

```bash
python -m insanely_fast_whisper_rocm.cli transcribe audio_file.wav --diarize --num-speakers 2 --export-format all
```

The `cpu` diarization device is the most compatible option. Use `cuda` on ROCm only after checking your GPU setup. See [ROCm route testing](docs/rocm-route-testing.md) and the [configuration options](#configuration) for device selection and CPU fallback.

### Output Files and Filename Conventions

The API uses standardized filename conventions for all output files to ensure consistency across different interfaces and file types. All generated files follow the pattern:

**Format**: `{audio_stem}_{task}_{timestamp}.{extension}`

#### Examples

- **JSON Transcription**: `my_audio_transcribe_20250530T143022Z.json`
- **SRT Subtitle**: `interview_transcribe_20250530T091234Z.srt`
- **Text File**: `recording_translate_20250530T205316Z.txt`

#### File Locations

- **API**: Files are saved to the `transcripts/` directory when transcription saving is enabled
- **CLI**: Single-file results are saved to the `transcripts/` directory by default; watch mode uses deterministic names under `--output-dir`
- **WebUI**: Files can be downloaded with standardized filenames and are temporarily stored for download

#### Timestamp Configuration

The timestamp format can be customized using the `APP_TIMEZONE` environment variable:

```bash
# Use local timezone
TZ=Europe/Amsterdam

# Use UTC (default)
TZ=UTC
```

### API Parameters

The API endpoints have distinct parameters. Core model settings (`model`, `device`, `batch_size`, etc.) are configured globally through environment variables and cannot be changed per-request.

#### `/v1/audio/transcriptions`

- `file`: The audio file to transcribe (required).
- `timestamp_type`: The granularity of the timestamps (`chunk` or `word`). If you provide `text` here, the response will be plain text instead of JSON. Defaults to `chunk`.
- `language`: The language of the audio. If omitted, the model will auto-detect the language.
- `stabilize`: `bool` - Enable timestamp stabilization using `stable-ts`. Defaults to `False`.
- `demucs`: `bool` - Enable Demucs noise reduction before transcription. Defaults to `False`.
- `vad`: `bool` - Enable Silero VAD to filter out silent parts of the audio. Defaults to `False`.
- `vad_threshold`: `float` - The threshold for VAD. Defaults to `0.35`.

#### `/v1/audio/translations`

- `file`: The audio file to translate (required).
- `response_format`: The desired output format (`json` or `text`). Defaults to `json`.
- `timestamp_type`: The granularity of the timestamps (`chunk` or `word`). Defaults to `chunk`.
- `language`: The language of the audio. If omitted, the model will auto-detect the language.
- `stabilize`: `bool` - Enable timestamp stabilization using `stable-ts`. Defaults to `False`.
- `demucs`: `bool` - Enable Demucs noise reduction before transcription. Defaults to `False`.
- `vad`: `bool` - Enable Silero VAD to filter out silent parts of the audio. Defaults to `False`.
- `vad_threshold`: `float` - The threshold for VAD. Defaults to `0.35`.

## Reviewer Quick Start (Lightweight Testing)

For code reviewers or contributors who need to run tests without a GPU or heavy ML libraries, a lightweight, CPU-only requirements file is provided.

1. **Install lightweight dependencies:**

   ```bash
   pip install -r requirements-reviewer.txt -c constraints-no-heavy.txt
   ```

2. **Run the reviewer-safe checks:**

   ```bash
   ruff check .
   ruff format --check .
   pytest -q tests/test_setup_config.py
   ```

   The rest of the test suite imports PyTorch during collection, so filtering with `pytest -k` does not make it safe in an environment without PyTorch. Use a normal ROCm development environment for the full suite.

## Development

See the [project-overview.md](./project-overview.md#development) for details on setting up the development environment, code style, and running tests.

## License

This project is licensed under the MIT [License](./LICENSE.txt) - see the LICENSE file for details.

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please make sure to update tests as appropriate and follow the code style guidelines outlined in the Development section.
