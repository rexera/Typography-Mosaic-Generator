# Typography Mosaic Generator

A tool that transforms images into intricate typographic mosaics. It uses text density and font weight to represent brightness levels, creating a semantic "image" made entirely of words.

<p align="center">
  <img src="output/typography_example.png" alt="Example Output" width="600"/>
</p>

> [!NOTE]
> This tool works best with **high-contrast images**, especially portraits where the subject fills the frame and has a lighter background.

## Features

- **Generative Typography**: Replaces pixels with words. Darker areas are filled with denser/bolder text, lighter areas with sparse text.
- **Custom Semantic Sources**: Upload your own documents (`.txt`, `.docx`, `.html`, `.tex`) to extract the vocabulary.
- **Dual-Channel Styling**:
  - **Channel A (Normal)**: Words from these documents appear in a standard serif font.
  - **Channel B (Italic)**: Words from these documents appear in *italics*, allowing for subtle semantic layering (e.g., mixing technical terms with poetic prose).
- **Layer Decomposition**: Automatically separates the output into non-overlapping PDF layers. Ideal for pen plotters (Axidraw) or multi-pass screen printing.
- **Interactive Web UI**: Built with Streamlit for real-time configuration and preview.

## Installation

```bash
pip install -r requirements.txt
```

*Requires Python 3.8+*

## Usage

### Launch the Web Interface

The recommended way to use this tool is via the web interface:

```bash
streamlit run app.py
```

This will open `http://localhost:8501` in your browser.

### Workflow

1. **Upload Target Image**: Choose a photo (portraits work best).
2. **Upload Text Sources**:
   - Drag & drop files into **Channel A** for standard text.
   - Drag & drop files into **Channel B** for italicized text.
   - The tool automatically extracts high-frequency words, filtering out common stopwords.
3. **Configure Settings**:
   - Adjust **Min/Max Font Size** to control detail level.
   - Tweak **Contrast/Gamma** to change how density maps to brightness.
4. **Generate**: Click the button and wait for the process to complete.
5. **Download**:
   - Get the full **PDF** for digital viewing or printing.
   - Get the **Layers ZIP** for vector plotting (each layer contains non-overlapping text).

> [!WARNING]
> You have to (temporarily) bear with the "card-drawing" process for a decent one since this is as good as I can manage (for now). You're more than welcomed to contribute to this little thing!

## Project Structure

- `app.py`: The Streamlit web application entry point.
- `typography_mosaic.py`: Core algorithm for tone quantization and typographic packing.
- `text_utils.py`: Helpers for parsing various document formats and extracting keywords.