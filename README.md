# 🧾 SingularLogic Expense Manager

AI-powered invoice and receipt data extraction tool that transforms your expense documents into structured Excel data.

## Features

- 🤖 **AI Vision Extraction** - Uses Qwen 2.5 VL model to extract data from images
- 📄 **Multi-Format Support** - PNG, JPG, PDF, ZIP, RAR files
- 📊 **Excel Export** - Download extracted data as spreadsheet
- 🕐 **Date & Time Extraction** - Captures when invoices were generated
- 📁 **Batch Processing** - Process multiple files at once

## Extracted Fields

| Field | Description |
|-------|-------------|
| Invoice From | Company/vendor name |
| Purpose | What the expense is for |
| Amount Paid | Total amount with currency |
| Date | DD/MM/YYYY format |
| Time | HH:MM (24-hour) format |

## Prerequisites

1. **Python 3.8+**

2. **Ollama** with Qwen 2.5 VL model:
   ```bash
   # Install Ollama
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Pull the model
   ollama pull qwen2.5vl:7b
   
   # Start Ollama server
   ollama serve
   ```

3. **System Dependencies**:
   ```bash
   # For PDF support
   sudo apt install poppler-utils
   
   # For RAR support (optional)
   sudo apt install unrar
   ```

## Installation

```bash
# Clone or navigate to the project
cd /data/singularlogic/Expenses_sheet

# Install Python dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run the application
streamlit run app.py --server.port 8501
```

Then open your browser to: **http://localhost:8501**

## How It Works

1. **Upload** - Drag & drop or select invoice files
2. **Process** - Click "Extract Invoice Data" button
3. **Review** - See extracted data in table format
4. **Export** - Download as Excel file

## Project Structure

```
Expenses_sheet/
├── app.py           # Main application
├── styles.css       # UI styling
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## Requirements

- streamlit
- ollama
- pandas
- openpyxl
- pdf2image
- Pillow
- patool

## License

© SingularLogic
