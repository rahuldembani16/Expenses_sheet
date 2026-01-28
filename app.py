"""
Invoice Extractor Application
Extracts invoice data from uploaded files using qwen2.5vl:7b model via Ollama.
"""

import streamlit as st
import ollama
import pandas as pd
import zipfile
import tempfile
import os
import base64
import io
import re
import json
from pathlib import Path
from PIL import Image
from pdf2image import convert_from_path, convert_from_bytes

# Page configuration
st.set_page_config(
    page_title="Invoice Extractor AI",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load CSS from external file for cleaner code
def load_css():
    """Load CSS from external file."""
    css_file = Path(__file__).parent / "styles.css"
    with open(css_file, "r") as f:
        return f"<style>{f.read()}</style>"

st.markdown(load_css(), unsafe_allow_html=True)


def encode_image_to_base64(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def encode_pil_image_to_base64(pil_image: Image.Image) -> str:
    """Encode PIL Image to base64 string."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_invoice_data(image_path: str = None, pil_image: Image.Image = None) -> dict:
    """
    Extract invoice data from an image using qwen2.5vl:7b model.
    
    Args:
        image_path: Path to the image file
        pil_image: PIL Image object (for PDF pages)
    
    Returns:
        Dictionary with invoice data: invoice_from, purpose, amount_paid, date, time
    """
    prompt = """Analyze this invoice/receipt image carefully and extract the following information in JSON format:
{
    "invoice_from": "Name of the company, store, or vendor that issued/generated this invoice or receipt (the seller/provider, NOT the customer)",
    "purpose": "Brief description of what this invoice is for - the main product, service, or expense category. Examples: 'Hotel accommodation', 'Restaurant meal', 'Train tickets', 'Office supplies', 'Software subscription', 'Taxi/Transport', 'Fuel', 'Groceries', 'Conference registration', etc.",
    "amount_paid": "The FINAL TOTAL amount that was paid or is due. Look for terms like 'Total', 'Grand Total', 'Amount Due', 'Total Paid', 'Balance Due', or the final sum at the bottom. Include the currency symbol (e.g., €, $, £, CHF). If there are multiple amounts, extract the final total.",
    "date": "The invoice or receipt date. Convert to DD/MM/YYYY format (e.g., 25/01/2024). If the date is in another format, convert it to DD/MM/YYYY.",
    "time": "The time when the invoice/receipt was generated. Convert to HH:MM format (24-hour format, e.g., 14:30). Look for timestamps, transaction time, or printed time on the receipt."
}

IMPORTANT:
- For 'invoice_from': Look at the header/logo of the document for the company name that issued the invoice.
- For 'purpose': Summarize the main items/services in 2-5 words. Be specific but concise.
- For 'amount_paid': Find the final total amount, not subtotals or individual items.
- For 'date': Always format as DD/MM/YYYY regardless of how it appears on the document.
- For 'time': Always format as HH:MM (24-hour). If only date is visible without time, use "N/A".

If any field cannot be determined from the image, use "N/A" as the value.
Return ONLY the JSON object, no additional text."""

    try:
        if pil_image:
            # Save PIL image to temporary file for Ollama
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                pil_image.save(tmp.name, format="PNG")
                temp_path = tmp.name
            
            response = ollama.chat(
                model="qwen2.5vl:7b",
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [temp_path]
                }]
            )
            
            # Clean up temp file
            os.unlink(temp_path)
        else:
            response = ollama.chat(
                model="qwen2.5vl:7b",
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": [image_path]
                }]
            )
        
        # Parse the response
        response_text = response["message"]["content"]
        
        # Try to extract JSON from the response
        json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return {
                "invoice_from": data.get("invoice_from", "N/A"),
                "purpose": data.get("purpose", "N/A"),
                "amount_paid": data.get("amount_paid", "N/A"),
                "date": data.get("date", "N/A"),
                "time": data.get("time", "N/A")
            }
        else:
            return {
                "invoice_from": "Error parsing response",
                "purpose": "N/A",
                "amount_paid": "N/A",
                "date": "N/A",
                "time": "N/A"
            }
            
    except Exception as e:
        return {
            "invoice_from": f"Error: {str(e)[:50]}",
            "purpose": "N/A",
            "amount_paid": "N/A",
            "date": "N/A",
            "time": "N/A"
        }


def process_pdf(pdf_path: str = None, pdf_bytes: bytes = None) -> list:
    """
    Convert PDF to images and return list of PIL Images.
    
    Args:
        pdf_path: Path to PDF file
        pdf_bytes: PDF file bytes
    
    Returns:
        List of PIL Image objects
    """
    try:
        if pdf_bytes:
            images = convert_from_bytes(pdf_bytes)
        else:
            images = convert_from_path(pdf_path)
        return images
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return []


def extract_zip(zip_file) -> list:
    """
    Extract files from a ZIP archive.
    
    Args:
        zip_file: Uploaded ZIP file
    
    Returns:
        List of tuples (filename, file_bytes, file_type)
    """
    files = []
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(io.BytesIO(zip_file.read()), 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
            
            for root, _, filenames in os.walk(temp_dir):
                for filename in filenames:
                    filepath = os.path.join(root, filename)
                    ext = Path(filename).suffix.lower()
                    
                    if ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp']:
                        with open(filepath, 'rb') as f:
                            files.append((filename, f.read(), 'image'))
                    elif ext == '.pdf':
                        with open(filepath, 'rb') as f:
                            files.append((filename, f.read(), 'pdf'))
    
    return files


def extract_rar(rar_file) -> list:
    """
    Extract files from a RAR archive using patool or subprocess.
    
    Args:
        rar_file: Uploaded RAR file
    
    Returns:
        List of tuples (filename, file_bytes, file_type)
    """
    import subprocess
    import shutil
    
    files = []
    with tempfile.TemporaryDirectory() as temp_dir:
        # Save RAR to temp file first
        rar_temp_path = os.path.join(temp_dir, "archive.rar")
        with open(rar_temp_path, 'wb') as f:
            f.write(rar_file.read())
        
        extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        
        try:
            # Try using patool first
            import patoolib
            patoolib.extract_archive(rar_temp_path, outdir=extract_dir)
        except Exception as patool_error:
            try:
                # Try using unrar command directly
                result = subprocess.run(
                    ['unrar', 'x', '-y', rar_temp_path, extract_dir + '/'],
                    capture_output=True, text=True
                )
                if result.returncode != 0:
                    raise Exception(f"unrar failed: {result.stderr}")
            except FileNotFoundError:
                try:
                    # Try unar (common on some systems)
                    result = subprocess.run(
                        ['unar', '-o', extract_dir, rar_temp_path],
                        capture_output=True, text=True
                    )
                    if result.returncode != 0:
                        raise Exception(f"unar failed: {result.stderr}")
                except FileNotFoundError:
                    st.error("⚠️ RAR extraction requires 'unrar' or 'unar' to be installed. Please install with: `sudo apt install unrar` or convert your RAR file to ZIP format.")
                    return files
        
        # Walk through extracted files
        for root, _, filenames in os.walk(extract_dir):
            for filename in filenames:
                filepath = os.path.join(root, filename)
                ext = Path(filename).suffix.lower()
                
                if ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp']:
                    with open(filepath, 'rb') as f:
                        files.append((filename, f.read(), 'image'))
                elif ext == '.pdf':
                    with open(filepath, 'rb') as f:
                        files.append((filename, f.read(), 'pdf'))
    
    return files


def create_excel_download(df: pd.DataFrame) -> bytes:
    """Create Excel file from DataFrame."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Invoices')
        
        # Auto-adjust column widths
        worksheet = writer.sheets['Invoices']
        for idx, col in enumerate(df.columns):
            max_length = max(
                df[col].astype(str).map(len).max(),
                len(col)
            ) + 2
            worksheet.column_dimensions[chr(65 + idx)].width = min(max_length, 50)
    
    return output.getvalue()


def main():
    # Hero Section - Clean title only
    st.markdown("""
    <div class="hero-section">
        <div class="hero-title">🧾 SingularLogic Expense Manager</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'invoice_data' not in st.session_state:
        st.session_state.invoice_data = []
    
    # File uploader with custom styling
    st.markdown("""
    <div style="text-align: center; margin-bottom: 10px;">
        <p style="color: #94a3b8; font-size: 1rem;">Upload your invoices, receipts, or expense documents</p>
        <div class="format-chips" style="margin-top: 12px;">
            <span class="format-chip">PNG</span>
            <span class="format-chip">JPG</span>
            <span class="format-chip">PDF</span>
            <span class="format-chip">ZIP</span>
            <span class="format-chip">RAR</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Drop files here or click to browse",
        type=['png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'pdf', 'zip', 'rar'],
        accept_multiple_files=True,
        key="file_uploader"
    )
    
    # Show uploaded files count
    if uploaded_files:
        st.info(f"📎 **{len(uploaded_files)}** file(s) ready for processing")
    
    # Process button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        process_btn = st.button("🚀 Extract Invoice Data", use_container_width=True, type="primary")
    
    if process_btn and uploaded_files:
        st.session_state.invoice_data = []
        
        # Collect all files to process
        files_to_process = []
        
        with st.spinner("📂 Preparing files..."):
            for uploaded_file in uploaded_files:
                file_ext = Path(uploaded_file.name).suffix.lower()
                
                if file_ext == '.zip':
                    extracted_files = extract_zip(uploaded_file)
                    for filename, file_bytes, file_type in extracted_files:
                        files_to_process.append((filename, file_bytes, file_type))
                elif file_ext == '.rar':
                    extracted_files = extract_rar(uploaded_file)
                    for filename, file_bytes, file_type in extracted_files:
                        files_to_process.append((filename, file_bytes, file_type))
                elif file_ext == '.pdf':
                    files_to_process.append((uploaded_file.name, uploaded_file.read(), 'pdf'))
                elif file_ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp']:
                    files_to_process.append((uploaded_file.name, uploaded_file.read(), 'image'))
        
        # Process files with progress bar
        if files_to_process:
            st.markdown("---")
            st.markdown("### 🔄 Processing Invoices")
            
            progress_bar = st.progress(0)
            status_container = st.empty()
            
            # Count total items
            total_items = 0
            for _, file_bytes, file_type in files_to_process:
                if file_type == 'pdf':
                    pdf_images = process_pdf(pdf_bytes=file_bytes)
                    total_items += len(pdf_images)
                else:
                    total_items += 1
            
            current_item = 0
            
            for filename, file_bytes, file_type in files_to_process:
                if file_type == 'pdf':
                    pdf_images = process_pdf(pdf_bytes=file_bytes)
                    for i, img in enumerate(pdf_images):
                        current_item += 1
                        progress = current_item / total_items
                        progress_bar.progress(progress)
                        status_container.markdown(f"""
                        <div style="text-align: center; color: #94a3b8; padding: 10px;">
                            <span class="processing-text">
                                ⏳ Processing: <strong>{filename}</strong> (page {i+1}/{len(pdf_images)})
                            </span>
                            <br><small>{current_item} of {total_items} items • {int(progress*100)}% complete</small>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        result = extract_invoice_data(pil_image=img)
                        st.session_state.invoice_data.append({
                            "Filename": f"{filename} (page {i+1})",
                            "Invoice From": result["invoice_from"],
                            "Purpose": result["purpose"],
                            "Amount Paid": result["amount_paid"],
                            "Date": result["date"],
                            "Time": result["time"]
                        })
                else:
                    current_item += 1
                    progress = current_item / total_items
                    progress_bar.progress(progress)
                    status_container.markdown(f"""
                    <div style="text-align: center; color: #94a3b8; padding: 10px;">
                        <span class="processing-text">
                            ⏳ Processing: <strong>{filename}</strong>
                        </span>
                        <br><small>{current_item} of {total_items} items • {int(progress*100)}% complete</small>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Save to temp file and process
                    with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix, delete=False) as tmp:
                        tmp.write(file_bytes)
                        tmp_path = tmp.name
                    
                    result = extract_invoice_data(image_path=tmp_path)
                    os.unlink(tmp_path)
                    
                    st.session_state.invoice_data.append({
                        "Filename": filename,
                        "Invoice From": result["invoice_from"],
                        "Purpose": result["purpose"],
                        "Amount Paid": result["amount_paid"],
                        "Date": result["date"],
                        "Time": result["time"]
                    })
            
            progress_bar.progress(1.0)
            status_container.empty()
            st.success(f"✅ Successfully processed **{len(st.session_state.invoice_data)}** invoice(s)!")
    
    # Display results
    if st.session_state.invoice_data:
        st.markdown("---")
        
        # Stats Cards
        st.markdown("""
        <div class="stats-container">
            <div class="stat-card">
                <span class="stat-icon">📄</span>
                <div class="stat-value">{}</div>
                <div class="stat-label">Total Invoices</div>
            </div>
            <div class="stat-card">
                <span class="stat-icon">💰</span>
                <div class="stat-value">{}</div>
                <div class="stat-label">Amounts Found</div>
            </div>
            <div class="stat-card">
                <span class="stat-icon">📅</span>
                <div class="stat-value">{}</div>
                <div class="stat-label">Dates Found</div>
            </div>
            <div class="stat-card">
                <span class="stat-icon">🏢</span>
                <div class="stat-value">{}</div>
                <div class="stat-label">Vendors</div>
            </div>
        </div>
        """.format(
            len(st.session_state.invoice_data),
            sum(1 for d in st.session_state.invoice_data if d["Amount Paid"] != "N/A"),
            sum(1 for d in st.session_state.invoice_data if d["Date"] != "N/A"),
            sum(1 for d in st.session_state.invoice_data if d["Invoice From"] != "N/A" and "Error" not in d["Invoice From"])
        ), unsafe_allow_html=True)
        
        # Results header
        st.markdown("""
        <div class="results-header">
            <h2 class="results-title">📊 Extracted Data</h2>
            <span class="results-count">{} invoices</span>
        </div>
        """.format(len(st.session_state.invoice_data)), unsafe_allow_html=True)
        
        # Create DataFrame and sort by date and time descending (newest first)
        df = pd.DataFrame(st.session_state.invoice_data)
        
        # Sort by date and time descending (newest first)
        # Parse DD/MM/YYYY and HH:MM format and combine for sorting
        def parse_datetime_for_sort(row):
            date_str = row['Date']
            time_str = row['Time']
            
            # Parse date
            if date_str == "N/A" or not date_str:
                return pd.Timestamp.min
            try:
                # Parse DD/MM/YYYY format
                date_val = pd.to_datetime(date_str, format='%d/%m/%Y', dayfirst=True)
            except:
                try:
                    date_val = pd.to_datetime(date_str, dayfirst=True)
                except:
                    return pd.Timestamp.min
            
            # Parse time and combine with date
            if time_str and time_str != "N/A":
                try:
                    # Parse HH:MM format
                    time_parts = time_str.split(':')
                    if len(time_parts) >= 2:
                        hour = int(time_parts[0])
                        minute = int(time_parts[1])
                        date_val = date_val.replace(hour=hour, minute=minute)
                except:
                    pass  # Keep date without time if parsing fails
            
            return date_val
        
        df['_sort_datetime'] = df.apply(parse_datetime_for_sort, axis=1)
        df = df.sort_values('_sort_datetime', ascending=False)
        df = df.drop('_sort_datetime', axis=1)
        df = df.reset_index(drop=True)
        
        # Display as styled table
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Filename": st.column_config.TextColumn("📁 File Name", width="small"),
                "Invoice From": st.column_config.TextColumn("🏢 Invoice From", width="medium"),
                "Purpose": st.column_config.TextColumn("🎯 Purpose", width="medium"),
                "Amount Paid": st.column_config.TextColumn("💰 Amount Paid", width="small"),
                "Date": st.column_config.TextColumn("📅 Date", width="small"),
                "Time": st.column_config.TextColumn("🕐 Time", width="small"),
            }
        )
        
        # Download Section
        st.markdown("""
        <div class="download-section">
            <h3 style="color: #10b981; margin-bottom: 8px;">📥 Export Your Data</h3>
            <p style="color: #94a3b8; margin-bottom: 20px;">Download all extracted invoice data as an Excel spreadsheet</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            excel_data = create_excel_download(df)
            st.download_button(
                label="📥 Download Excel Report",
                data=excel_data,
                file_name="invoice_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        
        # Individual invoice details
        st.markdown("---")
        st.markdown("""
        <h3 style="color: #e2e8f0; margin-bottom: 24px;">📋 Invoice Details</h3>
        """, unsafe_allow_html=True)
        
        for i, invoice in enumerate(st.session_state.invoice_data):
            with st.expander(f"📄 {invoice['Filename']}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"""
                    <div class="invoice-data-item">
                        <div class="invoice-data-label">🏢 Invoice From</div>
                        <div class="invoice-data-value">{invoice['Invoice From']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="invoice-data-item">
                        <div class="invoice-data-label">🎯 Purpose</div>
                        <div class="invoice-data-value">{invoice['Purpose']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                col3, col4, col5 = st.columns(3)
                with col3:
                    st.markdown(f"""
                    <div class="invoice-data-item">
                        <div class="invoice-data-label">💰 Amount Paid</div>
                        <div class="invoice-data-value">{invoice['Amount Paid']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    st.markdown(f"""
                    <div class="invoice-data-item">
                        <div class="invoice-data-label">📅 Date</div>
                        <div class="invoice-data-value">{invoice['Date']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col5:
                    st.markdown(f"""
                    <div class="invoice-data-item">
                        <div class="invoice-data-label">🕐 Time</div>
                        <div class="invoice-data-value">{invoice['Time']}</div>
                    </div>
                    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
