import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path

def set_cell_background(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = docx.oxml.shared.OxmlElement('w:shd')
    shd.set(docx.oxml.ns.qn('w:val'), 'clear')
    shd.set(docx.oxml.ns.qn('w:color'), 'auto')
    shd.set(docx.oxml.ns.qn('w:fill'), hex_color)
    tc_pr.append(shd)

def create_manual():
    doc = docx.Document()
    
    # Page setup
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        
    styles = doc.styles
    normal = styles['Normal']
    normal.font.name = 'Arial'
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    
    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = p_title.add_run("Oracle Procurement Cloud AI Optimization")
    run_title.font.size = Pt(24)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(0x0f, 0x4c, 0x81)
    
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = p_sub.add_run("Step-by-Step Hyperparameter Tuning Guide for Ollama 3.0 Local Model Deplomyent\n(Prepared for Junior Procurement and AP Interns)")
    run_sub.font.size = Pt(12)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    
    doc.add_paragraph("\n" * 2)
    
    # Section 1
    doc.add_heading("1. Executive Overview: Local Models & Procurement ROI", level=1)
    doc.add_paragraph(
        "For large enterprises, procurement activities (supplier contract reviews, risk scoring, "
        "and accounts payable reconciliations) involve highly sensitive, private corporate financial data. "
        "Uploading this information to external cloud APIs poses significant data compliance and leak risks. "
        "Deploying Ollama 3.0 locally guarantees 100% on-premises data residency while achieving "
        "significant return on investment (ROI) by automating audit validation checks."
    )
    
    # Section 2
    doc.add_heading("2. Step-by-Step Environment Setup", level=1)
    doc.add_paragraph("Follow these basic steps to run and prepare your tuning workspace:")
    doc.add_paragraph("Step 1: Install Ollama. Download and install the latest installer from the official website (ollama.com).")
    doc.add_paragraph("Step 2: Pull the base instruction model. Open your command terminal and type the following command to download the Llama-3 model:")
    p_code = doc.add_paragraph()
    r_code = p_code.add_run("   ollama pull llama3:8b")
    r_code.font.name = 'Consolas'
    r_code.font.bold = True
    r_code.font.color.rgb = RGBColor(0x33, 0x99, 0x66)
    
    doc.add_paragraph("Step 3: Setup python packages. Ensure the virtual environment is activated and you have python-docx and pydantic installed.")
    
    # Section 3
    doc.add_heading("3. Understanding Model Hyperparameters", level=1)
    doc.add_paragraph(
        "To get maximum alignment for procurement audits, you must tune two key Modelfile settings:"
    )
    
    params = [
        ("Temperature (0.0 to 1.0)", "Controls the random creativity of LLM predictions. For AP Matching and invoice checks, set this to 0.1 (maximum determinism). For writing draft email templates, set this to 0.7."),
        ("Context Window (num_ctx)", "Determines how many tokens (words) of a contract the model can read. Set to 8192 for large supplier contracts to prevent context truncation.")
    ]
    
    table = doc.add_table(rows=1, cols=2)
    table.autofit = True
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Hyperparameter'
    hdr_cells[1].text = 'Tuning Guidelines & ROI Effect'
    for cell in hdr_cells:
        set_cell_background(cell, "0F4C81")
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                
    for title, desc in params:
        row_cells = table.add_row().cells
        row_cells[0].text = title
        row_cells[1].text = desc
        for cell in row_cells:
            set_cell_background(cell, "F2F2F2")
            
    doc.add_paragraph("\n")
    
    # Section 4
    doc.add_heading("4. Custom Modelfile Construction & Compilation", level=1)
    doc.add_paragraph("Create a local text file named 'Modelfile' containing:")
    p_mfile = doc.add_paragraph()
    r_mfile = p_mfile.add_run(
        "FROM llama3\n"
        "PARAMETER temperature 0.1\n"
        "PARAMETER num_ctx 8192\n"
        "SYSTEM You are a secure Oracle Procurement audit AI assistant."
    )
    r_mfile.font.name = 'Consolas'
    
    doc.add_paragraph("To build the customized procurement model, execute:")
    p_cmd = doc.add_paragraph()
    r_cmd = p_cmd.add_run("   ollama create procurement-auditor-model -f ./Modelfile")
    r_cmd.font.name = 'Consolas'
    r_cmd.font.bold = True
    
    doc.save(str(Path(__file__).parent / "Ollama3_Procurement_Tuning_Guide.docx"))
    print("Ollama3_Procurement_Tuning_Guide.docx compiled successfully.")

if __name__ == '__main__':
    create_manual()
