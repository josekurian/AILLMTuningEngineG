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

def create_demo_guide():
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
    run_title = p_title.add_run("Oracle Procurement Cloud Model Tuning Manual")
    run_title.font.size = Pt(24)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(0x0f, 0x4c, 0x81)
    
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = p_sub.add_run("Ollama 3.0 Local Model Hyperparameter Tuning & Demo Preparation Guide")
    run_sub.font.size = Pt(12)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    
    doc.add_paragraph("\n" * 2)
    
    # Project Overview
    doc.add_heading("1. Project Overview & Business Case", level=1)
    doc.add_paragraph(
        "AILLMTuningEngineG's local Procurement module allows interns and specialists to optimize local "
        "Ollama 3.0 models (e.g., Llama 3) for private financial data operations. By tuning parameter fields "
        "like temperature and context size, the model aligns to Oracle Procurement workflows, protecting "
        "sensitive contract terms, ledger entries, and accounts payable invoices."
    )
    
    # Benefits
    doc.add_heading("2. Platform Benefits & Key Features", level=1)
    doc.add_paragraph("• 100% Data Residency: Fully offline execution prevents data compliance breaches.")
    doc.add_paragraph("• Custom Modelfile Synthesis: Automatic compiler formats Ollama parameters.")
    doc.add_paragraph("• Multi-Trial Grid Sweeps: Evaluates perplexity metrics across varying slider variables.")
    
    # Pros & Cons
    doc.add_heading("3. Pros & Cons Analysis", level=1)
    doc.add_paragraph("• Pros: Completely secure, custom stop tokens, zero api billing cost, offline execution.")
    doc.add_paragraph("• Cons: Local GPU memory (VRAM) bounds maximum context token sizes.")
    
    # Testing steps
    doc.add_heading("4. Automated & API Testing Steps", level=1)
    doc.add_paragraph("To run unit testing validations, execute the following command in the terminal:")
    p_test = doc.add_paragraph()
    r_test = p_test.add_run("   PYTHONPATH=. pytest Procurement/tests/ -v")
    r_test.font.name = 'Consolas'
    r_test.font.bold = True
    
    # Demo prep steps
    doc.add_heading("5. Demo Preparation Instructions", level=1)
    doc.add_paragraph("Follow these steps to demonstrate the platform to stakeholders:")
    doc.add_paragraph("Step 1: Open the tuning dashboard at http://localhost:8160.")
    doc.add_paragraph("Step 2: Select 'Local Ollama 3.0 - Procurement Auditor' from the model catalog.")
    doc.add_paragraph("Step 3: Modify System instructions and context length to 8192, then click 'Generate Modelfile'.")
    doc.add_paragraph("Step 4: Click 'Run Auto-Tune Grid Sweep' to simulate 5 trials and inspect the optimal perplexity score.")
    
    doc.save(str(Path(__file__).parent / "Ollama3_Procurement_Demo_Guide.docx"))
    print("Ollama3_Procurement_Demo_Guide.docx created successfully.")

if __name__ == '__main__':
    create_demo_guide()
