from fpdf import FPDF
from fpdf.enums import XPos, YPos
import datetime
import os,glob
import matplotlib.pyplot as plt
from PIL import Image

######################
# PDF REPORT TOOL
#######################
#class to try and make a nice pdf report 
#making it so it sets up a grid that user can adjust
class HMReport(FPDF):
    def __init__(self, title="MCMC Analysis", accent_color=(74, 144, 226)):
        super().__init__()
        self.report_title = title
        self.accent_color = accent_color
        self.set_auto_page_break(auto=True, margin=20)

    #PDF setup 
    def header(self):
        if self.page_no() > 0:
            self.set_font("helvetica", "B", 10)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, f"{self.report_title}", align="R")
            self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def add_section_header(self, label, align = False):
        self.set_font("helvetica", "B", 14)
        self.set_text_color(*self.accent_color)
        if align:
            #if this is true it will keep with the current x, which means you can add headers to the left or right column locations
            self.line(self.get_x(), self.get_y(), 200, self.get_y())
        else:
            #defaults to full page space
            self.set_left_margin(10)
        
        self.cell(0, 10, label, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        self.set_draw_color(*self.accent_color)
        if align:
            #if this is true it will keep with the current x, which means you can add headers to the left or right column locations
            self.line(self.get_x(), self.get_y(), 200, self.get_y())
        else:
            #defaults to full page space
            self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def add_table(self, stats_data, width=65, 
                  outline_color = (1,1,1),
                  header_bg = (255,255,255),header_text = (50,50,50)):
        """
        This is a help function to add a table at a specfic location
        """
        with self.table(width=width, line_height=8, text_align="L",align='L') as table:

            #outline 
            self.set_draw_color(*outline_color)

            #table header
            self.set_text_color(*header_text)
            self.set_font("helvetica", "B", 10)
            self.set_fill_color(*header_bg)
            h = table.row()
            h.cell("Metric",style=None)
            h.cell("Value",style=None)

            #information text color
            self.set_text_color(1,1,1)
            self.set_font("helvetica", "", 10)
            for label, val in stats_data:
                row = table.row()
                row.cell(label)
                row.cell(str(val))

def generate_pdf_report(output_path, chain_id, run_info, stats_data, plot_paths, layout):
    pdf = HMReport(title=f"HM Report: {chain_id}")
    pdf.add_page()

    # make the initial header/title
    pdf.set_font("helvetica", "B", 22)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 15, chain_id, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(0, 5, f"Run Details: {run_info}")
    pdf.ln(5)

    # here is the updated to be more dynamic
    #takes a layout and adjust based on that
    for section in layout:
        if section.get("new_page", False):
            pdf.add_page()
        
        if "header" in section:
            pdf.add_section_header(section["header"])

        # Calculate grid widths
        #elements are what are going on each page so we always call elements for this to look at what elements you want
        elements = section.get("elements", [])
        num_cols = section.get('num_cols',len(elements)) #if num_cols is given uses that otherwise uses the number of elements for the number
        page_width = 190 # Standard A4 width minus margins
        spacing = 5
        col_width = (page_width - (spacing * (num_cols - 1))) / num_cols

        row_start_y = pdf.get_y()
        max_y_in_row = row_start_y

        #set them on the page dynamically updating as we go 
        for i,col_elements in enumerate(elements):
            curr_x = 10 + (i * (col_width + spacing))
            pdf.set_xy(curr_x, row_start_y)
            pdf.set_left_margin(curr_x)

            #another addition is to allow nested list in the config which will auto stack these items!
            if isinstance(col_elements,list):
                items = col_elements 
            else:
                items = [col_elements] #if not list just make it the one item to use

            for item in items:

                #update the y location so they don't overlap
                pdf.set_y(pdf.get_y())

                if item == "table": #add table with the give info
                    pdf.set_text_color(150,150,150)
                    pdf.add_table(stats_data, width=col_width)

                #new description tag to include descriptive text
                elif item == "description" and "text" in section:
                    pdf.set_font("helvetica", "", 10)
                    pdf.set_text_color(50, 50, 50)
                    pdf.multi_cell(col_width, 5, section["text"])

                elif item in plot_paths: #add the plots
                    img_path = plot_paths[item]
                    if os.path.exists(img_path):
                        current_y = pdf.get_y()

                        #get image dimensions for better placement on report
                        with Image.open(img_path) as img:
                            w,h = img.size
                            aspect = h/w
                            actual_h = col_width*aspect 

                        pdf.image(img_path, x=curr_x, y=current_y, w=col_width)
                        pdf.set_y(current_y + actual_h + 1)

                # Track how far down the row goes to prevent overlapping next section
                if pdf.get_y() > max_y_in_row:
                    max_y_in_row = pdf.get_y()

        # Move cursor to the bottom of the tallest element in this row
        pdf.set_y(max_y_in_row + 5)

    pdf.output(output_path)

####
# saving helpers
#####
def save_pdf_plots(fig, path):
    fig.savefig(path, dpi=300, bbox_inches='tight', transparent=False)
    plt.close(fig)
