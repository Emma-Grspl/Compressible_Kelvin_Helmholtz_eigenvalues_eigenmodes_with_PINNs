#!/usr/bin/env python3
import hashlib,json,re,subprocess
from pathlib import Path
from PIL import Image
R=Path('/Users/emma.grospellier/Documents/ARTICLE_KH');O=R/'article_assets/releases/KH_CROSS_REGIME_ARTICLE_V1_20261212';F=O/'FIGURES/comparative'
PDF_FONTS='/Users/emma.grospellier/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/bin/pdffonts'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def wr(p,s):p.write_text(s.rstrip()+'\n',encoding='utf-8')
def main():
 names=['CF01_PHYSICAL_DOMAINS','CF02_NEURAL_ATLASES','CF03_COMMON_WORKFLOW_AND_CONTINUITY','CF04_SCIENTIFIC_SUCCESS_AND_TRANSITIONS','CF05_SENSITIVITY_AND_RANDOM_MULTISTART','SF01_PARTIAL_TIMING_SCOPES'];out=[]
 for n in names:
  pdf,svg,png=(F/f'{n}.{e}' for e in ('pdf','svg','png'));info=subprocess.check_output(['pdfinfo',str(pdf)],text=True);fonts=subprocess.check_output([PDF_FONTS,str(pdf)],text=True);im=Image.open(png);sv=svg.read_text(encoding='utf-8')
  item={'asset':n,'files_exist':all(p.exists() for p in (pdf,svg,png)),'pdf_pages':int(re.search(r'Pages:\s+(\d+)',info).group(1)),'pdf_vector_font_resources':len([x for x in fonts.splitlines()[2:] if x.strip()]),'pdf_fonts_all_embedded':all(' yes ' in x for x in fonts.splitlines()[2:] if x.strip()),'pdf_subset_fonts_present':any(' yes yes ' in x for x in fonts.splitlines()[2:] if x.strip()),'svg_live_text_count':sv.count('<text'),'png_dimensions':list(im.size),'png_width_at_7p2in_dpi':im.width/7.2,'visual_inspection':'PASS_CONTACT_SHEET_2026-12-12','sha256':{'pdf':sha(pdf),'svg':sha(svg),'png':sha(png)}}
  item['pass']=item['files_exist'] and item['pdf_pages']==1 and item['pdf_fonts_all_embedded'] and item['svg_live_text_count']>0 and abs(item['png_width_at_7p2in_dpi']-320)<0.01;out.append(item)
 assert all(x['pass'] for x in out)
 qa={'schema':'KH_ARTICLE_ASSET_VISUAL_QA_V1','status':'PASS','checks':out,'notes':['Poppler-rendered contact sheet inspected: no clipping or unused title band.','PDF font resources are embedded/subset. Librsvg reports the embedded PDF face as Helvetica; SVG requests DejaVu Sans and preserves live text.','PNG width is exactly 2304 px = 7.2 in x 320 dpi.']}
 wr(O/'VALIDATION/VISUAL_QA_RESULTS.json',json.dumps(qa,indent=2,ensure_ascii=False))
 wr(O/'VALIDATION/ASSET_VALIDATION_REPORT.md','''# Asset validation report

Status: **PASS** for every non-timing figure; **PASS WITH DECLARED SCOPE LIMITATION** for SF01.

- Canonical pointwise recount assertions passed.
- Six PDFs are single-page vector outputs and Poppler rendering succeeded.
- All PDF font resources are embedded; SVG exports retain live text.
- Every PNG is 2,304 pixels wide, exactly 7.2 inches at 320 dpi.
- The Poppler contact sheet was visually inspected: panel labels, axes and annotations are legible, with no clipping or title-shaped blank band.
- SVG requests DejaVu Sans. The local librsvg PDF backend labels its embedded subset face as Helvetica; this is recorded rather than hidden and no dependency was installed.
- SF01 presents independent timing scopes and cannot be used for a cross-regime speedup.
''')
 # Record actual export font behavior in the central release style configuration.
 style=json.loads((O/'FIGURE_SOURCES/configs/STYLE.json').read_text());style['pdf_font_validation']='all resources embedded/subset';style['pdf_backend_reported_family']='Helvetica (librsvg embedded fallback)';style['svg_requested_family']='DejaVu Sans';wr(O/'FIGURE_SOURCES/configs/STYLE.json',json.dumps(style,indent=2,ensure_ascii=False,sort_keys=True))
 # Complete release manifest, excluding itself.
 lines=[]
 for p in sorted(O.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS':lines.append(f'{sha(p)}  {p.relative_to(O).as_posix()}')
 wr(O/'SHA256SUMS','\n'.join(lines))
if __name__=='__main__':main()
