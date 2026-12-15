"""Build the one-page PDFs: docs_src/<name>.html (body only) + style.css -> my_submission/docs/<name>.pdf with headless
Chrome, then check that every PDF is exactly one page. Run from anywhere: python docs_src/build.py"""
import glob
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "my_submission", "docs")
CHROME = os.environ.get("CHROME", "google-chrome")
css = open(os.path.join(HERE, "style.css")).read()
bad = []
for src in sorted(glob.glob(os.path.join(HERE, "*.html"))):
    name = os.path.splitext(os.path.basename(src))[0]
    body = open(src).read()
    title = re.search(r"<h1>(.*?)</h1>", body).group(1)
    doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head>" \
          f"<body>{body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(doc)
    pdf = os.path.abspath(os.path.join(OUT, name + ".pdf"))
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    "file://" + f.name], check=True, capture_output=True)
    os.unlink(f.name)
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout)[1])
    print(f"{name:16s} {pages} page(s)")
    if pages != 1:
        bad.append(name)
sys.exit(f"over one page: {bad}" if bad else 0)
