"""Build the self-contained report page: template.html + report.json -> rnn_sysid_report.html."""
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = (HERE / "report.json").read_text().replace("</", "<\\/")
html = (HERE / "template.html").read_text().replace("__DATA__", data).replace("__DATE__", date.today().isoformat())
(HERE / "rnn_sysid_report.html").write_text(html)
print(f"rnn_sysid_report.html: {len(html) / 1e6:.2f} MB")
