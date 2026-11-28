"""Write matched XL timing windows and timed neighbor-list rebuild counts."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = json.loads((root / 'data/measurements.json').read_text())
with (root / 'data/paired_windows.csv').open('w', newline='') as output:
    writer = csv.writer(output)
    writer.writerow(['case', 'window', 'upstream_ms_step', 'modified_ms_step', 'paired_saving_percent', 'upstream_rebuilds', 'modified_rebuilds'])
    for case, routes in data['xl'].items():
        stock = routes['upstream']
        modified = routes['locked']
        for i, (base, new, n_base, n_new) in enumerate(zip(stock['trials_ms'], modified['trials_ms'], stock['timed_rebuilds'], modified['timed_rebuilds'], strict=True), 1):
            writer.writerow([case, i, base, new, 100 * (1 - new/base), n_base, n_new])
