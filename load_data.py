from pathlib import Path
import json
rows = [json.loads(line) for line in (Path(__file__).parent / 'records.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
print('Records:', len(rows))
print('Fields:', ', '.join(rows[0]))
