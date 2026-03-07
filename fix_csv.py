# fix_csv.py
import pandas as pd
import re

filepath = 'generated_datasets/main.csv'
output_path = 'generated_datasets/main_fixed.csv'

# Read with Python engine (more forgiving)
df = pd.read_csv(filepath, engine='python', on_bad_lines='skip')

print(f"Loaded {len(df)} rows (some may have been skipped)")

# Save with proper quoting
df.to_csv(output_path, index=False, quoting=1)  # QUOTE_ALL

print(f"Saved to {output_path}")


# cli command 
'''


python -c "
import csv

filepath = 'generated_datasets/main_fixed.csv'

with open(filepath, 'r', encoding='utf-8') as f:
    # Get header field count
    header = f.readline()
    expected_fields = len(list(csv.reader([header]))[0])
    print(f'Header has {expected_fields} fields')
    
    # Check each line
    f.seek(0)
    reader = csv.reader(f)
    
    for i, row in enumerate(reader, 1):
        if len(row) != expected_fields:
            print(f'Line {i}: has {len(row)} fields (expected {expected_fields})')
            print(f'  Row: {row[:5]}...')  # First 5 fields
            print(f'  Last fields: ...{row[-3:]}')  # Last 3 fields
            print()
            if i > 30:
                print('... stopping after 30 errors')
                break
    else:
        print('✓ All lines have correct field count (using csv.reader)')
"



'''