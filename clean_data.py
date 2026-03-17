import csv

input_file = 'household_power_consumption.txt'

output_file = 'data/clean_household_power_consumption.csv'

with open(input_file, 'r') as infile, open(output_file, 'w', newline='') as outfile:
    writer = csv.writer(outfile)
    

    header = infile.readline().strip().split(';')
    writer.writerow(header)

    for line in infile:
        fields = line.strip().split(';')
        if '?' not in fields:
            writer.writerow(fields)

print(f"Clean CSV created at {output_file}")