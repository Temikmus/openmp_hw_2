import csv
from pathlib import Path
import matplotlib.pyplot as plt

with open('benchmark.csv', newline='') as file:
    rows = list(csv.DictReader(file))

Path('plots').mkdir(exist_ok=True)
sizes = sorted({int(row['grid_size']) for row in rows})

# Построение графиков
for column, ylabel, filename in [
    ('parallel_time', 'Время, с', 'time.png'),
    ('speedup', 'Ускорение', 'speedup.png'),
    ('efficiency', 'Эффективность, %', 'efficiency.png'),
]:
    plt.figure()
    for n in sizes:
        data = sorted((row for row in rows if int(row['grid_size']) == n),
                      key=lambda row: int(row['threads']))
        x = [int(row['threads']) for row in data]
        y = [float(row[column]) for row in data]
        plt.plot(x, y, 'o-', label=f'{n} x {n}')
    plt.xlabel('Количество потоков')
    plt.ylabel(ylabel)
    plt.xticks(sorted({int(row['threads']) for row in rows}))
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path('plots') / filename)
    plt.close()
