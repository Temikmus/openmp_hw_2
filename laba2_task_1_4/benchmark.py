#!/usr/bin/env python3

import csv
import json
import math
import os
import platform
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
FIGURES=ROOT/'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# Adjustable protocol: same inputs, identical seeds, 3 repetitions.
THREADS=[1,2,4]
PI_SIZES=[200_000,2_000_000,20_000_000]
OPT_SIZES=[100_000,1_000_000,5_000_000]
REPEATS=3

# Ensure reproducible OpenMP configuration; CPU may be shared/virtualized.
env=os.environ.copy()
env['OMP_DYNAMIC']='FALSE'

def launch(binary,*args):
    raw=subprocess.check_output([str(ROOT/binary),*map(str,args),'--csv'],text=True,env=env)
    return next(csv.reader([raw.strip()]))

pi_records=[]
option_records=[]
for n in PI_SIZES:
    for p in THREADS:
        for repeat in range(REPEATS):
            fields=launch('pi_openmp',n,p,12345)
            keys=['n','threads','value','reference','absolute_error','time_total','hits','seed']
            row=dict(zip(keys,fields));row['repeat']=repeat+1
            for k in ('n','threads','hits','seed','repeat'): row[k]=int(row[k])
            for k in ('value','reference','absolute_error','time_total'): row[k]=float(row[k])
            pi_records.append(row)

for generator in ('mcg59','sobol'):
    for n in OPT_SIZES:
        for p in THREADS:
            for repeat in range(REPEATS):
                fields=launch('option_openmp',n,p,generator)
                keys=['generator','n','threads','value','reference','absolute_error',
                      'time_generator','time_compute','time_total','S0','K','r','sigma','T']
                row=dict(zip(keys,fields));row['repeat']=repeat+1
                for k in ('n','threads','repeat'): row[k]=int(row[k])
                for k in ('value','reference','absolute_error','time_generator','time_compute',
                          'time_total','S0','K','r','sigma','T'): row[k]=float(row[k])
                option_records.append(row)

def write_csv(filename,rows):
    with (RESULTS/filename).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

write_csv('pi_raw.csv',pi_records)
write_csv('option_raw.csv',option_records)

def summarize(rows,groups):
    bins=defaultdict(list)
    for row in rows: bins[tuple(row[k] for k in groups)].append(row)
    summary=[]
    for key,items in sorted(bins.items()):
        out={k:v for k,v in zip(groups,key)}
        for metric in ('time_total','time_compute','time_generator'):
            if metric in items[0]: out[metric]=statistics.median(x[metric] for x in items)
        for metric in ('value','reference','absolute_error'):
            out[metric]=statistics.median(x[metric] for x in items)
        summary.append(out)
    return summary

pi_summary=summarize(pi_records,('n','threads'))
opt_summary=summarize(option_records,('generator','n','threads'))

def add_metrics(rows,keys):
    by_id={tuple(r[k] for k in keys):r for r in rows}
    for r in rows:
        k=tuple(r[x] for x in keys)
        key_1=tuple(r[x] if x!='threads' else 1 for x in keys)
        base=by_id[key_1]
        r['speedup']=base['time_total']/r['time_total']
        r['efficiency']=r['speedup']/r['threads']
        if 'time_compute' in r:
            r['speedup_compute']=base['time_compute']/r['time_compute']
            r['efficiency_compute']=r['speedup_compute']/r['threads']

add_metrics(pi_summary,('n','threads'))
add_metrics(opt_summary,('generator','n','threads'))
write_csv('pi_summary.csv',pi_summary)
write_csv('option_summary.csv',opt_summary)

def save(name,title,xlabel,ylabel,logx=False,logy=False):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if logx: plt.xscale('log')
    if logy: plt.yscale('log')
    plt.grid(True,alpha=0.25)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES/name,dpi=155)
    plt.close()

for metric,filename,title,ylabel in [
  ('time_total','pi_time.png','Task 1: execution time','Time, s'),
  ('speedup','pi_speedup.png','Task 1: speedup','Speedup S(p)'),
  ('efficiency','pi_efficiency.png','Task 1: efficiency','Efficiency E(p)')]:
    plt.figure(figsize=(7,4.2))
    for n in PI_SIZES:
        s=sorted((r for r in pi_summary if r['n']==n),key=lambda r:r['threads'])
        plt.plot([r['threads'] for r in s],[r[metric] for r in s],marker='o',label=f'N={n:,}')
    if metric=='speedup': plt.plot(THREADS,THREADS,linestyle=':',label='ideal linear')
    if metric=='efficiency': plt.axhline(1.0,linestyle=':',label='ideal')
    plt.xticks(THREADS)
    save(filename,title,'Threads',ylabel)

plt.figure(figsize=(7,4.2))
s=sorted((r for r in pi_summary if r['threads']==1),key=lambda r:r['n'])
plt.plot([r['n'] for r in s],[r['absolute_error'] for r in s],marker='o',label='Absolute error')
plt.plot(PI_SIZES,[1/math.sqrt(n) for n in PI_SIZES],linestyle=':',label='1/sqrt(N) (reference scale)')
save('pi_accuracy.png','Task 1: absolute error vs sample count','Samples N','Absolute error',True,True)

large=max(OPT_SIZES)
for metric,filename,title,ylabel in [
  ('time_total','option_total_time.png','Task 4: total time (generation + payoff)','Time, s'),
  ('time_compute','option_compute_time.png','Task 4: parallel payoff time only','Time, s'),
  ('speedup','option_speedup.png','Task 4: total speedup','Speedup S(p)'),
  ('efficiency','option_efficiency.png','Task 4: total efficiency','Efficiency E(p)'),
  ('speedup_compute','option_compute_speedup.png','Task 4: payoff-only speedup','Speedup S(p)')]:
    plt.figure(figsize=(7,4.2))
    for gen in ('mcg59','sobol'):
        s=sorted((r for r in opt_summary if r['generator']==gen and r['n']==large),
                 key=lambda r:r['threads'])
        plt.plot([r['threads'] for r in s],[r[metric] for r in s],marker='o',label=gen)
    if 'speedup' in metric: plt.plot(THREADS,THREADS,linestyle=':',label='ideal linear')
    if 'efficiency' in metric: plt.axhline(1.0,linestyle=':',label='ideal')
    plt.xticks(THREADS)
    save(filename,title+f' (N={large:,})','Threads',ylabel)

plt.figure(figsize=(7,4.2))
for gen in ('mcg59','sobol'):
    s=sorted((r for r in opt_summary if r['generator']==gen and r['threads']==1),
             key=lambda r:r['n'])
    plt.plot([r['n'] for r in s],[max(1e-12,r['absolute_error']) for r in s],marker='o',label=gen)
save('option_accuracy.png','Task 4: error relative to Black-Scholes','Samples N','Absolute error',True,True)

plt.figure(figsize=(7,4.2))
for gen in ('mcg59','sobol'):
    s=sorted((r for r in opt_summary if r['generator']==gen and r['threads']==1),
             key=lambda r:r['n'])
    plt.plot([r['n'] for r in s],[r['time_total'] for r in s],marker='o',label=gen)
save('option_n_time.png','Task 4: time vs sample count (one thread)','Samples N','Total time, s',True,False)

metadata={'system':platform.platform(),'machine':platform.machine(),
          'cpu_count_visible':os.cpu_count(),
          'compiler':subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
          'repeat_count':REPEATS,'pi_sizes':PI_SIZES,'option_sizes':OPT_SIZES,
          'thread_counts':THREADS,
          'measurement':'median of independently timed processes; timing within C, omp_get_wtime; option time includes sequential RNG+inverse CDF and parallel payoff'}
(RESULTS/'environment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
print('Benchmark complete. System:',metadata['system'])
print('Task 1: N / p / runtime(s) / speedup / efficiency / abs.error')
for r in pi_summary:
    print(f" {r['n']:>9} {r['threads']} {r['time_total']:.5f} {r['speedup']:.2f} {r['efficiency']:.2f} {r['absolute_error']:.6f}")
print('Task 4: generator / N / p / total(s) / compute(s) / speedup / abs.error')
for r in opt_summary:
    print(f" {r['generator']:>5} {r['n']:>9} {r['threads']} {r['time_total']:.5f} {r['time_compute']:.5f} {r['speedup']:.2f} {r['absolute_error']:.6f}")
print('Figures and CSV files saved.')
