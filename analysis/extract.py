"""Extract numerical inputs from an existing mlip-md-accel/benchmarks/raw directory."""
import argparse
import json
from pathlib import Path

dest = Path(__file__).resolve().parents[1] / 'data' / 'measurements.json'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('raw', type=Path)
raw = parser.parse_args().raw

def read(name):
    return json.loads((raw / (name + '.json')).read_text())

data = {}
data['groups'] = read('first-layer-grouping-interface-all')['full_graph']
data['official'] = {
    f'{model}-{system}-{window}': {k: report[k] for k in ('ms_step','max_abs_efs','common_frames','steps','repeats','warmup','dt_fs','atoms','package_version','torch','ase')}
    for model in ['mace','sevennet','dpa4'] for system in ['au','cu']
    for window in ['primary','confirm'] for report in [read(f'official/{model}-{system}-{window}')]
}
data['xl'] = {}
for name in ['au17','au73','au109','cu108','cu108-repeat','cu108-48step']:
    report = read('native-yonly-' + name)
    data['xl'][name] = {mode:{k:report['results'][mode][k] for k in
        ('median_ms_step','trials_ms','timed_rebuilds','EFS_vs_XL_all_frames','EFS_vs_original_MACE_three_frames','finite_differences')}
        for mode in ['upstream','locked']}
    # The reference trajectory includes its starting state and each subsequent MD step.
    data['xl'][name]['common_frames'] = 1 + report['warmup'] + report['steps']
for name in ['grouped-md-interface','grouped-md-cu108','packed-timing','interaction-factorial-interface','interaction-factorial-cu108']:
    report = read(name)
    data[name] = {k:report[k] for k in ['median_ms_step','raw_ms_step','steps','warmup','repeats','resident_skin_A','dt_fs']}
data['second_kernel'] = {name: {k: row[k] for k in ['median_ms','forward_v2_ms','reverse_fused_v2_ms']} for name,row in read('xl-r1-forward-development')['results'].items()}
schedule = read('xl-r1-schedules-qualified')
data['second_schedule'] = {
    'steps': schedule['steps'], 'warmup': schedule['warmup'], 'repeats': schedule['repeats'],
    'routes': {name: {key: schedule['results'][name][key] for key in
                      ('forward_v2_ms', 'reverse_fused_v2_ms', 'median_ms', 'rebuilds')}
               for name in ('edgewarp2', 'edgewarp4', 'edgewarp8')}
}
data['xl_driver'] = {name: row['median_ms_step'] for name,row in read('xl-faststep-interface')['results'].items()}
data['sevennet'] = {f'{s}-{n}':read(f'seven-reverse-md-{s}-{n}')['medians'] for s in ['au','cu'] for n in [1,2]}
data['dpa4'] = {f'{s}-{n}':read(f'dpa-front-{n}-{s}')['medians'] for s in ['au','cu'] for n in ['primary','confirm']}
data['molecules'] = {f'{m}-{case}':{tag:read(f'{key}-{m}-{case}')['median_ms_step'] for tag,key in [('group','grouped'),('radial','radial-gaussian')]} for m in ['schnet','painn'] for case in ['ethanol','ethanol8']}
liquid = read('liquid-cu/report')
run_keys = ['N','T','ps','D','mean_T','seed','production_s','tested_frames','max_err_EFS','D_2_10ps','D_5_20ps','beta']
long = read('liquid-cu/continuous/report')['runs'][0]
data['liquid'] = dict(groups=liquid['groups'],runs=[{k:r[k] for k in run_keys} for r in liquid['runs']+[long]],
                       long={k:long[k] for k in run_keys+['init_s','process_body_s','equil_s','steps','dt_fs']},
                       matched=read('liquid-cu/matched-10ps')['routes'],
                       blocks=read('liquid-cu/continuous/blocks')['D_100ps_blocks'],
                       nve=next(r['benchmark']['nve_2ps'] for r in liquid['runs'] if r['benchmark']),
                       experiment={'T':[1420,1520,1620],'D':[3.70,4.50,5.20],'err':[0.06,0.07,0.10]})
data['water'] = read('interface-scan')['points']
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
