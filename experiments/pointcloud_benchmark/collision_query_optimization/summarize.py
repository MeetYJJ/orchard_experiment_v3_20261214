"""Produce benchmark deliverables and trace every matched environmental first hit."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tarfile

import numpy as np

from data import ARCHIVE, REPORTS, digest

MODES='ABCD'
CLEARANCE=('minimum_final_obstacle_distance_m','minimum_sampled_approach_obstacle_distance_m')


def read_lines(path):
    if path.exists():
        return list(map(json.loads,path.read_text().splitlines()))
    return []


def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def csv_file(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def stats(samples):
    a=np.asarray(samples,float)
    if not len(a):
        return dict(n=0,mean=None,p50=None,p95=None,max=None,min=None)
    return dict(n=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)),
                max=float(a.max()),min=float(a.min()))


def timing_rows(data, profile_rows):
    out=[]
    per_run=[]
    for group in ('timed_frozen','archive','live'):
        group_rows=[row for row in data if row['experiment']==group]
        for mode in MODES:
            measurements={}
            for row in group_rows:
                value=row['variants'][mode]
                builds={key:v/1e6 for key,v in value.items() if key.endswith('_ns')}
                common_ms=sum(row.get(k) or 0 for k in ('read_ns','preprocess_ns','pose_generation_ns'))/1e6
                for context in ('cold','hot'):
                    query=value[context]
                    if query is None:
                        continue
                    times={key:v/1e6 for key,v in query.items() if key.endswith('_ns') and key!='candidate_ns'}
                    if context=='cold':
                        times.update(builds)
                        times['total_build_ns']=sum(builds.values())
                        times['build_plus_query_ns']=times['total_build_ns']+times['total_query_ns']
                        times['input_to_candidates_ns']=common_ms+times['build_plus_query_ns']
                        if row.get('objects'):
                            msg=row['objects']['moveit_objects_ns']/1e6
                            times['moveit_objects_ns']=msg
                            times['input_to_moveit_objects_and_candidates_ns']=times['input_to_candidates_ns']+msg
                    per_run.append(dict(experiment=group,index=row['index'],mode=mode,context=context,
                                        source_header_s=row['stamps'][0],scene_sha256=row['scene_sha256'],
                                        **{k.removesuffix('_ns')+'_ms':v for k,v in times.items()}))
                    for metric,v in times.items():
                        measurements.setdefault((context,metric),[]).append(v)
                    measurements.setdefault((context,'one_candidate_ns'),[]).extend(np.array(query['candidate_ns'])/1e6)
            for (context,metric), values in measurements.items():
                out.append(dict(experiment=group,mode=mode,context=context,metric=metric.removesuffix('_ns'),unit='ms',
                                **stats(values)))
            profile=[row for row in profile_rows if row['experiment']==group and row['mode']==mode]
            for part in ('terminal','approach'):
                sampled=[row['subphases_by_candidate_phase_ns'][part] for row in profile
                         if 'subphases_by_candidate_phase_ns' in row]
                keys=sorted({key for m in sampled for key in m})
                for key in keys:
                    out.append(dict(experiment=group,mode=mode,context='profile_'+part,metric=key,unit='ms',
                                    **stats([row.get(key,0)/1e6 for row in sampled])))
            counts=sorted({key for row in profile for key in row['counts']})
            for key in counts:
                out.append(dict(experiment=group,mode=mode,context='profile_all_candidates',metric=key,unit='rows_or_pairs',
                                **stats([row['counts'].get(key,0) for row in profile])))
    return out,per_run


def compare(run, frames):
    groups={}
    distances={}
    ranks={}
    binding_summary=Counter()
    with (run/'first_hit_provenance.jsonl').open('w') as trace:
        for frame in frames:
            group=frame['experiment']
            comparisons=groups.setdefault(group,{mode:Counter() for mode in MODES})
            values=distances.setdefault(group,{mode:{field:[] for field in (*CLEARANCE,'first_hit_obstacle_distance_m')}
                                               for mode in MODES})
            reference=frame['verdicts']['A']
            root=None
            if frame['lineage']:
                with np.load(run/'lineage'/frame['lineage']) as csr:
                    keys,ptr,rows=csr['keys'],csr['indptr'],csr['original_row']
                assert len(keys)==frame['voxel_count'] and len(rows)==len(np.unique(rows)) and ptr[-1]==len(rows)
                root={tuple(key):ordinal for ordinal,key in enumerate(keys.tolist())}
            trace_rows=[]
            for candidate in reference:
                hit=candidate['hit']
                if hit is None:
                    continue
                if hit['reason'].startswith('occupied voxel'):
                    key=tuple(np.floor(np.asarray(hit['position_world_m'])/.005).astype(int).tolist())
                    assert root is not None and key in root, (frame['scene_sha256'],key)
                    ordinal=root[key]
                    original=rows[ptr[ordinal]:ptr[ordinal+1]].tolist()
                    assert original
                    binding_summary['observed_environment_first_hits_with_original_rows']+=1
                    trace_rows.append(dict(candidate_id=candidate['candidate_id'],geom=hit['geom'],voxel_key=key,
                                           original_obstacle_rows=original))
                else:
                    binding_summary['apple_contact_first_hits_analytic_or_target_points']+=1
            trace.write(json.dumps(dict(experiment=group,index=frame['index'],scene_sha256=frame['scene_sha256'],
                                        points_origin='original observed bridge environment cloud in base_link',
                                        source_stamps=frame['stamps'], lineage=frame['lineage'], hits=trace_rows),
                                   separators=(',',':'))+'\n')
            rank_row=dict(experiment=group,index=frame['index'],source_stamp=frame['stamps'][0],
                          scene_sha256=frame['scene_sha256'],ranking=frame['rank'])
            ranks.setdefault(group,[]).append(rank_row)
            for mode in MODES:
                stat=comparisons[mode]
                current=frame['verdicts'][mode]
                r0, r1=frame['rank']['A'],frame['rank'][mode]
                stat['frames']+=1
                stat['ranking_changes']+=r0!=r1
                stat['best_candidate_changes']+=(r0[:1]!=r1[:1])
                for base, tested in zip(reference,current,strict=True):
                    assert base['candidate_id']==tested['candidate_id']
                    stat['compared_poses']+=1
                    stat[f"count_{tested['status']}"]+=1
                    stat['status_mismatch']+=base['status']!=tested['status']
                    stat['blocked_to_valid']+=base['status']!='VALID' and tested['status']=='VALID'
                    stat['valid_to_blocked']+=base['status']=='VALID' and tested['status']!='VALID'
                    stat['unknown_to_valid']+=base['status']=='UNKNOWN' and tested['status']=='VALID'
                    stat['phase_status_mismatch']+=any(base[k]!=tested[k] for k in (
                        'final_environment','final_apple','approach_environment','approach_apple','reason'))
                    first, second=base['hit'],tested['hit']
                    stat['first_hit_compared']+=first is not None or second is not None
                    stat['first_hit_geometry_mismatch']+=(first or {}).get('geom')!=(second or {}).get('geom')
                    stat['first_hit_position_mismatch']+=(first or {}).get('position_world_m')!=(second or {}).get('position_world_m')
                    stat['first_hit_reason_or_retreat_mismatch']+=any((first or {}).get(k)!=(second or {}).get(k)
                                                                      for k in ('reason','retreat_m'))
                    a={**base,'first_hit_obstacle_distance_m':(first or {}).get('obstacle_distance_m')}
                    b={**tested,'first_hit_obstacle_distance_m':(second or {}).get('obstacle_distance_m')}
                    for field in (*CLEARANCE,'first_hit_obstacle_distance_m'):
                        x,y=a[field],b[field]
                        stat['clearance_presence_mismatch']+=(x is None)!=(y is None)
                        if x is not None and y is not None:
                            values[mode][field].append(abs(x-y)*1000)
    profile_distances={group:{mode:{field:stats(values) for field,values in data.items()}
                              for mode,data in variants.items()} for group,variants in distances.items()}
    return groups,profile_distances,ranks,binding_summary


def data_checks(run, frames):
    capture=json.loads((REPORTS/'collision_provenance/frozen_capture.json').read_text())
    assert digest(capture['scene'])==capture['scene_sha256'] and digest(capture['joints'])==capture['joints_sha256']
    with tarfile.open(ARCHIVE) as arc:
        manifest=json.load(arc.extractfile('frames.json'))
        frame99=json.load(arc.extractfile('scene_099.json'))
    assert digest(frame99)==capture['scene_sha256']
    assert digest(manifest[99]['joint_sample'])==capture['joints_sha256']
    reference=read_lines(run/'historical_reference.jsonl')[0]
    old,new=reference['archived'],reference['replayed']
    historical_mismatch=sum(a!=b for a,b in zip(old,new,strict=True))
    archived=[frame for frame in frames if frame['experiment']=='archive']
    assert all(frame['stamps']==manifest[frame['index']]['source_stamps'] for frame in archived)
    assert len({frame['scene_sha256'] for frame in archived})==len(archived)
    return dict(original_archived_poses=136,historical_verdict_dictionary_mismatches=historical_mismatch,
                archive_frames=len(archived),archive_manifest_frames=len(manifest),
                archive_requestable_candidate_statuses_verified=len(archived)*136,
                frame99_same_point_cloud_and_joint_content_hash=True,frame99_scene_sha256=capture['scene_sha256'],
                historical_runtime_gui_plan='FAILED, no valid candidate scene saved')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run,out=args.run,args.output
    out.mkdir(parents=True,exist_ok=True)
    timings=read_lines(run/'timings.jsonl')
    profiled=read_lines(run/'breakdown.jsonl')
    for group, directory in (('timed_frozen','phase_split'), ('archive','archive_phase_split')):
        phase=read_lines(run/directory/'breakdown.jsonl')
        if phase:
            profiled=[row for row in profiled if row['experiment']!=group]+phase
    table,per_run=timing_rows(timings,profiled)
    csv_file(out/'timing_comparison.csv',table)
    csv_file(run/'per_run_timing.csv',per_run)
    csv_file(out/'memory_usage.csv',read_lines(run/'memory.jsonl'))
    frames=read_lines(run/'verdicts.jsonl')
    groups, distances, rankings, binding=compare(run,frames)
    details=data_checks(run,frames)
    save(out/'collision_regression.json',dict(groups=groups,dataset_checks=details,source_lineage=dict(binding),
              input_indexes='run lineage/*.npz has sorted grid integer keys, offsets, and original bridge row indices',
              physical_truth_metrics=None))
    field={}
    for group in ('timed_frozen','archive','live'):
        for mode in 'CD':
            prof=[row for row in profiled if row['experiment']==group and row['mode']==mode]
            pairs=[pair for row in prof for pair in row['lower_bound_pairs']]
            if pairs:
                field.setdefault(group,{})[mode]=dict(absolute_error_mm=stats([abs(a-b)*1000 for a,b in pairs]),
                   conservative_bound_overestimates=sum(a>b+1e-12 for a,b in pairs),
                   field_samples=sum(row['distance_field_cells'] for row in prof),
                   fallback_outside_field=sum(row['counts'].get('field_exact_fallbacks',0) for row in prof),
                   field_lookups=sum(row['counts'].get('field_queries',0) for row in prof))
    save(out/'clearance_error.json',dict(exact_output_absolute_error_mm=distances,
                                       raw_field_lower_bound=field,
                                       raw_field_never_used_to_rank_or_accept=True))
    save(out/'candidate_ranking_comparison.json',dict(definition='min endpoint and approach clearance, then TCP travel, then ID',frames=rankings))
    print('Compared',details['archive_frames'],'archived frames and 136 saved poses')
    print('Historical record differences',details['historical_verdict_dictionary_mismatches'])
    for group,data in groups.items():
        print(group, {k:{x: v[x] for x in ('compared_poses','status_mismatch','first_hit_position_mismatch','best_candidate_changes')} for k,v in data.items()})


if __name__=='__main__':
    main()
