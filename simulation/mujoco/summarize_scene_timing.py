"""Summarize sidecar timing events without starting MuJoCo, ROS or hardware."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics


def metrics(values):
    data=sorted(values)
    if not data:
        return dict(count=0,mean_ms=None,median_ms=None,p95_ms=None,min_ms=None,max_ms=None)
    k=(len(data)-1)*.95
    i=int(k)
    p95=data[i]+(k-i)*(data[min(i+1,len(data)-1)]-data[i])
    return dict(count=len(data),mean_ms=statistics.mean(data),median_ms=statistics.median(data),
                p95_ms=p95,min_ms=data[0],max_ms=data[-1])


def source_events(group, by_source, stamps):
    """Match the bridge's float ROS seconds to exact producer stamps if unique."""
    observed=set()
    for row in group:
        approx=row.get('source_stamp_ns_approx')
        frames=row.get('source_frames',[])
        frame=frames[0] if frames else row.get('frame_id')
        if approx and frame in stamps:
            samples=stamps[frame]
            index=bisect_left(samples,approx-512)
            hits=[]
            while index<len(samples) and samples[index]<=approx+512:
                hits.append(samples[index])
                index+=1
            if len(hits)==1:
                observed.add((frame,hits[0]))
    if len(observed)==1:
        key=next(iter(observed))
        return list(by_source[key]), {'frame_id':key[0],'exact_source_stamp_ns':key[1]}
    return [], {'exact_source_stamp_ns':None,'candidates_for_join':len(observed)}


def summarize(events):
    groups=defaultdict(list)
    by_source=defaultdict(list)
    for event in events:
        if event['planning_id']:
            groups[event['planning_id']].append(event)
        if event.get('source_stamp_ns') and event.get('frame_id'):
            by_source[event['frame_id'],event['source_stamp_ns']].append(event)
    stamps=defaultdict(list)
    for frame,stamp in sorted(by_source):
        stamps[frame].append(stamp)
    traces=[]; summaries=defaultdict(lambda:defaultdict(list))
    outcomes=defaultdict(Counter); expired=defaultdict(Counter); measures=defaultdict(lambda:defaultdict(list))
    for planning_id,records in groups.items():
        records.sort(key=lambda item:(item['start_ns'],item['end_ns']))
        start=next((x for x in records if x['stage']=='planning_started'),{})
        finish=next((x for x in reversed(records) if x['stage']=='planning_finished'),{})
        experiment=start.get('experiment','gui_or_cli' if start else 'trajectory_recheck')
        result=finish.get('outcome','INCOMPLETE_OR_STANDALONE')
        outcomes[experiment][result]+=1
        validator=next((x for x in records if x['stage']=='synchronized_input_wait'),{})
        final_gates=[x for x in records if x.get('check') in ('after_candidate_preparation','before_moveit_request')]
        aged=next((x for x in records if x['stage']=='scene_age_check' and x['expired']),None)
        snapshot_hashes={x.get('snapshot_hash') or x.get('source_snapshot_hash')
                         for x in records if x.get('snapshot_hash') or x.get('source_snapshot_hash')}
        joined,match=source_events(records,by_source,stamps)
        linked_target=next((x['target_id'] for x in joined if x.get('target_id') is not None),None)
        hashes=[x for x in records if x.get('snapshot_hash') or x.get('source_snapshot_hash')]
        used_instance=validator.get('scene_id')
        proof='MATCH' if len(hashes)>=2 and len(snapshot_hashes)==1 else 'MISMATCH' if len(snapshot_hashes)>1 else 'UNAVAILABLE'
        completed_candidates=next((x for x in records if x['stage']=='T9_candidate_ranking'),{})
        if aged is not None:
            expired[experiment][aged['check']]+=1
        failure=finish.get('reason') or ''
        if 'expired' in failure.lower():
            stage='after_candidate_preparation' if 'during candidate preparation' in failure else (
                'before_moveit_request' if 'before MoveIt request' in failure else 'other')
            expired[experiment]['terminal:'+stage]+=1
        for row in records:
            stage=row['stage']
            if result=='BOUNDARY_READY_NO_ROS_TRANSPORT' and stage.startswith('T11_'):
                # The synthetic boundary deliberately stops before real transport.
                continue
            if stage in ('scene_age_check','planning_started','planning_finished','boundary_reached_without_transport'):
                continue
            summaries[experiment][stage].append(row['duration_ms'])
            if row.get('cpu_ms') is not None:
                measures[experiment][stage+'_cpu_ms'].append(row['cpu_ms'])
            if stage=='T8_candidate_collision':
                phases=row.get('per_candidate',[])
                endpoint=sum((f.get('approach_start_ns',f['end_ns'])-f['start_ns'])/1e6 for f in phases)
                approach=sum((f['end_ns']-f['approach_start_ns'])/1e6 for f in phases if 'approach_start_ns' in f)
                summaries[experiment]['T8_endpoint_part'].append(endpoint)
                summaries[experiment]['T8_approach_part'].append(approach)
            for key,value in row.get('subphases',{}).items():
                if key.endswith('_start_ns'):
                    later=[v for k,v in row['subphases'].items() if k.endswith('_ns') and v>value]
                    if later:
                        summaries[experiment]['T5_'+key.removesuffix('_start_ns') if hasattr(key,'removesuffix')
                                               else 'T5_'+key[:-9]].append((min(later)-value)/1e6)
        first=validator.get('cloud_age_s')
        if first is not None: measures[experiment]['at_snapshot_read_header_age_ms'].append(1000*first)
        if final_gates:
            gate=final_gates[-1]
            measures[experiment]['last_gate_header_age_ms'].append(gate['age_s']*1000)
            if first is not None:
                measures[experiment]['snapshot_read_to_last_gate_ms'].append((gate['age_s']-first)*1000)
            if gate['check']=='before_moveit_request':
                measures[experiment]['before_moveit_header_age_ms'].append(gate['age_s']*1000)
        dispatch=[x for x in records if x['stage']=='moveit_dispatch_enter']
        aligned=next((x for x in joined if x['stage']=='T1_camera_poll_align'),None)
        if aligned and dispatch:
            measures[experiment]['camera_host_receive_to_dispatch_ms'].append(
                (dispatch[0]['start_ns']-aligned['end_ns'])/1e6)
        for send in dispatch:
            age=send.get('source_age_s')
            if age is not None:
                measures[experiment]['dispatch_or_boundary_header_age_ms'].append(age*1000)
        reported=[x for x in records if x['stage']=='moveit_response_received']
        for response in reported:
            measures[experiment]['moveit_reported_pipeline_time_ms'].append(response['moveit_reported_planning_s']*1000)
        capture=next((x.get('source_capture_monotonic_s') for x in records
                      if x.get('source_capture_monotonic_s') is not None),None)
        if capture is None and first is not None and validator.get('validation_time_ns') is not None:
            capture=validator['validation_time_ns']/1e9-first
        requested_target=start.get('target_id')
        target_match=('UNAVAILABLE' if requested_target is None or linked_target is None else
                      'MATCH' if requested_target==linked_target else 'MISMATCH')
        traces.append(dict(planning_id=planning_id,experiment=experiment,iteration=start.get('iteration'),
                           scene_id=used_instance,**match,target_id=requested_target,producer_target_id=linked_target,
                           target_id_match=target_match,
                           source_frame_stamps=validator.get('source_stamps_ros_s'),joint_stamp_ns=validator.get('joint_stamp_ns'),
                           valid_candidates=completed_candidates.get('valid_count'),candidates=completed_candidates.get('counts'),
                           camera_receive_time_ns=None if aligned is None else aligned['end_ns'],
                           result=result,reason=finish.get('reason'),snapshot_hash_comparison=proof,
                           first_expiration_check=None if aged is None else aged['check'],
                           scenario_file_changed=finish.get('live_file_changed'),last_gate=final_gates[-1] if final_gates else None,
                           final_scene_age_s=(finish['end_ns']/1e9-capture if finish and capture is not None
                                              and not start.get('replay') else None),
                           events=records,camera_bridge_events=joined))
    for row in events:
        stage=row['stage']
        if stage.startswith(('T1_', 'T2_', 'T3_', 'T4_')) or stage in (
                'detector_processing_before_cloud','point_cloud_cache_publish'):
            summaries['sensor_and_bridge'][stage].append(row['duration_ms'])
    stage_metrics={}
    disjoint=('T5_cloud_filter','T6_scene_reconstruction','T7_candidate_generation',
              'T8_occupancy_build','T8_candidate_collision','T9_candidate_ranking')
    for experiment, stages in summaries.items():
        denominator=sum(sum(stages.get(stage,[])) for stage in disjoint)
        stage_metrics[experiment]={stage:dict(metrics(values),
                   fraction_of_measured_preparation_compute=(sum(values)/denominator if stage in disjoint and denominator
                   else None)) for stage,values in stages.items()}
    return traces,stage_metrics,{k:dict(v) for k,v in outcomes.items()},{
        k:dict(v) for k,v in expired.items()}, {k:{n:metrics(x) for n,x in v.items()} for k,v in measures.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,help='Optional statistics from independent camera and MoveIt logs')
    args=parser.parse_args()
    files=[p for x in args.events for p in sorted(x.glob('timing_*.jsonl'))]
    lines=[]
    malformed=0
    for p in files:
        for line in p.read_text().splitlines():
            try: lines.append(json.loads(line))
            except ValueError: malformed+=1
    if not lines:
        parser.error('No timing events found')
    trace,timings,outcome,expire,measures=summarize(lines)
    reference=json.loads(args.reference.read_text()) if args.reference else {}
    args.output.mkdir(parents=True,exist_ok=True)
    reports=dict(stage_timing=dict(stages=timings,observations=measures,outcomes=outcome,
                 independent_reference_logs={k:reference[k] for k in
                     ('metrics','note','historic_moveit') if k in reference},
                 phase_unavailability={'IK_per_candidate':'MoveGroup provides no IK timing',
                 'pure_ompl_from_action':'requires server logs; action planning_time is composite',
                 'thread_schedule_wait':'not observable as an independent stage'}),
                 planning_trace=dict(clocks='monotonic_ns for elapsed; ROS headers and SDK timestamps kept as metadata',
                                     malformed_input_lines=malformed,trace=trace),
                 scene_expiration=dict(ttl_s=2.,counts=expire,outcomes=outcome))
    destinations=[*(args.output/(name+'.json') for name in reports),args.output/'timing_summary.csv']
    if any(p.exists() for p in destinations):
        parser.error('Output reports already exist. Choose a new run directory.')
    for name,data in reports.items():
        (args.output/(name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    with (args.output/'timing_summary.csv').open('w',newline='') as file:
        keys=['experiment','stage','count','mean_ms','median_ms','p95_ms','min_ms','max_ms',
              'fraction_of_measured_preparation_compute']
        writer=csv.DictWriter(file,fieldnames=keys)
        writer.writeheader()
        for name, stages in timings.items():
            for stage, row in stages.items():
                writer.writerow(dict(experiment=name,stage=stage,**row))
        for name, stages in measures.items():
            for stage,row in stages.items():
                writer.writerow(dict(experiment=name,stage=stage,**row))
        for stage,row in reference.get('metrics',{}).items():
            writer.writerow(dict(experiment='independent_reference_logs',stage=stage,**row))
    print(f'Summarized {len(trace)} planning/validation IDs from {len(lines)} events')


if __name__=='__main__':
    main()
