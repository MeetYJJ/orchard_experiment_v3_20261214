"""Randomized A/B/C/D cold-build, warm-query and frame-paired evaluation."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch
from dataclasses import asdict

import numpy as np

from data import SceneBuilder, history, live_observations, source_rows, ARCHIVE, BENCH
from kernels import Metrics, build
import grasp_cloud_collision as production

sys.path.insert(0,str(BENCH/'scripts'))
from common import exact_frame, frames

MODES = ('A','B','C','D')


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',',':'))


def append(path, value):
    with path.open('a') as stream:
        stream.write(dumps(value)+'\n')


def evaluate(detector, inputs, metrics=None):
    started = perf_counter_ns()
    results, terminal, approach, samples = [], 0, 0, []
    for pose in inputs.poses:
        stage = {}
        if metrics is not None:
            metrics.pose_stage = stage
        before = perf_counter_ns()
        verdict = detector.evaluate(pose,phase_timing=stage)
        end = perf_counter_ns()
        boundary = stage.get('approach_start_ns',end)
        terminal += boundary-before
        approach += end-boundary
        samples.append(end-before)
        results.append(verdict)
    elapsed = perf_counter_ns()-started
    return results, dict(total_query_ns=elapsed, terminal_ns=terminal, approach_ns=approach, candidate_ns=samples)


def verdicts_serialized(verdicts):
    return [asdict(verdict) for verdict in verdicts]


def rank(verdicts, inputs):
    scored=[]
    for pose, record in zip(inputs.poses, verdicts):
        if record.status == 'VALID':
            gap=min(record.minimum_final_obstacle_distance_m,record.minimum_sampled_approach_obstacle_distance_m)
            scored.append((-gap,float(np.linalg.norm(inputs.tcp-pose.tcp_world_m)),pose.id))
    return [candidate for _,_,candidate in sorted(scored)]


def profile(inputs, mode):
    metrics = Metrics()
    detector, setup = build(inputs,mode,metrics)
    for name in ('distance','sampled_distance'):
        original = getattr(detector.map,name)
        def measured(*args, function=original, **kwargs):
            start=perf_counter_ns()
            result=function(*args,**kwargs)
            metrics.record('nearest_query_inclusive',start)
            return result
        setattr(detector.map,name,measured)
    constructor = production.Verdict
    def classify(*args,**kwargs):
        started=perf_counter_ns()
        result=constructor(*args,**kwargs)
        metrics.record('verdict_construction',started)
        return result
    with patch.object(production,'Verdict',classify):
        verdicts, times=evaluate(detector,inputs,metrics)
    return verdicts, dict(build=setup,**times,subphases_ns=dict(metrics.times),counts=dict(metrics.counts),
                          subphases_by_candidate_phase_ns=metrics.phase_times,
                          lower_bound_pairs=metrics.field_comparisons,
                          distance_field_cells=len(detector.map.field.samples) if detector.map.field else 0)


def restore_map(inputs, expected):
    data = source_rows(inputs)
    np.testing.assert_array_equal((data[0]+.5)*inputs.config.voxel_m,expected)
    return data


def compare_geometry(inputs, variants):
    reference = variants['A']
    for label,detector in variants.items():
        np.testing.assert_array_equal(detector.map.voxels, reference.map.voxels)
        np.testing.assert_array_equal(detector.map.points, reference.map.points)
        assert detector.map.half == reference.map.half
        assert detector.step == reference.step and detector.config == reference.config
        np.testing.assert_array_equal(detector.offsets, reference.offsets)
        for first,second in zip(detector.boxes, inputs.boxes):
            assert first is second


def measure_frame(output, experiment, index, inputs, read_ns, rng, *, warm_query=False, expected=None,
                  profile_frame=False, build_lineage=False, objects=None, age=None):
    order=list(MODES)
    rng.shuffle(order)
    results, detectors, records = {}, {}, {}
    for mode in order:
        d, setup = build(inputs,mode)
        detectors[mode] = d
        verdicts, cold=evaluate(d,inputs)
        results[mode] = verdicts
        if warm_query:
            warm_verdicts,hot=evaluate(d,inputs)
            assert verdicts_serialized(verdicts)==verdicts_serialized(warm_verdicts)
        else:
            hot=None
        records[mode]=dict(**setup,cold=cold,hot=hot)
    compare_geometry(inputs,detectors)
    base=verdicts_serialized(results['A'])
    if expected is not None:
        assert expected == [verdict['status'] for verdict in base], f'Historical frame status drift {index}'
    if build_lineage:
        keys, ptr, original=restore_map(inputs,detectors['A'].map.voxels)
        name=f'{experiment}_{index:03d}.npz'
        np.savez_compressed(output/'lineage'/name, keys=keys, indptr=ptr, original_row=original)
    else:
        name=None
    payload=dict(experiment=experiment,index=index,order=order,scene_sha256=inputs.scene_sha256,
                 stamps=inputs.source_stamps,joint_stamp_ns=inputs.joint_stamp_ns, age_at_read_s=age,
                 obstacle_rows=len(inputs.obstacles),voxel_count=len(detectors['A'].map.voxels),read_ns=read_ns,
                 preprocess_ns=inputs.preprocess_ns,pose_generation_ns=inputs.generated_pose_ns,
                 lineage=name,objects=objects,variants=records)
    append(output/'timings.jsonl',payload)
    if experiment!='timed_frozen' or index==0:
        append(output/'verdicts.jsonl',dict(experiment=experiment,index=index,scene_sha256=inputs.scene_sha256,
                                           stamps=inputs.source_stamps,voxel_count=payload['voxel_count'],lineage=name,
                                           verdicts={mode:verdicts_serialized(result) for mode,result in results.items()},
                                           rank={mode:rank(result,inputs) for mode,result in results.items()}))
    if profile_frame:
        for mode in order:
            profiled, clocks=profile(inputs,mode)
            assert verdicts_serialized(profiled)==verdicts_serialized(results[mode]),(mode,'profile parity')
            append(output/'breakdown.jsonl',dict(experiment=experiment,index=index,mode=mode,**clocks))
    return base


def memory(output, mode):
    import tracemalloc
    def rss_kib():
        resident_pages = int(Path('/proc/self/statm').read_text().split()[1])
        return resident_pages * os.sysconf('SC_PAGE_SIZE') // 1024

    scene, poses, _, config, _ = history()
    first = SceneBuilder().prepare(scene,poses=poses,config=config)
    prepared = rss_kib()
    initial_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    detector, _ = build(first,mode)
    after_build=rss_kib()
    evaluate(detector,first)
    _, trace_max=tracemalloc.get_traced_memory()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    append(output/'memory.jsonl',dict(mode=mode,rss_peak_kib=peak,prepared_process_rss_peak_kib=initial_rss,
                                      rss_prepared_kib=prepared,rss_after_index_kib=after_build,
                                      rss_after_query_kib=rss_kib(),
                                      high_water_increment_kib=peak-initial_rss,trace_peak_bytes=trace_max))


def historical(output, rng, reps):
    scene, poses, saved, config, read_ns=history()
    inputs=SceneBuilder().prepare(scene,poses=poses,config=config)
    for i in range(3):
        modes=list(MODES)
        rng.shuffle(modes)
        for mode in modes:
            detector,_=build(inputs,mode)
            evaluate(detector,inputs)
        print('warmup',i,modes,flush=True)
    for i in range(reps):
        baseline=measure_frame(output,'timed_frozen',i,inputs,read_ns,rng,warm_query=True,
                               expected=[row['status'] for row in saved],profile_frame=i<6,build_lineage=i==0)
        if i==0:
            append(output/'historical_reference.jsonl',dict(stamps=inputs.source_stamps,
                                                           archived=saved,replayed=baseline))
        print('frozen',i+1,'of',reps,flush=True)


def terminal_profiles(output, rng, repeats):
    scene, poses, _, config, _=history()
    inputs=SceneBuilder().prepare(scene,poses=poses,config=config)
    reference, _=evaluate(build(inputs,'A')[0],inputs)
    for index in range(repeats):
        order=list(MODES)
        rng.shuffle(order)
        for mode in order:
            measured, clocks=profile(inputs,mode)
            assert verdicts_serialized(measured)==verdicts_serialized(reference)
            append(output/'breakdown.jsonl',dict(experiment='timed_frozen',index=index,mode=mode,**clocks))
        print('terminal profile',index+1,'of',repeats,flush=True)


def archived_terminal_profiles(output, rng):
    builder=SceneBuilder()
    for index, metadata, snapshot in frames(ARCHIVE):
        if index not in (0,19,39,59,79,99):
            continue
        exact_frame(snapshot,metadata)
        inputs=builder.prepare(snapshot,joints=metadata['joint_sample'])
        reference, _=evaluate(build(inputs,'A')[0],inputs)
        order=list(MODES)
        rng.shuffle(order)
        for mode in order:
            measured, clocks=profile(inputs,mode)
            assert verdicts_serialized(measured)==verdicts_serialized(reference)
            append(output/'breakdown.jsonl',dict(experiment='archive',index=index,mode=mode,**clocks))
        print('archived terminal profile',index,flush=True)


def archive_frames(output, rng, limit):
    b=SceneBuilder()
    previous=BENCH/'runs/production_pcl_20261209_203337_XNHg/frozen_frames.jsonl'
    known={row['frame']:row for row in map(json.loads,previous.read_text().splitlines())}
    stream=iter(frames(ARCHIVE))
    with object_probe() as construct_objects:
        for _ in range(limit):
            started=perf_counter_ns()
            index, metadata, snapshot=next(stream)
            read=perf_counter_ns()-started
            exact_frame(snapshot,metadata)
            inputs=b.prepare(snapshot,joints=metadata['joint_sample'])
            saved=known[index]
            assert snapshot['source_stamps']==saved['source_stamps']
            objects=construct_objects(inputs) if index in (0,19,39,59,79,99) else None
            measure_frame(output,'archive',index,inputs,read,rng,expected=saved['pcl_status'],
                          profile_frame=index in (0,19,39,59,79,99),build_lineage=True,objects=objects)
            print('archive',index+1,'of',limit,flush=True)


@contextmanager
def object_probe():
    helper=Path(__file__).with_name('moveit_boxes.py')
    with subprocess.Popen(['/usr/bin/python3',str(helper)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')) as worker:
        def measure(inputs):
            worker.stdin.write(dumps(inputs.payload)+'\n')
            worker.stdin.flush()
            raw=worker.stdout.readline()
            if not raw:
                raise RuntimeError('MoveIt message builder exited')
            return json.loads(raw)
        try:
            yield measure
        finally:
            worker.stdin.close()


def live(output, rng, limit):
    b=SceneBuilder()
    with object_probe() as construct_objects:
        for index,(snapshot,joints,read,age) in enumerate(live_observations(limit)):
            inputs=b.prepare(snapshot,joints=joints)
            objects=construct_objects(inputs)
            measure_frame(output,'live',index,inputs,read,rng,objects=objects,age=age,
                          profile_frame=index<3,build_lineage=True)
            print('live',index+1,'of',limit,inputs.source_stamps,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',choices=('history','archive','live','memory','profile','profile_archive'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--count',type=int)
    parser.add_argument('--mode',choices=MODES)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'lineage').mkdir(exist_ok=True)
    rng=random.Random(193)
    if args.experiment=='history':
        historical(args.output,rng,args.count or 30)
    elif args.experiment=='archive':
        archive_frames(args.output,rng,args.count or 100)
    elif args.experiment=='live':
        live(args.output,rng,args.count or 8)
    elif args.experiment=='profile':
        terminal_profiles(args.output,rng,args.count or 6)
    elif args.experiment=='profile_archive':
        archived_terminal_profiles(args.output,rng)
    else:
        memory(args.output,args.mode)
