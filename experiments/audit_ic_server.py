"""Small-market manipulation search on the server, not a substitute for proof."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace, asdict
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
from VacancyTTC import generate_instance, run_online
from ICTimingTTC import VARIANTS, appointment_batches, partition_batches


def weak_orders(m):
    for code in itertools.product(range(m),repeat=m):
        if set(code) == set(range(max(code)+1)):
            yield [[h for h in range(m) if code[h]==rank] for rank in range(max(code)+1)]


def run(instance, mechanism):
    if mechanism in VARIANTS:
        return run_online(instance,appointment_batches(instance,mechanism),'history')[0]
    return run_online(instance,partition_batches(instance,mechanism),'baseline')[0]


def audit(index):
    instance=generate_instance(4,3,[0.,.25,.5][index%3],[0.,.25,.5,.75,1.][index%5],2. if index%2 else 0.,990000+index)
    reports=list(weak_orders(3)); count=0; witnesses=[]
    for mechanism,ic in list(VARIANTS.items())+[(x,x) for x in ['aIC','dIC','SIC']]:
        truthful=run(instance,mechanism)
        for i in range(instance.n):
            a,d=instance.arrivals[i],instance.departures[i]
            points=[a+(d-a)*k for k in [.2,.4,.6,.8]]
            critical=[x for x in [.1,.2,.3,.4,.5,.6,.7,.8,.9]+instance.departures if a<x<d]
            if critical:
                selected=critical[len(critical)//2]
                points += [np.nextafter(selected,a),np.nextafter(selected,d)]
            aa=[a]+points if ic in ['aIC','SIC'] else [a]
            dd=[d]+points if ic in ['dIC','SIC'] else [d]
            for new_a,new_d in itertools.product(aa,dd):
                if not a<=new_a<new_d<=d:
                    continue
                arrivals=instance.arrivals.copy(); arrivals[i]=new_a
                departures=instance.departures.copy(); departures[i]=new_d
                for preference in reports:
                    prefs=instance.preferences.copy(); prefs[i]=preference
                    reported=replace(instance,arrivals=arrivals,departures=departures,preferences=prefs)
                    result=run(reported,mechanism)
                    count+=1
                    old_rank=int(instance.ranks[i,instance.seat_schools[truthful[i]]])
                    new_rank=int(instance.ranks[i,instance.seat_schools[result[i]]])
                    if new_rank < old_rank:
                        witnesses.append(dict(index=index,mechanism=mechanism,student=i,instance=asdict(instance),
                                              arrival=new_a,departure=new_d,preference=preference,
                                              truthful=truthful,manipulated=result,old_rank=old_rank,new_rank=new_rank))
                        return count,witnesses
    return count,witnesses


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--instances',type=int,default=40)
    parser.add_argument('--workers',type=int,default=16); parser.add_argument('--out',required=True)
    args=parser.parse_args()
    if os.name == 'nt':
        raise SystemExit('Manipulation searches run only on the server.')
    start=time.monotonic(); count=0; witnesses=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(audit,i) for i in range(args.instances)]
        for k,future in enumerate(as_completed(futures),1):
            c,w=future.result(); count+=c; witnesses.extend(w)
            print(json.dumps(dict(completed=k,instances=args.instances,deviations=count,witnesses=len(witnesses))),flush=True)
    result=dict(instances=args.instances,deviations=count,witnesses=witnesses,seconds=time.monotonic()-start,
                note='All 13 weak orders on 3 schools, combined with sampled admissible timing changes; fixed real priority. Finite search is not an IC proof.')
    Path(args.out).write_text(json.dumps(result,indent=2))
    if witnesses:
        raise SystemExit(1)


if __name__=='__main__':
    main()
