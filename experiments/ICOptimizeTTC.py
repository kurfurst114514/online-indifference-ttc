"""Timing optimization without relaxing the advertised incentive constraint.

MONOTONE school menus use the capacitated model: copies of a school are
indistinguishable to every student. An exhausted public school never reopens.
Its abandoned endowments are parked, not made available to future arrivals.
"""
from collections import Counter

import numpy as np
from ICTimingTTC import appointment_batches, partition_batches, validate_commitments
from VacancyTTC import trade, run_online


CANDIDATES = {
    'aIC': ['a_depart','a_grid20','a_grid80','a_partition5','a_partition10','a_partition20','a_partition40'],
    'dIC': ['d_arrive','d_grid20','d_grid80','d_partition'],
    'SIC': ['s_monotone','s_monotone_support','s_threshold25','s_threshold40','s_threshold50','s_threshold60','s_threshold75','s_fixed50'],
}


def schedule(instance, candidate):
    if candidate == 'a_depart':
        result=[(instance.departures[i],[i],True) for i in range(instance.n)]
    elif candidate in ['d_arrive','s_monotone','s_monotone_support']:
        result=[(instance.arrivals[i],[i],True) for i in range(instance.n)]
    elif candidate.startswith('a_grid'):
        return appointment_batches(instance,'aIC_last',int(candidate[6:]))
    elif candidate.startswith('d_grid'):
        return appointment_batches(instance,'dIC_first',int(candidate[6:]))
    elif candidate.startswith('a_partition'):
        return partition_batches(instance,'aIC',int(candidate[11:]))
    elif candidate == 'd_partition':
        return partition_batches(instance,'dIC')
    elif candidate.startswith('s_threshold'):
        return partition_batches(instance,'SIC',threshold=int(candidate[11:])/100)
    elif candidate == 's_fixed50':
        return appointment_batches(instance,'SIC_fixed1')
    else:
        raise ValueError(candidate)
    position={i:k for k,i in enumerate(instance.priority)}
    result.sort(key=lambda row:(row[0],position[row[1][0]]))
    return validate_commitments(instance,result)


def monotone_menu(instance, policy='history', audit=False, support_guard=False):
    public=set(instance.vacancies)
    parked=set()
    final={}
    history_sum=np.zeros(instance.m)
    trace=[]
    for t,group,_ in schedule(instance,'s_monotone'):
        i=group[0]
        counts=Counter(instance.seat_schools[h] for h in public)
        before=set(counts)
        if policy == 'history':
            demand=history_sum/max(1,len(final))
            dummy=sorted(public,key=lambda h:((counts[instance.seat_schools[h]]==1) if support_guard else 0,
                         demand[instance.seat_schools[h]]/(1+counts[instance.seat_schools[h]]),h))
        elif policy == 'baseline':
            dummy=sorted(public,key=lambda h:((counts[instance.seat_schools[h]]==1),-counts[instance.seat_schools[h]],h)) if support_guard else sorted(public)
        else:
            raise ValueError(policy)
        partial,remaining=trade(instance,[i],public,dummy)
        # A released original seat cannot introduce or reopen a school type.
        newly_parked={h for h in remaining if instance.seat_schools[h] not in before}
        parked.update(newly_parked)
        public=remaining-newly_parked
        final.update(partial)
        history_sum += 1./instance.ranks[i]
        assert {instance.seat_schools[h] for h in public} <= before
        assert len(public)+len(parked)==len(instance.vacancies)
        if audit:
            trace.append({'time':t,'student':i,'menu_before':sorted(before),
                          'menu_after':sorted({instance.seat_schools[h] for h in public}),
                          'assigned':partial[i],'newly_parked':sorted(newly_parked)})
    assert len(final)==instance.n and len(set(final.values()))==instance.n
    assert set(final.values()).isdisjoint(public|parked)
    assert public.isdisjoint(parked)
    assert all(instance.ranks[i,instance.seat_schools[h]] <= instance.ranks[i,instance.seat_schools[instance.endowments[i]]]
               for i,h in final.items())
    return final, {'trace':trace,'parked_seats':len(parked),'active_public_seats':len(public)}


def run_candidate(instance, candidate, policy='history'):
    if candidate in ['s_monotone','s_monotone_support']:
        matching,metadata=monotone_menu(instance,policy,support_guard=candidate=='s_monotone_support')
    else:
        matching,_=run_online(instance,schedule(instance,candidate),policy)
        metadata={'parked_seats':0,'active_public_seats':len(instance.vacancies)}
    commitments=schedule(instance,candidate)
    trading=[g for _,g,run in commitments if run]
    fallback=[i for _,g,run in commitments if not run for i in g]
    metadata.update(participation=sum(map(len,trading))/instance.n,
                    batches=len(trading),mean_batch=sum(map(len,trading))/len(trading) if trading else 0.,
                    fallback_weight=sum(int(instance.ranks[i,instance.seat_schools[instance.endowments[i]]]) for i in fallback),
                    changed_schools=sum(instance.seat_schools[matching[i]]!=instance.seat_schools[instance.endowments[i]] for i in range(instance.n))/instance.n)
    return matching,metadata
