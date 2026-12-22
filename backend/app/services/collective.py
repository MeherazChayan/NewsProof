"""Two deterministic assessments over the same validated evidence."""
from difflib import SequenceMatcher
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from app.services.decision import Evidence, label


class Chain(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    direction: StrictInt
    members: list[StrictInt] = Field(min_length=2)
    component: StrictInt
    justification: str = Field(min_length=12)


def validate_item(e: Evidence, count: int):
    if not all(e.reasons.get(k,"").strip() for k in ("R","A","T","D","direction")):
        raise ValueError("Missing rating rationale")
    if any(i not in range(count) for i in e.establishes+e.disproves):
        raise ValueError("Component index out of range")
    if e.direction != -1 and e.disproves:
        raise ValueError("Only contrary evidence can disprove")
    if e.direction == 0 and e.establishes:
        raise ValueError("Neutral item cannot establish a component")
    return e


def similar(a,b):
    a,b = (" ".join(t.casefold().split()) for t in (a,b))
    return a==b or SequenceMatcher(None,a,b,autojunk=False).ratio()>=.9


def evaluate(components, items, sources, chains=(), option="V3-A"):
    if option not in ("V3-A","V3-B") or not components:
        raise ValueError("Invalid architecture or empty assertion")
    keep, duplicates, origins = [], [], set()
    for i,(e,s) in enumerate(zip(items,sources,strict=True)):
        validate_item(e,len(components))
        if (e.url,e.passage)!=(s["url"],s["passage"]):
            raise ValueError("Passage binding mismatch")
        origin = e.origin.strip().casefold().rstrip("/")
        if origin in ("unknown","unavailable","n/a",""):
            origin=e.url.casefold().rstrip("/")
        if origin in origins or any(similar(e.passage,items[j].passage) for j in keep):
            duplicates.append(i)
            continue
        origins.add(origin)
        keep.append(i)
    required=set(range(len(components)))
    eligible={i for i in keep if all(v>=1 for v in (items[i].R,items[i].A,items[i].T,items[i].D))}
    traceable={i for i in eligible if sources[i]["kind"] in ("page","reference")
               and urlsplit(items[i].url).scheme in ("http","https") and urlsplit(items[i].url).hostname}
    # Search excerpts may suggest a relationship but never settle it by themselves.
    conclusive={i for i in traceable if items[i].A==items[i].T==items[i].D==2
                and (option=="V3-B" or items[i].R==2)}
    coverage={1:set(),-1:set()}
    for i in conclusive:
        e=items[i]
        if e.direction==1:
            coverage[1].update(e.establishes)
        elif e.direction==-1:
            coverage[-1].update(e.disproves)
    accepted=[]
    if option=="V3-B":
        for chain in chains:
            ids=set(chain.members)
            d,k=chain.direction,chain.component
            if d not in (-1,1) or k not in required or not ids<=set(range(len(items))):
                raise ValueError("Invalid chain reference")
            if len(ids)!=len(chain.members) or not ids<=traceable:
                continue
            group=[items[i] for i in ids]
            if not all(e.direction==d and e.A==e.T==2 and e.establishes for e in group):
                continue
            if len({urlsplit(e.url).hostname for e in group})<2:
                continue
            # Require a direct anchor and a distinct bridging fact. Repetition cannot fill a gap.
            if not any(e.D==2 and e.R==2 for e in group):
                continue
            if len({tuple(sorted(e.establishes)) for e in group})<2:
                continue
            if not any(k in (e.establishes if d==1 else e.disproves) for e in group):
                continue
            coverage[d].add(k)
            accepted.append(chain.model_dump())
    def strength(d):
        if (d==1 and coverage[1]==required) or (d==-1 and coverage[-1]):
            return 2
        return int(any(items[i].direction==d and (items[i].establishes or items[i].disproves)
                       for i in eligible))
    plus,minus=strength(1),strength(-1)
    evidence=[]
    for i in keep:
        E=items[i].model_dump()
        if option=="V3-B":
            E.pop("Q")
            E["G"]=int(i in eligible)
        evidence.append({**sources[i],**E,"item_id":i})
    return dict(architecture=option,S_plus=plus,S_minus=minus,label=label(plus,minus),
                missing_support=[components[i] for i in sorted(required-coverage[1])],
                disproved=[components[i] for i in sorted(coverage[-1])],chains=accepted,
                duplicates_removed=duplicates,evidence=evidence,
                unresolved=bool(plus and minus and min(plus,minus)<2))
