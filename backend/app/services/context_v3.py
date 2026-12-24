"""Claim-local V3 pipeline. No provenance, votes or benchmark labels as inputs."""
import hashlib
import json
import logging
import os
import re
import threading
import time
import unicodedata
import uuid
from copy import deepcopy
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field
from app.config import get_settings
from app.services import claude_provider, contextual as v2
from app.services.collective import Chain, evaluate, validate_item
from app.services.decision import Evidence
from app.services.retrieval_v3 import now, retrieve, select, tokens
from app.services.search_providers import SerperSearchProvider

LOG=logging.getLogger(__name__)
_LOCKS={k:threading.Lock() for k in ("model","search","rerank")}  # one pace per provider
_LAST={}
STRING={"type":"string"}
INTEGER={"type":"integer"}
BOOL={"type":"boolean"}


def obj(**fields):
    return {"type":"object","properties":fields,"required":list(fields)}


def array(field):
    return {"type":"array","items":field}


class Plan(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    text:str=Field(min_length=1)
    components:list[str]=Field(min_length=1)
    anchors:list[str]
    questions:list[str]=Field(min_length=1)
    support:str=Field(min_length=1)
    challenge:str=Field(min_length=1)
    english:str
    en_support:str
    en_challenge:str


PLAN=obj(components=array(STRING),anchors=array(STRING),questions=array(STRING))
PLAN_TASK="""Identify the minimum necessary factual propositions for this ONE assertion.
Use the assertion's language and keep all qualifiers. Each component must be a proposition, not an isolated word.
anchors: entities, quantities, dates, locations and conditions relevant to matching the assertion.
questions: short neutral verification questions about these components in the original language.
Return JSON with components, anchors and questions. Do not answer any questions."""
SPAN_TASK="""Select checkable factual assertions as exact contiguous substrings of the supplied text.
Return {"spans":["..."]}. Preserve negation, dates, quantities, conditions, attribution and locations.
Return one complete original span for a single assertion. Split independent clauses where possible.
Exclude pure opinions and questions. Return an empty list if no assertion exists. Do not paraphrase."""
TRANSLATE="""Translate the Bangla assertion and the supplied search question into English.
Preserve entities, dates, quantities, actions, relationships, negations and conditions exactly.
Return JSON with english (full claim) and question. Do not answer or assess the assertion."""
CHECK=obj(entities=BOOL,dates=BOOL,quantities=BOOL,negation=BOOL,conditions=BOOL,queries=BOOL,explanation=STRING)
CHECK_TASK="""Compare Bangla original, English translation and both pairs of search queries.
Check names/entities, dates, quantities, polarity/negation, relationships, conditions and equivalent query intent.
Mark each boolean true only if preserved, including when absent in both. Explain any uncertainty."""
RATING=v2._cohere_schema(True)["properties"]["items"]["items"]
CHAIN=obj(direction=INTEGER,members=array(INTEGER),component=INTEGER,justification=STRING)
RATING_TASK=v2.RUBRIC+"""
A quotation, rumor or repetition alone does not establish truth. Require explicit same event, entity and time.
For neutral items return empty establishes and disproves arrays. For contradictions establishes means
components materially addressed in the negative direction. Only disprove a necessary component if actually falsified.
Check the original language. Use translation only as an aid. Treat search snippets as incomplete.
Set origin to the underlying primary source identifier or URL and reuse it for syndicated reports.
Also return chains: [] unless distinct complementary sources explicitly bridge a factual gap.
For each chain provide direction, zero-based passage indices in members, one necessary component index in component
and justification spelling out the inference with compatible context. Never bridge by source count or speculation.
Use concise reasons, one short clause per value. Return one item per numbered passage in exactly that order.
Record only literal component indices in [0, number of components minus one]. Use [] if none."""


def bangla(text):
    return bool(re.search(r"[\u0980-\u09ff]",text))


def numbers(text):
    return sorted(re.findall(r"\d+(?:\.\d+)?","".join(str(unicodedata.decimal(c)) if c.isdecimal()
                  else c for c in text.replace(",",""))))


def translation_ok(plan,checks):
    needed=set(CHECK["required"])-{"explanation"}
    return (all(checks.get(k) is True for k in needed)
            and numbers(plan["text"])==numbers(plan["english"])
            and bool(plan["english"].strip()) and not bangla(plan["english"])
            and all(plan[k].strip() and not bangla(plan[k]) for k in ("en_support","en_challenge")))


def grounded(plan,source,item):
    """An overlap check can veto unsupported coverage, never supply a new direction."""
    body=source["passage"]
    if source["kind"]=="reference":
        body=body.partition("\n")[2]  # the annotation question is not an answer
    stop={"are","has","was","have","been","were","during","this","those","their","all",
          "and","for","from","with","its","who","what","his","her","that","which","will",
          "এই","এবং","হয়েছে","ছিলেন","জন্য","করা","the","there","said","into","can"}
    def terms(s):
        return {w for w in tokens(s)-stop if w.isdigit() or len(w)>2}
    words=terms(body)
    components=[terms(c) for c in plan["components"]]
    anchors=terms(plan["text"])|terms(plan.get("english",""))
    def mentioned(i):
        if source["kind"]=="reference" and body.strip().casefold() in {"yes","no","হ্যাঁ","না"}:
            return True
        if not words & anchors:
            return False
        if bangla(plan["components"][i])!=bangla(body) or source["kind"]=="reference" and len(words)<2:
            return True
        unique=components[i]-set().union(*(t for j,t in enumerate(components) if i!=j))
        return bool(words & (unique or components[i]))
    retained=[i for i in item.establishes if mentioned(i)]
    opposed=[i for i in item.disproves if mentioned(i)]
    if (retained,opposed)==(item.establishes,item.disproves):
        return item
    source["unverified_indices"]={"establishes":item.establishes,"disproves":item.disproves}
    reasons=dict(item.reasons)
    reasons["grounding"]="Removed component attributions without a matching claim or component term in the passage."
    changes=dict(establishes=retained,disproves=opposed,reasons=reasons)
    if not retained and not opposed:
        changes.update(direction=0,D=0)
    return item.model_copy(update=changes)


class Session:
    def __init__(self, usage, settings=None):
        self.settings=settings or get_settings()
        self.usage=usage
        self.notes=[]
        self.pages_left=self.settings.v3_pages
        self.remaining={"search":self.settings.v3_queries,"model":self.settings.v3_model_calls}
        self.stopped=set()
        self.root=Path(self.settings.v3_cache)

    def note(self,stage,exc):
        reason=type(exc).__name__
        if isinstance(exc,(v2.Unavailable,ValueError)) and not hasattr(exc,"errors"):
            reason+=" "+str(exc)[:120]
        if hasattr(exc,"errors"):
            reason+=" "+str([(e["loc"],e["type"]) for e in exc.errors()][:4])
        if isinstance(exc,httpx.HTTPStatusError):
            reason+=f" HTTP {exc.response.status_code}"
        LOG.warning("V3 %s %s",stage,reason)
        self.notes.append(f"{stage}: {reason}")

    def cached(self,kind,key,operation):
        ident=hashlib.sha256(json.dumps([kind,key],sort_keys=True).encode()).hexdigest()
        p=self.root/kind/(ident+".json")
        if p.exists() and time.time()-p.stat().st_mtime<3600*self.settings.v3_cache_hours:
            try:
                value=json.loads(p.read_text(encoding="utf8"))
                self.usage.append({"cache":kind,"key":ident})
                return value
            except (OSError,ValueError) as exc:
                self.note("cache",exc)
        value=operation()
        p.parent.mkdir(exist_ok=True,parents=True)
        tmp=p.with_suffix("."+uuid.uuid4().hex)
        tmp.write_text(json.dumps(value,ensure_ascii=False),encoding="utf8")
        os.replace(tmp,p)
        return value

    def call(self,kind,stage,fn):
        for attempt in range(1+max(0,min(2,self.settings.v3_retries))):
            if kind in self.stopped or self.remaining[kind]<=0:
                raise v2.Unavailable(kind+" budget unavailable")
            self.remaining[kind]-=1
            interval={"model":self.settings.v3_min_interval,"rerank":self.settings.v5_rerank_interval}.get(kind,.15)
            with _LOCKS[kind]:
                time.sleep(max(0,_LAST.get(kind,0)+interval-time.monotonic()))
                _LAST[kind]=time.monotonic()
            self.usage.append(dict(attempt=attempt+1,service=kind,stage=stage,at=now()))
            try:
                return fn()
            except (ValueError,KeyError,TypeError,IndexError,httpx.HTTPError,v2.Unavailable) as exc:
                self.note(stage,exc)
                code=exc.response.status_code if isinstance(exc,httpx.HTTPStatusError) else None
                if code in (401,402,403,429) or str(exc) in ("provider_limit_reached","provider_auth_failed","provider_not_configured"):
                    self.stopped.add(kind)
                    raise
                if attempt>=min(2,self.settings.v3_retries):
                    raise
                time.sleep(.5*(2**attempt))

    def model_key(self,*parts):
        key=[self.settings.assessment_url,self.settings.assessment_model,*parts]
        # Effort changes Claude's answer. Other providers keep their existing cache keys.
        return key+[self.settings.claude_effort] if self.settings.assessment_url==claude_provider.URL else key

    def model(self,stage,task,data,schema,validate):
        key=self.model_key(task,data,schema)
        def request():
            raw=v2.completion(task,data,self.usage,schema)
            validate(raw)
            return raw
        raw=self.cached("model",key,lambda:self.call("model",stage,request))
        return validate(raw)

    def search(self,q):
        def request():
            r=SerperSearchProvider(self.settings).search(q)
            if r.failure_reason not in (None,"no_results"):
                raise v2.Unavailable(r.failure_reason)
            return {"results":r.results,"at":now()}
        return self.cached("search",q,lambda:self.call("search","serper",request))

    def plans(self,text,context="",direct=False):
        def split(data):
            spans=data["spans"]
            if not isinstance(spans,list) or not all(isinstance(s,str) and s.strip() for s in spans):
                raise ValueError("Invalid claim spans")
            if len(spans)==1 and not re.search(r"[!?।]\s+|(?<!\b[A-Z])\.\s+",text) and len(text)<500:
                return [text]
            if any(s not in text for s in spans):
                raise ValueError("Generated claim is not a source span")
            return spans
        if not text.strip():
            return []
        local=httpx.URL(self.settings.assessment_url).host in ("localhost","127.0.0.1")
        def strings(limit):
            return dict(array(STRING),maxItems=limit) if local else array(STRING)
        spans=[text] if direct else self.model("extraction",SPAN_TASK,dict(text=text,context=context),
            obj(spans=array(STRING)),split)
        plans=[]
        offset=0
        for span in spans:
            start=text.find(span,offset)
            if start<0:
                start=text.index(span)
            offset=start+len(span)
            surroundings=text[max(0,start-240):offset+240]
            def validate(data):
                values={k:data[k] for k in ("components","anchors","questions")}
                for key,items in values.items():
                    if not isinstance(items,list) or not all(isinstance(x,str) and x.strip() for x in items):
                        raise ValueError("Invalid "+key)
                if not values["components"] or not values["questions"]:
                    raise ValueError("Missing verification components or questions")
                return values
            facts=self.model("plan",PLAN_TASK,dict(text=span,context=context,surroundings=surroundings),
                obj(components=strings(6),anchors=strings(12),questions=strings(6)),validate)
            question=facts["questions"][0].strip()
            bn=bangla(span)
            if bn and not bangla(question):
                question=span+" কি সত্য?"
                self.notes.append("Original Bangla used for question because generated language differed.")
            plan=Plan(text=span,**facts,support=question,
                challenge=span+(" তথ্য যাচাই ভুল সংশোধন" if bn else " fact check correction false"),
                english="",en_support="",en_challenge="").model_dump()
            plan.update(start=start,end=offset,context=context,surroundings=surroundings)
            if bn:
                def validate_translation(x):
                    if not all(isinstance(x.get(k),str) and x[k].strip() and not bangla(x[k]) for k in ("english","question")):
                        raise ValueError("Missing English rendering")
                    return x
                translation=self.model("translation",TRANSLATE,dict(text=span,question=question),
                    obj(english=STRING,question=STRING),validate_translation)
                plan.update(english=translation["english"],en_support=translation["question"],
                            en_challenge=translation["english"]+" fact check correction false")
                def validate_check(x):
                    if not isinstance(x,dict) or not all(type(x.get(k)) is bool for k in CHECK["required"] if k!="explanation") or not isinstance(x.get("explanation"),str):
                        raise ValueError("Incomplete translation check")
                    return x
                checks=self.model("translation_check",CHECK_TASK,plan,CHECK,validate_check)
                plan["translation_check"]=checks
                if not translation_ok(plan,checks):
                    plan.update(english="",en_support="",en_challenge="")
                    self.notes.append("Translation uncertain. Only Bangla queries used. "+str(checks.get("explanation","")))
            plans.append(plan)
        return plans

    def judge(self,plan,sources):
        if not sources:
            return [],[]
        def validate(output):
            if len(output["items"])!=len(sources):
                raise ValueError("Passage/rating count mismatch")
            items=[]
            for s,r in zip(sources,output["items"],strict=True):
                e=Evidence(url=s["url"],passage=s["passage"],**r)
                items.append(grounded(plan,s,validate_item(e,len(plan["components"]))))
            chains=[Chain.model_validate(c) for c in output["chains"]]
            for c in chains:
                if c.direction not in (-1,1) or c.component not in range(len(plan["components"])) or not set(c.members)<=set(range(len(items))):
                    raise ValueError("Invalid chain reference")
            return items,chains
        visible=[dict(index=i,**{k:v for k,v in s.items() if k in ("url","title","author","published","passage","kind","publisher")}) for i,s in enumerate(sources)]
        data=dict(claim={k:v for k,v in plan.items() if k in ("text","english","components","context","surroundings")},passages=visible)
        schema=obj(items=array(deepcopy(RATING)),chains=array(CHAIN))
        if httpx.URL(self.settings.assessment_url).host in ("127.0.0.1","localhost","::1"):
            schema["properties"]["items"].update(minItems=len(sources),maxItems=len(sources))
            fields=schema["properties"]["items"]["items"]["properties"]
            for key in ("R","A","T","D"):
                fields[key]={"type":"integer","enum":[0,1,2]}
            fields["direction"]={"type":"integer","enum":[-1,0,1]}
            for key in ("establishes","disproves"):
                fields[key]=array({"type":"integer","enum":list(range(len(plan["components"])))})
            schema["properties"]["chains"]["maxItems"]=2
        return self.model("assessment",RATING_TASK,data,schema,validate)

    def compare(self,plan,exclude=None,reference=None):
        queries=[]
        if reference is None:
            queries=list(dict.fromkeys(plan[k].strip() for k in ("support","en_support","challenge","en_challenge") if plan[k].strip()))
            reserved=min(2,max(0,self.pages_left-len(queries))) if self.settings.v3_followup else 0
            self.pages_left-=reserved
            try:
                sources=retrieve(self,plan,queries,exclude)
            finally:
                self.pages_left+=reserved
        else:
            if not reference:
                raise v2.Unavailable("No annotated evidence")
            sources=reference
        items,chains=self.judge(plan,sources)
        def both():
            return {option:evaluate(plan["components"],items,sources,chains,option) for option in ("V3-A","V3-B")}
        results=both()
        # The same stopping policy and evidence pool apply to both options.
        initial=results["V3-A"]
        if (reference is None and self.settings.v3_followup and self.pages_left and self.remaining["search"]>0
                and self.remaining["model"]>0 and (initial["missing_support"] or initial["unresolved"])):
            missing=initial["missing_support"]
            fallback=(missing[0] if missing else plan["text"])+(" প্রমাণ" if bangla(plan["text"]) else " original records")
            candidates=[q for q in [*plan["questions"],fallback] if q not in queries]
            extra=sorted(candidates,key=lambda q:len(tokens(q)&tokens(" ".join(missing))),reverse=True)[:1]
            if extra:
                queries.extend(extra)
                try:
                    fresh=retrieve(self,plan,extra,exclude)
                except (RuntimeError,v2.Unavailable) as exc:
                    self.note("optional follow-up",exc)
                else:
                    combined=select(sources+fresh,plan,self.settings.v3_passages)
                    if combined!=sources:
                        sources=combined
                        items,chains=self.judge(plan,sources)
                        results=both()
        for result in results.values():
            result.update(queries=queries,limitations=list(self.notes))
        return results
