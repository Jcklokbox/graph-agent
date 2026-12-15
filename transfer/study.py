"""One study = one fixed plan, clean sources, independent lives, matched evaluators."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from math import sqrt
import gzip
import json
import os
from pathlib import Path
import platform
from statistics import fmean, variance
from time import process_time, monotonic

from context.confirm import intervention
from context.table import Notebook
from graph_agent.routes import ContextAgent

from transfer.geometry import Geometry
from transfer.flip import Flip, verify_flip
from transfer.anchor import AnchorRace, GroundRace
from transfer.notation import MarkRace, RewriteRace
from transfer.investigate import ArmAge, EdgeAge, LoopAge, ReachAge
from transfer.grove import Grove, AREAS as GROVE_AREAS, LAWS, FIELDS as GROVE_FIELDS, verify_grove
from transfer.parts import CurrentMarker, LocalPast, BeforeReading
from transfer.challenge import BASELINES, PLANNING, Challenge
from transfer.twobills import TwoBills, TwoImmediate
from transfer.reply import Loan, Reply, LocalReply, LastReply
from transfer.branches import Branches, verify_branches, LAWS as BRANCH_LAWS, FIELDS as BRANCH_FIELDS
from transfer.vow import Vow, PrivateVow, LastVow, Neighborhood
from transfer.crown import Crown,Ordinal,CrownHold,OrdinalHold,SingleCrown
from transfer.stock import Stock,LAWS as STKLAWS,FIELDS as STKFIELDS
from transfer.rotation import Rotation, LAWS as ROTALAWS, FIELDS as ROTAFIELDS
from transfer.carry import Hold, HoldNow, HoldNext
from transfer.induct import DirectOrder, Induct, ReuseQuestion, Dictate
from transfer.receivable import Invoice,PrivateInvoice,CopyInvoice,Longer,Clerk as ReceiptClerk,PrivateClerk
from transfer.bargain import Bargain,verify_bargain,PLAN as BARGAIN_FAMILY
from transfer.subset import TwoSides,ThreeSides,OneTable,ShortTable
from transfer.correction import Revise,Retreat,Wait,Horizon
from transfer.menu import Menu,Footnote,Cautious
from transfer.letter import Read,Brief,Sift,Cheerful,Untaxed,Timed
from transfer.lagmark import LagMark,LastMark
from transfer.mail import Mail,verify_mail,PLAN as MAIL_FAMILY
from transfer.desk import Window,Teller
from transfer.reroute import Reroute,Silence
from transfer.cleared import Cleared,Persuaded,Uncertain
from transfer.harbor import Harbor,PLAN as HARBOR_FAMILY
from transfer.debate import Debate,Opinion,Nominal
from transfer.stipend import Stipend,paired as verify_stipend,PLAN as STIPEND_FAMILY
from transfer.debate import Centered,CenteredDebate
from transfer.chime import Chime,paired as verify_chime,PLAN as CHIME_FAMILY
from transfer.duet import Open,Duet,Ordinary,Balance,Purse
from transfer.exchangeback import ExchangeBack,paired as verify_exchangeback,PLAN as EXCHANGEBACK_FAMILY
from transfer.splice import Splice,PLAN as SPLICE_FAMILY,paired as verify_splice
from transfer.passage import Passage,PLAN as PASSAGE_FAMILY
from transfer.pruning import PLAN as PRUNING_FAMILY
from transfer.renovate import Renovate,PLAN as RENOVATE_FAMILY,paired as verify_renovate
from transfer.agency import Agency,PLAN as AGENCY_FAMILY
from transfer.encoded import Encoded,PLAN as ENCODED_FAMILY
from transfer.switchboard import Switchboard,paired as verify_switchboard,PLAN as SWITCHBOARD_FAMILY
from transfer.pivot import Pivot as PivotWorld,paired as verify_pivot,PLAN as PIVOT_FAMILY
from transfer.lesson import Lesson,paired as verify_lesson,PLAN as LESSON_FAMILY
from transfer.invite import Invite,paired as verify_invite,PLAN as INVITE_FAMILY
from transfer.prospect import Prospect,Snapshot,Pocket
from transfer.meeting import Meet,CashOnly,DirectMeet
from transfer.joint import Joint,JointFresh,JointLinear
from transfer.coherent import Coherent,LongList,FlexibleList
from transfer.limited import LocalPrice
from transfer.relative import Scope,PerCase
from transfer.reassign import Borrow,ExchangeOnly,AtTill
from transfer.brief import ShortMemory,ShortTrial
from transfer.contradiction import Amendment,LastVotes
from transfer.forkprice import ForkPrice,ForkFree
from transfer.overlay import Override,LogOverride
from transfer.visible import Preview,Cheap
from transfer.encoded import Wire
from transfer.passage import Crossover
from transfer.blend import Priority,Insist
from transfer.agency import Reach
from transfer.nearmap import NearMap
from transfer.pruning import AllReach,AllNear
from transfer.admission import PLAN as ADMISSION,Admit
from transfer.tide import Tide,paired as verify_tide,PLAN as TIDE_FAMILY
from transfer.recast import Recast,PLAN as RECAST_FAMILY
from transfer.retarget import Retarget,Directory
from transfer.recall import Recall,PLAN as RECALL_FAMILY
from transfer.arrival import Arrival,PLAN as RETURN_FAMILY
from transfer.reserve import Reserve,Yesterday
from transfer.tour import Tour,PLAN as TOUR_FAMILY,verify_tour
from transfer.spread import Spread,PLAN as SPREAD_FAMILY,verify_spread
from transfer.rankquote import Ranked
from transfer.freight import Freight,Express,Recurrent,Plain as PlainFreight,Unchecked,Toll as TollFreight
from transfer.rekey import Refile,Serial,NextKey
from transfer.exchange import Exchange,crossed as check_exchange,PLAN as EXCHANGE_FAMILY
from transfer.quotes import Clerk,Alone,Timer,Counter as ClerkCounter
from transfer.postal import Postal,Envelope,Clock,Present
from transfer.postmark import Postmark,PLAN as POSTMARK_FAMILY,verify_postmark
from transfer.form import Formed,Lean,Address,Matched,Hard,FlatKey
from transfer.repeat import Repeat,release as repeat_release
from transfer.screened import Screened,release as screened_release
from transfer.together import Together,ShortBook,NoNext,OldCoin,JustNow
from transfer.closure import AllRows,SomeRows
from transfer.forecast import Forecast,Average
from transfer.mosaic import Mosaic,verify_mosaic,PLAN as MOSAIC_FAMILY
from transfer.fragments import Fragments,SmallFragments,FlatFragments,DeepCounts
from transfer.spark import Spark,verify_spark,PLAN as SPARK_FAMILY
from transfer.counted import Counted
from transfer.risk import Margin,Alarm,Frugal,Greedy
from transfer.junction import Junction,verify_junction,PLAN as JUNCTION_FAMILY
from transfer.circuit import Circuit,Neighbor,Conditional,Reconciled
from transfer.sluice import Sluice,verify_sluice,PLAN as SLUICE_FAMILY
from transfer.wake import AllBids,Wake,Shortcut,OnlyNext,Voucher
from transfer.pulse import Pulse,verify_pulse,PLAN as PULSE_FAMILY
from transfer.lagbook import LagBook,OneLag
from transfer.union import Union,verify_union,PLAN as QUESTIONS
from transfer.agreement import Concord,Parallel,Totals
from transfer.ballot import Ballot,SharedAnswer,PrivateBallot
from transfer.compact import FoldedCarrier,FoldedBearer
from transfer.market import Market, check_market, CONFIG as TRADE
from transfer.bearer import Bearer, Carrier
from transfer.current import Current,Resident,PersistentLoan,Adjacent,CurrentRaw
from transfer.swap import Swap, verify_swap, FIELDS as SWAP_FIELDS
from transfer.stamp import Stamp, NoSlip, NoEarly
from transfer.parcel import Parcel, LAWS as PARCEL_LAWS, FIELDS as PARCEL_FIELDS
from transfer.weave import Weave, SeparateVisits, NoFuture
from transfer.seasons import Seasons, FIELDS as SEASON_FIELDS
from transfer.weather import PlainAge, WeatherArm, WeatherEdge
from transfer.yoke import Yoke, FIELDS as YOKE_FIELDS
from transfer.orchard import Orchard, FIELDS as ORCHARD_FIELDS, verify_orchard
from transfer.sequence import Flat, Here, There, Path as PathTable, Options
from transfer.gate import Gate, FIELDS as GATE_FIELDS, verify_gate
from transfer.binding import JoinedRace, BindingRace, DissentRace, TollRace
from transfer.cross import Cross, FIELDS as CROSS_FIELDS
from transfer.race import Race, WideRace, MixedRace
from transfer.shelves import Shelves, AREAS, FIELDS as SHELF_FIELDS, verify_pairs
from transfer.bridge import Bridge, Veil
from transfer.facets import Compressed, Marginal, Combined
from transfer.world import Mirror
from transfer.direct import Immediate, Pool, Tender
from occasion.relay import Projections
from transfer.yard import Yard, TOPLINE, CALENDAR, full_release
from transfer.cells import Separate, SeparateRecent, SeparateFresh, MutualLedger, MutualRecent, MutualFresh
from transfer.cycle import Cycle, METRICS
from transfer.fading import RecentRules, RecentPrices, RecentBoth
from transfer.quotient import Fiber, Pivot, Fresh, Patient, PatientFresh
from transfer.sketch import Sketch, Total
from transfer.reprice import Align, Discount, Reprice, Renew, Rebuild

# The roster and generator name are fixed *before* opening a study.
METHODS = {"context": ContextAgent, "single": ContextAgent, "book": Notebook, "shape": Geometry}
PILOT = dict(namespace="reflect:open:pilot", areas=("reed","clay","dune"), calendars=(0,1),
             tasks=("early","destination"), laws=("still","free","here","joint"),
             methods=("context","single","book","shape"), probes=("context","single","book","shape"))
METHODS.update(compress=Compressed, marginal=Marginal, combined=Combined)
SCREEN = dict(PILOT, methods=("compress","marginal","combined"), probes=("combined",))
METHODS.update(sketch=Sketch, total=Total)
FOLIO = dict(PILOT, methods=("combined","book","sketch","total"), probes=("sketch","total"),
             tasks=("early","destination","approach","lure"))
METHODS.update(align=Align, discount=Discount, reprice=Reprice, renew=Renew, rebuild=Rebuild)
FACTOR = dict(FOLIO, methods=("sketch","discount","renew","align","reprice","rebuild"), probes=())
METHODS.update(fiber=Fiber, fresh=Fresh, pivot=Pivot)
CODES = dict(namespace="reflect:open:codes-1", areas=PILOT["areas"], calendars=tuple(range(4)),
             tasks=("early","lure"),
             laws=tuple(f"{c}_{r}" for c in ("axis","woven") for r in PILOT["laws"])+("twist_free","twist_joint"),
             methods=("reprice","rebuild","combined","pivot","fiber","fresh"), probes=("fiber",))
METHODS.update(patient=Patient, patientfresh=PatientFresh)
PATIENCE = dict(CODES, methods=("fiber","patient","patientfresh"), probes=("patient",))
METHODS.update(rules=RecentRules, prices=RecentPrices, both=RecentBoth)
CYCLE = dict(namespace="reflect:open:cycle-1", areas=PILOT["areas"], calendars=(0,1), tasks=("early","lure"),
             domain="cycle", fields=METRICS, laws=("axis_free_joint","axis_joint_free"),
             methods=("patient","patientfresh","combined","prices","rules","both"), probes=())
METHODS.update(separate=Separate, sideage=SeparateRecent, sidefresh=SeparateFresh,
               mutual=MutualLedger, mutualage=MutualRecent, mutualfresh=MutualFresh)
CELLS = dict(CYCLE, methods=("patient","patientfresh","separate","sideage","sidefresh","mutual","mutualage","mutualfresh"))
REFERENCE = ("context","main","patient","patientfresh","both","mutualage","mutualfresh")
YARD = dict(namespace="first",areas=("set",),calendars=tuple(range(12)),tasks=("field",),laws=("open",),
            methods=(*REFERENCE,"two"),probes=(),domain="yard",fields=TOPLINE)
SERVICES = dict(YARD,namespace="open:relay-260",areas=PILOT["areas"],calendars=(260,261),tasks=("relay",),
                methods=(*REFERENCE,"books"),fields=CALENDAR)
METHODS.update(exact=Immediate, pool=Pool, projection=Projections, tender=Tender)
DIRECT = dict(SERVICES,methods=("context","mutualfresh","exact","pool","projection","tender"))
METHODS.update(bridge=Bridge,veil=Veil)
BRIDGE = dict(CODES, calendars=PILOT["calendars"],
              laws=("axis_still","axis_free","axis_here","axis_joint","woven_joint"),
              methods=("context","mutualfresh","bridge","veil"), probes=("bridge",))
OLDFIELD = dict(YARD,methods=("context","bridge","veil"))
OLDTOWN = dict(SERVICES,methods=OLDFIELD["methods"])
METHODS.update(race=Race,wide=WideRace,mixed=MixedRace)
SHELVES = dict(namespace="return:open:shelves-1", areas=tuple(AREAS), calendars=tuple(range(6)),
               tasks=("one","two"), laws=("recent","own"), probes=(), domain="shelves", fields=SHELF_FIELDS,
               methods=("context","mutualfresh","bridge","race","wide","mixed"))
CROSS = dict(SHELVES, domain="cross", fields=CROSS_FIELDS, methods=("context","race","wide","mixed"))
METHODS.update(joined=JoinedRace,binding=BindingRace)
GATE = dict(SHELVES, namespace="return:open:gate-1", domain="gate", fields=GATE_FIELDS,
            tasks=("axis","woven"), laws=("LL","LF","FL","FF"),
            methods=("context","mixed","wide","joined","binding"))
METHODS.update(dissent=DissentRace,toll=TollRace)
DISSENT = dict(GATE,methods=("binding","wide","dissent","toll"))
METHODS.update(mark=MarkRace,rewrite=RewriteRace)
FLIP = dict(GATE,namespace="return:open:flip-1",domain="flip",tasks=("straight","reverse"),
            methods=("context","wide","binding","dissent","mark","rewrite"))
METHODS.update(anchor=AnchorRace,ground=GroundRace)
ANCHOR = dict(FLIP,methods=("rewrite","wide","anchor","ground"))
METHODS.update(flat=Flat,here=Here,there=There,path=PathTable,options=Options)
ORCHARD = dict(namespace="visit:open:orchard-1", areas=tuple(AREAS), calendars=tuple(range(8)),
               tasks=("onset","release","lure"), laws=("same","new"), probes=(),
               domain="orchard", fields=ORCHARD_FIELDS,
               methods=("context","mutualfresh","flat","here","there","path","options"))
YOKE = dict(ORCHARD, domain="yoke", tasks=("pulse",), laws=("paired",), fields=YOKE_FIELDS,
            methods=("flat","here","there","path"))
METHODS.update(armage=ArmAge,edgeage=EdgeAge,loopage=LoopAge,reachage=ReachAge)
AGE = dict(ORCHARD, methods=("there","flat","armage","edgeage","loopage","reachage"))
METHODS.update(plainage=PlainAge,weatherarm=WeatherArm,weatheredge=WeatherEdge)
SEASONS = dict(ORCHARD, namespace="visit:open:seasons-1", calendars=tuple(range(16)),
               tasks=("live_fast","passive_fast","live_odd","passive_odd"),
               domain="seasons", fields=SEASON_FIELDS,
               methods=("edgeage","armage","plainage","there","context","weatherarm","weatheredge"))
METHODS.update(weave=Weave, separatevisits=SeparateVisits, nofuture=NoFuture)
GROVE = dict(ORCHARD, namespace="combine:open:grove-1",areas=tuple(GROVE_AREAS),
             tasks=("stream",),laws=LAWS,domain="grove",fields=GROVE_FIELDS,
             methods=("armage","plainage","weatherarm","mixed","context","nofuture","separatevisits","weave"))
METHODS.update(currentmarker=CurrentMarker,localpast=LocalPast,beforereading=BeforeReading)
PARTS = dict(GROVE,methods=("weave","separatevisits","currentmarker","localpast","beforereading"))
METHODS.update(BASELINES)
COLD = dict(PLANNING,domain="reservation",probes=(),
            methods=("notebook","weave","currentmarker","context","mutualfresh","mixed","armage"))
METHODS.update(twobills=TwoBills,twoimmediate=TwoImmediate)
BILLS = dict(COLD,methods=("notebook","weave","twobills","twoimmediate"))
METHODS.update(order=DirectOrder,induct=Induct,question=ReuseQuestion,dictate=Dictate)
IMPORT = dict(COLD,methods=("notebook","weave","twobills","order","induct","question","dictate"))
SWAP = dict(COLD,namespace="branch:transfer:swap-1",areas=("drift","buzz"),tasks=("branch",),
            laws=("recall","display"),fields=SWAP_FIELDS,domain="swap",
            methods=("induct","dictate","question","order","notebook","context"))
METHODS.update(stamp=Stamp,noslip=NoSlip,noearly=NoEarly)
PARCEL=dict(GROVE,namespace="combine:open:parcel-1",domain="parcel",tasks=("exchange",),
            laws=PARCEL_LAWS,fields=PARCEL_FIELDS,
            methods=("weave","noslip","noearly","stamp","induct","dictate","context"))
METHODS.update(loan=Loan,reply=Reply,localreply=LocalReply,lastreply=LastReply)
REPLY=dict(SWAP,methods=("induct","dictate","loan","localreply","reply","lastreply"))
METHODS.update(vow=Vow,lastvow=LastVow,privatevow=PrivateVow,neighborhood=Neighborhood)
VOW=dict(SWAP,methods=("induct","reply","vow","lastvow","privatevow","neighborhood"))
BRANCHES=dict(VOW,namespace="branch:transfer:two-1",calendars=tuple(range(8)),domain="branches",
              tasks=("private","public"),laws=BRANCH_LAWS,fields=BRANCH_FIELDS)
METHODS.update(sustain=Hold,holdnow=HoldNow,holdnext=HoldNext)
PRESS=dict(PARCEL,methods=("stamp","sustain","holdnow","holdnext"))
ROTATE=dict(PRESS,namespace="combine:open:rotation-1",domain="rotation",
            fields=ROTAFIELDS,tasks=("first","last"),laws=ROTALAWS)
METHODS.update(crown=Crown,ordinal=Ordinal,crownhold=CrownHold,ordinalhold=OrdinalHold,singlecrown=SingleCrown)
CROWN=dict(ROTATE,methods=("stamp","sustain","crown","ordinal","crownhold","ordinalhold","singlecrown"))
STOCK=dict(ROTATE,namespace="combine:open:stock-1",domain="stock",laws=STKLAWS,fields=STKFIELDS,
           methods=("stamp","sustain","crown","crownhold","singlecrown"))
METHODS.update(current=Current,resident=Resident,loanonly=PersistentLoan,adjacent=Adjacent,currentraw=CurrentRaw)
CURRENT=dict(SWAP,methods=("context","lastvow","resident","loanonly","current"))
DRILL=dict(ROTATE, methods=("stamp","sustain","crown","lastvow","context","current","currentraw"))
METHODS.update(bearer=Bearer,carrier=Carrier)
MARKET=dict(TRADE,methods=("context","lastvow","crown","current","carrier","bearer"))
METHODS.update(foldbear=FoldedBearer,foldcart=FoldedCarrier)
DEPENDENT=("context","lastvow","foldcart","foldbear")
WIDEFIELD=dict(YARD,methods=(*DEPENDENT,"two"),readout=("foldbear","foldcart"))
WIDEVISIT=dict(SERVICES,methods=(*DEPENDENT,"books"),readout=("foldbear","foldcart"))
METHODS.update(concord=Concord,parallel=Parallel,totals=Totals,
               ballot=Ballot,copy=SharedAnswer,ownvote=PrivateBallot)
UNION=dict(QUESTIONS,methods=("foldcart","concord","totals","ballot","copy","ownvote","foldbear","parallel","context"))
METHODS.update(two_lags=LagBook,one_lag=OneLag)
PULSE=dict(PULSE_FAMILY,methods=("one_lag","two_lags","foldcart","foldbear"))
METHODS.update(invoice=Invoice,receipt=PrivateInvoice,pooled=CopyInvoice,
               longer=Longer,privateclerk=PrivateClerk)
RECEIPT=dict(UNION,areas=("later",),
             methods=("concord","receipt","invoice","pooled","longer","clerk","privateclerk"))
METHODS.update(all_bids=AllBids,wake=Wake,shortcut=Shortcut,only_next=OnlyNext,voucher=Voucher)
SLUICE=dict(SLUICE_FAMILY,methods=("two_lags","all_bids","wake","shortcut","only_next","voucher"))
METHODS.update(circuit=Circuit,neighbor=Neighbor,conditional=Conditional,reconciled=Reconciled)
JUNCTION=dict(JUNCTION_FAMILY,methods=("all_bids","voucher","neighbor","circuit","conditional","reconciled"))
METHODS.update(greedy=Greedy,frugal=Frugal,margin=Margin,alarm=Alarm)
RISK=dict(PULSE,methods=("two_lags","reconciled","greedy","frugal","margin","alarm"))
STAKE=dict(JUNCTION,methods=("reconciled","greedy","frugal","margin","alarm"))
METHODS.update(counted=Counted)
SPARK=dict(SPARK_FAMILY,methods=("conditional","circuit","counted"))
METHODS.update(fragments=Fragments,smallmap=SmallFragments,flatmap=FlatFragments,deepcounts=DeepCounts)
MOSAIC=dict(MOSAIC_FAMILY,methods=("conditional","counted","deepcounts","flatmap","smallmap","fragments"))
METHODS.update(average=Average,forecast=Forecast)
BARGAIN=dict(BARGAIN_FAMILY,methods=("conditional","counted","average","forecast"))
METHODS.update(twosides=TwoSides,threesides=ThreeSides,onetable=OneTable,shorttable=ShortTable)
MOSAICFIX=dict(MOSAIC,methods=("fragments","threesides","twosides","shorttable","onetable"))
METHODS.update(revise=Revise,retreat=Retreat,wait=Wait,horizon=Horizon)
REPAIR=dict(BARGAIN,methods=("forecast","horizon","retreat","wait","revise"))
METHODS.update(menu=Menu,footnote=Footnote,cautious=Cautious)
RETHINK=dict(BARGAIN,methods=("revise","menu","footnote","cautious"))
RETELL=dict(MOSAIC,methods=("onetable","menu","footnote","cautious"))
RELIGHT=dict(SPARK,methods=("counted","menu","footnote","cautious"))
BREADTH=dict(YARD,methods=("context","two","two_lags","margin","revise","menu","footnote","cautious"))
METHODS.update(allrows=AllRows,somerows=SomeRows)
CONSENSUS=dict(BARGAIN,methods=("cautious","somerows","allrows"))
SYNAPSE=dict(SPARK,methods=("cautious","somerows","allrows"))
STITCH=dict(MOSAIC,methods=("cautious","allrows"))
METHODS.update(together=Together,shortbook=ShortBook,nonext=NoNext,oldcoin=OldCoin,justnow=JustNow)
RETURN=dict(YARD,methods=("context","two","allrows","shortbook","justnow","nonext","oldcoin","together"),
            meters=("justnow","nonext","oldcoin","together"))
DUAL=dict(BARGAIN,methods=("allrows","shortbook","together"),meters=("together",))
CONFIRM=dict(RETURN,namespace="field:open:repeat:f8d45f5e7adaf5df",areas=tuple(f"east{i}" for i in range(8)),
             domain="repeat",methods=(*RETURN["methods"],"main"))
GLASS=dict(RETURN,domain="screened",laws=("still","blink","rain"),
           methods=("two","shortbook","justnow","together"),meters=("justnow","together"))
METHODS.update(formed=Formed,lean=Lean,address=Address,matched=Matched,hardkey=Hard,empty=FlatKey)
KEYS=("together","matched","address","hardkey","empty","formed")
SHAPE=dict(GLASS,methods=(*KEYS,"lean"),meters=KEYS)
PROJECT=dict(CONFIRM,methods=("context","shortbook",*KEYS,"lean"),meters=KEYS)
SPAN=dict(DUAL,methods=("together","formed","empty","lean"),meters=("together","formed","empty"))
METHODS.update(lagmark=LagMark,lastmark=LastMark)
POSTMARK=dict(POSTMARK_FAMILY,methods=("together","formed","address","lean","lagmark","lastmark"))
FLAGS=dict(GLASS,methods=("together","formed","two","lagmark","lastmark"),meters=())
METHODS.update(read=Read,brief=Brief,sift=Sift,cheerful=Cheerful,untaxed=Untaxed,timed=Timed)
INK=("read","sift","timed","cheerful","untaxed")
PENS=("together","formed","lastmark",*INK,"brief")
LETTERS=dict(POSTMARK,methods=PENS,meters=INK)
LEDGERS=dict(FLAGS,methods=PENS,meters=INK)
METHODS.update(postal=Postal,envelope=Envelope,clocked=Clock,present=Present)
MAIL=dict(MAIL_FAMILY,methods=("allrows","present","clocked","envelope","postal"))
POSTCHECK=dict(MAIL,tasks=("letter",),methods=("postal",),diagnose_mail=True)
METHODS.update(clerk=Clerk,alone=Alone,counterdesk=ClerkCounter,timer=Timer)
QUOTES=dict(MAIL,methods=("postal","alone","clerk","counterdesk"))
EXCHANGE=dict(EXCHANGE_FAMILY,methods=("postal","alone","timer","counterdesk","clerk"))
LATECROSS=dict(MAIL,tasks=("letter",),methods=("clerk","counterdesk"),late_cross=True)
METHODS.update(ranked=Ranked)
SPREAD=dict(SPREAD_FAMILY,methods=("clerk","alone","counterdesk","ranked"))
METHODS.update(refile=Refile,serial=Serial,nextkey=NextKey)
REKEY=dict(GLASS,methods=("lean","together","brief","refile","nextkey","serial"),meters=())
METHODS.update(freight=Freight,plainfare=PlainFreight,unrated=Unchecked,fullfare=TollFreight)
SKIFF=("freight","plainfare","unrated","fullfare")
FASTGLASS=dict(GLASS,methods=("serial",*SKIFF),meters=SKIFF)
FASTLETTER=dict(POSTMARK,methods=("lastmark","serial",*SKIFF),meters=SKIFF)
FASTLONG=dict(SPREAD,calendars=(0,3,6),methods=("clerk",*SKIFF),meters=SKIFF)
METHODS.update(guided=Freight)
TOUR=dict(TOUR_FAMILY,methods=("freight","serial","clerk","plainfare","guided"))
METHODS.update(express=Express,recurrent=Recurrent)
METHODS.update(reserve=Reserve,yesterday=Yesterday)
METHODS.update(retarget=Retarget,directory=Directory)
METHODS.update(teller=Teller,window=Window)
METHODS.update(reroute=Reroute,silence=Silence)
METHODS.update(cleared=Cleared,persuaded=Persuaded,uncertain=Uncertain)
METHODS.update(debate=Debate,opinion=Opinion,nominal=Nominal)
METHODS.update(centered=Centered,adjusted=CenteredDebate)
METHODS.update(openvote=Open,duet=Duet,ordinaryvote=Ordinary,balancevote=Balance,purse=Purse)
METHODS.update(prospect=Prospect,snapshot=Snapshot,pocket=Pocket)
METHODS.update(meet=Meet,cashonly=CashOnly,directmeet=DirectMeet)
METHODS.update(jointprice=Joint,jointfresh=JointFresh,jointlinear=JointLinear)
METHODS.update(coherent=Coherent,longlist=LongList,flexiblelist=FlexibleList)
METHODS.update(localprice=LocalPrice)
METHODS.update(learnscope=Scope,percase=PerCase)
METHODS.update(borrow=Borrow,peercheck=ExchangeOnly,attill=AtTill)
METHODS.update(shortmemory=ShortMemory,shorttrial=ShortTrial)
METHODS.update(amendment=Amendment,lastvotes=LastVotes)
METHODS.update(forkprice=ForkPrice,forkfree=ForkFree)
METHODS.update(override=Override,logoverride=LogOverride)
METHODS.update(preview=Preview,cheap=Cheap)
METHODS.update(wire=Wire)
METHODS.update(crossover=Crossover)
METHODS.update(priority=Priority,insist=Insist)
METHODS.update(reach=Reach)
METHODS.update(nearmap=NearMap)
METHODS.update(allreach=AllReach,allnear=AllNear)
METHODS.update(admit=Admit)
PLANS = {
    "admission":dict(ADMISSION,methods=("nearmap","admit")),
    "pruning":dict(PRUNING_FAMILY,methods=("nearmap","allreach","allnear")),
    "renovate":dict(RENOVATE_FAMILY,methods=("reach","nearmap")),
    "agency":dict(AGENCY_FAMILY,methods=("preview","cheap","reach")),
    "splice":dict(SPLICE_FAMILY,methods=("preview","serial","priority","insist")),
    "passage":dict(PASSAGE_FAMILY,methods=("lastvotes","preview","crossover")),
    "encoded":dict(ENCODED_FAMILY,methods=("borrow","preview","wire","cheap")),
    "preview":dict(SWITCHBOARD_FAMILY,methods=("logoverride","preview","cheap")),
    "overlay":dict(SWITCHBOARD_FAMILY,methods=("borrow","override","logoverride")),
    "switchboard":dict(SWITCHBOARD_FAMILY,methods=("borrow","forkprice","forkfree")),
    "exposureclock":dict(EXCHANGEBACK_FAMILY,methods=("borrow","amendment","lastvotes")),
    "exchangeback":dict(EXCHANGEBACK_FAMILY,methods=("borrow","shortmemory","shorttrial")),
    "legacies":dict(LESSON_FAMILY,methods=("borrow","learnscope","peercheck","localprice")),
    "pivoted":dict(PIVOT_FAMILY,methods=("longlist","learnscope","borrow","peercheck","attill")),
    "scope":dict(LESSON_FAMILY,methods=("longlist","localprice","learnscope","percase")),
    "lesson":dict(LESSON_FAMILY,methods=("pocket","longlist","localprice")),
    "coherent":dict(INVITE_FAMILY,methods=("jointprice","coherent","longlist","flexiblelist")),
    "jointprice":dict(INVITE_FAMILY,methods=("pocket","jointprice","jointfresh","jointlinear","directmeet")),
    "meeting":dict(INVITE_FAMILY,methods=("pocket","meet","cashonly","directmeet")),
    "invite":dict(INVITE_FAMILY,methods=("retarget","snapshot","prospect","pocket","teller")),
    "port":dict(CONFIRM,namespace="field:open:port-20261215-a",areas=tuple(f"river{i}" for i in range(8)),methods=("context","two","main","serial","retarget"),meters=()),
    "chime":dict(CHIME_FAMILY,methods=("cleared","openvote","duet","ordinaryvote","balancevote","purse")),
    "stipend":dict(STIPEND_FAMILY,methods=("reroute","debate","nominal","centered","adjusted")),
    "debate":dict(HARBOR_FAMILY,methods=("reroute","opinion","debate","nominal")),
    "retention":dict(RECAST_FAMILY,methods=("retarget","cleared","persuaded")),
    "cleared":dict(TIDE_FAMILY,methods=("retarget","uncertain","persuaded","cleared"),monitor=True),
    "reroute":dict(TIDE_FAMILY,methods=("retarget","silence","reroute"),overlay=("retarget",)),
    "tide":dict(TIDE_FAMILY,methods=("retarget","window","teller")),
    "desk":dict(RECAST_FAMILY,methods=("retarget","window","teller")),
    "recast":dict(RECAST_FAMILY,methods=("reserve","retarget","directory")),
    "recall":dict(RECALL_FAMILY,methods=("recurrent","reserve","yesterday")),
    "arrival":dict(RETURN_FAMILY,methods=("recurrent","reserve","yesterday")),
    "express":dict(TOUR,methods=("freight","express","recurrent")),
    "tour":TOUR,
    "fastlong":FASTLONG,
    "fastglass":FASTGLASS,
    "fastletter":FASTLETTER,
    "rekey":REKEY,
    "spread":SPREAD,
    "latecross":LATECROSS,
    "exchange":EXCHANGE,
    "quotes":QUOTES,
    "postcheck":POSTCHECK,
    "mail":MAIL,
    "letters":LETTERS,"ledgers":LEDGERS,
    "flags":FLAGS,
    "postmark":POSTMARK,
    "shape":SHAPE,"project":PROJECT,"projectretry":PROJECT,"span":SPAN,
    "confirm":CONFIRM,"glass":GLASS,
    "return":RETURN,"dual":DUAL,
    "consensus":CONSENSUS,"synapse":SYNAPSE,"stitch":STITCH,
    "breadth":BREADTH,
    "rethink":RETHINK,"retell":RETELL,"relight":RELIGHT,
    "repair":REPAIR,
    "mosaicfix":MOSAICFIX,
    "bargain":BARGAIN,
    "mosaic":MOSAIC,
    "spark":SPARK,
    "riskretry":RISK,"stake":STAKE,
    "junction":JUNCTION,
    "sluice":SLUICE,
    "receipt":RECEIPT,
    "pulse":PULSE,
    "union":UNION,
    "widefield":WIDEFIELD,"widevisit":WIDEVISIT,
    "market":MARKET,
    "drill":DRILL,
    "current":CURRENT,
    "stock":STOCK,
    "crown":CROWN,
    "rotate":ROTATE,
    "press":PRESS,
    "vow":VOW,"branches":BRANCHES,
    "reply":REPLY,
    "parcel":PARCEL,
    "swap":SWAP,
    "import":IMPORT,
    "bills":BILLS,
    "cold":COLD,
    "parts":PARTS,
    "grove":GROVE,
    "seasons":SEASONS,
    "age":AGE,
    "pilot":PILOT, "screen":SCREEN, "folio":FOLIO, "factor":FACTOR,
    "codes":CODES, "patience":PATIENCE, "cycle":CYCLE, "cells":CELLS,
    "yard":YARD, "services":SERVICES, "direct":DIRECT,
    "bridge":BRIDGE, "oldfield":OLDFIELD, "oldtown":OLDTOWN,
    "shelves":SHELVES, "cross":CROSS, "gate":GATE, "dissent":DISSENT, "flip":FLIP,
    "orchard":ORCHARD, "yoke":YOKE, "anchor":ANCHOR,
}
WORLDS = {
    "exchangeback":ExchangeBack,
    "splice":Splice,
    "passage":Passage,
    "renovate":Renovate,
    "agency":Agency,
    "encoded":Encoded,
    "switchboard":Switchboard,
    "pivot":PivotWorld,
    "lesson":Lesson,
    "invite":Invite,
    "chime":Chime,
    "stipend":Stipend,
    "harbor":Harbor,
    "tide":Tide,
    "recast":Recast,
    "recall":Recall,
    "arrival":Arrival,
    "tour":Tour,
    "spread":Spread,
    "exchange":Exchange,
    "mail":Mail,
    "postmark":Postmark,
    "repeat":Repeat, "screened":Screened,
    "bargain":Bargain,
    "mosaic":Mosaic,
    "spark":Spark,
    "junction":Junction,
    "sluice":Sluice,
    "pulse":Pulse,
    "union":Union,
    "market":Market,
    "branches":Branches,
    "swap":Swap,
    "reservation":Challenge,
    "stock":Stock,
    "rotation":Rotation,
    "parcel":Parcel,
    "grove":Grove,
    "seasons":Seasons,
    "mirror":Mirror, "cycle":Cycle, "yard":Yard,
    "shelves":Shelves, "cross":Cross, "gate":Gate, "flip":Flip, "orchard":Orchard, "yoke":Yoke,
}
FIELDS = ("earned","hold","pre","post_use","other_hold","delay","joint")


def canonical(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n").encode()


def check_worlds():
    """Reject a policy imported over a world before creating even the lock."""
    from inspect import signature
    for name,cls in WORLDS.items():
        try:
            signature(cls).bind("example","area",0,"task","law")
        except (TypeError,ValueError) as exc:
            raise ValueError(f"Invalid world constructor for {name}: {cls}") from exc
    for key,plan in PLANS.items():
        if plan.get("domain","mirror") not in WORLDS:
            raise ValueError(f"Unknown domain for {key}")


check_worlds()


def environment(plan):
    root = Path(__file__).resolve().parents[1]
    files = {}
    folders = ("transfer","development/graph_agent","context","occasion","journey","revisit")
    if plan.get("domain") in ("yard","repeat","screened","postmark","tour","arrival","recall","recast","splice"):
        from importlib.metadata import version
        folders += ("field_panel",)
        files["dependencies"] = {name:version(name) for name in ("numpy","numba","llvmlite")}
    if plan.get("domain") in ("mail","exchange","spread","tide","harbor","stipend","chime","invite","lesson","pivot","exchangeback","switchboard","encoded","passage","agency","renovate"):
        from importlib.metadata import version
        files["dependencies"]={"numpy":version("numpy")}
    for folder in folders:
        for p in sorted((root / folder).rglob("*.py")):
            files[p.relative_to(root).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return dict(plan=plan, sources=files, python=platform.python_version(), implementation=platform.python_implementation())


def install(path, data):
    """Do not replace an existing scientific result with a retry's billing record."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different content at {path.name}")
        return
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_bytes(data)
    os.link(tmp, path)
    tmp.unlink()


def diagnose(world):
    probes = world.details
    if not probes:
        return {}
    a = [z["sides"] for z in probes]
    result = dict(pair_correct=fmean(x["action"] == x["best"] and y["action"] == y["best"] for x,y in a),
                  choice_flips=fmean(x["action"] != y["action"] for x,y in a))
    if "gap" in a[0][0]:
        rows = [r for pair in a for r in pair]
        for k in ("correct_return","marked","cue","residual","combined","paired_cue"):
            result[k] = fmean(r[k] for r in rows)
        result["matching_mark"] = fmean(
            x["mark"] is not None and x["mark"] == y["mark"] and x["slot"] == y["slot"] for x,y in a)
    return result


def generate(world, method, probing):
    with intervention("single" if method == "single" else "keep"):
        tapes, row = world.play(METHODS[method], probe=probing)
    extra = {}
    if hasattr(world.trials[0], "drop"):
        def inferred(actor):
            return getattr(actor, "mask", 1 << actor.drop) if actor.drop is not None else None

        if world.direction is not None:
            extra["drop_extra"] = fmean(inferred(a) == world.direction for a in world.trials)
        extra["drop_any"] = fmean(a.drop is not None for a in world.trials)
    if hasattr(world.trials[0], "inspection"):
        extra["last_inspection"] = fmean(a.inspection for a in world.trials)
    return dict(tapes=tapes, score=row, probes=world.details, extra=extra)


def roster(study):
    """Old receipt labels are local to the study, not global identifiers.

    Preserve the historical tapes and headers for both uses of 'clerk'.
    New registrations must not silently change old experiments.
    """
    return {**METHODS,"clerk":ReceiptClerk} if study=="receipt" else METHODS


def work(task):
    study, mode, root, key, case, sample = task
    plan = PLANS[study]
    factories = roster(study)
    area, i, task, law, method = case
    marker = [key, *case]
    path = root / ("-".join(map(str, case))+".json.gz")
    world_class = WORLDS[plan.get("domain","mirror")]
    world = world_class(plan["namespace"], area, i, task, law)
    probe = world.law != "still" and method in plan["probes"]
    make = mode == "make" and not path.exists()
    again = mode == "repeat" or (mode == "sample" and sample)
    cpu = process_time()
    def create():
        if plan.get("read_maps"):
            from transfer.pruning import observe
            return observe(world,method,factories[method])
        if plan.get("monitor"):
            from transfer.checkprice import metered
            return metered(world,method,factories[method])
        if method in plan.get("overlay",()):
            from transfer.intervene import intervene
            return intervene(world,method,factories[method])
        if plan.get("late_cross"):
            from transfer.latecross import crossed
            return crossed(world,method,factories[method])
        if plan.get("diagnose_mail"):
            from transfer.postcheck import meter
            return meter(world,method,factories[method])
        if method in plan.get("meters",()):
            from transfer.meter import metered
            return metered(world,method,factories[method])
        if isinstance(world,(Shelves,Orchard,Challenge)):
            return world.external(method,factories)
        if isinstance(world,Yard):
            if method in plan.get("readout",()):
                from collections import Counter
                usage=Counter()
                class Track(factories[method]):
                    def __init__(self,*args,**kw):
                        super().__init__(*args,**kw)
                        self.changes=0
                        usage["lives"]+=1

                    def step(self,x):
                        a=super().step(x)
                        d=self.resolution
                        if d.action!=a:
                            raise ValueError("Wrong reported purchase")
                        usage[d.basis]+=1
                        if d.action!=d.otherwise:
                            self.changes+=1
                            usage["changed"]+=1
                            usage["affected"]+=self.changes==1
                        return a
                output=world.external(method,{method:Track})
                reasons=("order","ordinary","borrow","paid","retracted")
                if usage["lives"]!=(15 if world.task=="field" else 42):
                    raise ValueError("Unknown life count")
                if sum(usage[k] for k in reasons)!=output["score"]["turns"]:
                    raise ValueError("Missing movement")
                output["extra"]={k:usage[k] for k in (*reasons,"changed","affected","lives")}
                return output
            if method not in ("bridge","veil"):
                return world.external(method,factories)
            activated = []
            class Count(factories[method]):
                def __init__(self,*args):
                    super().__init__(*args)
                    self.ordinal = len(activated)
                    activated.append(False)

                def learn(self,y):
                    super().learn(y)
                    activated[self.ordinal] |= self.mask is not None

            panel = world.external(method, {method: Count})
            expected = 15 if world.task == "field" else 42
            if len(activated) != expected:
                raise ValueError("Uncounted life")
            panel["extra"].update(paired_lives=sum(activated),lives=expected)
            return panel
        return generate(world,method,probe)
    if make:
        data = create()
        payload = canonical([marker, data])
        install(path, gzip.compress(payload, mtime=0))
    else:
        payload = gzip.decompress(path.read_bytes())
        stamp, data = json.loads(payload)
        if stamp != marker:
            raise ValueError(f"Unmatched key: {path.name}")
        if again and canonical(create()) != canonical(data):
            raise ValueError(f"Different actions or probes: {path.name}")
    seconds = process_time() - cpu
    # All receipts are repriced, including the ones surviving a restart.
    if isinstance(world,(Yard,Shelves,Orchard,Challenge)):
        score = world.external(method,factories,saved=data["tapes"])["score"]
    else:
        _, score = world.pair(saved=data["tapes"])
    if canonical(data["score"]) != canonical(score):
        raise ValueError(f"Changed outcome: {path.name}")
    world.details = data["probes"]
    if len(world.details) != (len(world.probes) if probe else 0):
        raise ValueError(f"Missing intervention: {path.name}")
    observation = {**{k:score[k] for k in plan.get('fields',FIELDS)}, **data["extra"], **diagnose(world)}
    bill = dict(made=make, repeated=again, steps=score["turns"], cpu=seconds, probe_cpu=world.probe_cpu)
    return tuple(case), observation, sha256(payload).hexdigest(), bill


def estimate(cells, plan):
    """Average tasks within calendar, then calendars within area. Equal area weight."""
    levels = [[fmean(cells[a,i,t] for t in plan["tasks"]) for i in plan["calendars"]] for a in plan["areas"]]
    mean = fmean(map(fmean, levels))
    se = sqrt(sum(variance(x)/len(x) for x in levels))/len(levels)
    return [round(x,7) for x in (mean, mean-2*se, mean+2*se)]


def tally(plan, rows):
    scores, deltas = {}, {}
    keys = list(product(plan["areas"], plan["calendars"], plan["tasks"]))
    for law in plan["laws"]:
        scores[law], deltas[law] = {}, {}
        for m in plan["methods"]:
            source = {k:rows[(*k,law,m)] for k in keys}
            scores[law][m] = {f:estimate({k:v[f] for k,v in source.items()}, plan)[0]
                              for f in next(iter(source.values()))}
            if m == plan["methods"][0]:
                continue
            deltas[law][m] = {f:estimate({k:v[f]-rows[(*k,law,plan["methods"][0])][f]
                                          for k,v in source.items()}, plan) for f in plan.get('fields',FIELDS)}
    return dict(scores=scores, against_first=deltas)


def run(study, mode, jobs, destination):
    plan = PLANS[study]
    env = environment(plan)
    key = sha256(canonical(env)).hexdigest()
    start, zero = datetime.now(UTC).isoformat(), monotonic()
    root = destination / study
    if mode == "make":
        root.mkdir(parents=True, exist_ok=True)
        install(root/"lock.json", canonical(env))
    if (root/"lock.json").read_bytes() != canonical(env):
        raise ValueError("Check study sources, interpreter and plan. Keep the old result.")
    cases = list(product(*(plan[k] for k in ("areas","calendars","tasks","laws","methods"))))
    if len(set(cases)) != len(cases):
        raise ValueError("Duplicate cell")
    print(start, key, len(cases), "cells", flush=True)
    # Cover all laws/methods, all areas and both mode assignments, not just first indices.
    selected = {(plan["areas"][a % len(plan["areas"])], plan["calendars"][a % len(plan["calendars"])],
                 plan["tasks"][a % len(plan["tasks"])]) for a in range(max(len(plan["areas"]),len(plan["tasks"])))}
    if plan.get("domain") in ("yard","repeat","screened","postmark") and plan["tasks"]==("field",):
        selected = {(a,j,"field") for a in plan["areas"] for j in (0,5,10)}
    if plan.get("domain")=="postmark":
        selected={(a,j,t) for a,t in product(plan["areas"],plan["tasks"])
                  for j in plan["calendars"][::4]}
    tasks = [(study,mode,root,key,c,c[:3] in selected) for c in cases]
    rows, hashes, bills = {}, [], []
    with ProcessPoolExecutor(jobs) as pool:
        for j,(case,row,digest,bill) in enumerate(pool.map(work,tasks),1):
            if case != cases[j-1]:
                raise ValueError("Wrong result key")
            rows[case] = row
            hashes.append(digest)
            bills.append(bill)
            if j%48 == 0:
                print(j, "of", len(cases), round(monotonic()-zero,2), flush=True)
    if len(rows) != len(cases):
        raise ValueError("Incomplete panel")
    prices = {}
    for case, bill in zip(cases,bills,strict=True):
        if prices.setdefault(case[:3], bill["steps"]) != bill["steps"]:
            raise ValueError("Unequal paid ticks")
    result = dict(key=key, evidence=sha256(canonical(hashes)).hexdigest(), cells=len(cases), plan=plan,
                  steps=sum(x["steps"] for x in bills), **tally(plan,rows))
    if plan.get("domain")=="yard" and plan["tasks"]==("field",):
        result["release"] = full_release(root,plan,key)
    if plan.get("domain")=="repeat":
        result["pooled"]=repeat_release(root,plan,key)
    if plan.get("domain")=="screened":
        result["screens"]=screened_release(root,plan,key)
    if plan.get("domain") in ("shelves","cross"):
        result["pairs"] = verify_pairs(root,plan,key)
    if plan.get("domain")=="branches":
        result["pairs"] = verify_branches(root,plan,key)
    if plan.get("domain")=="union":
        result["pairs"]=verify_union(root,plan,key)
    if plan.get("domain")=="bargain":
        result["pairs"]=verify_bargain(root,plan,key)
    if plan.get("domain")=="mail":
        result["pairs"]=verify_mail(root,plan,key)
    if plan.get("domain")=="exchange":
        result["pairs"]=check_exchange(root,plan,key)
    if plan.get("domain") in ("tour","arrival","recall","recast"):
        result["pairs"]=verify_tour(root,plan,key)
    if plan.get("domain")=="exchangeback":
        result["pairs"]=verify_exchangeback(root,plan,key)
    if plan.get("domain")=="splice":
        result["pairs"]=verify_splice(root,plan,key)
    if plan.get("domain")=="passage":
        result["pairs"]=verify_switchboard(root,plan,key,Passage)
    if plan.get("domain")=="renovate":
        result["pairs"]=verify_renovate(root,plan,key)
        if plan.get("read_maps"):
            from transfer.pruning import table
            result["observed_maps"]=table(root,plan,key)
    if plan.get("domain")=="agency":
        result["pairs"]=verify_switchboard(root,plan,key,Agency)
    if plan.get("domain")=="encoded":
        result["pairs"]=verify_switchboard(root,plan,key,Encoded)
    if plan.get("domain")=="switchboard":
        result["pairs"]=verify_switchboard(root,plan,key)
    if plan.get("domain")=="pivot":
        result["pairs"]=verify_pivot(root,plan,key)
    if plan.get("domain")=="lesson":
        result["pairs"]=verify_lesson(root,plan,key)
    if plan.get("domain")=="invite":
        result["pairs"]=verify_invite(root,plan,key)
    if plan.get("domain")=="chime":
        result["pairs"]=verify_chime(root,plan,key)
    if plan.get("domain")=="stipend":
        result["pairs"]=verify_stipend(root,plan,key)
    if plan.get("domain") in ("tide","harbor"):
        result["pairs"]=verify_tide(root,plan,key)
    if plan.get("domain")=="spread":
        result["pairs"]=verify_spread(root,plan,key)
    if plan.get("domain")=="postmark":
        result["pairs"]=verify_postmark(root,plan,key)
    if plan.get("domain")=="mosaic":
        result["pairs"]=verify_mosaic(root,plan,key)
    if plan.get("domain")=="spark":
        result["pairs"]=verify_spark(root,plan,key)
    if plan.get("domain")=="junction":
        result["pairs"]=verify_junction(root,plan,key)
    if plan.get("domain")=="sluice":
        result["pairs"]=verify_sluice(root,plan,key)
    if plan.get("domain")=="pulse":
        result["pairs"]=verify_pulse(root,plan,key)
    if plan.get("domain")=="market":
        result["pairs"] = check_market(root,plan,key)
    if plan.get("domain")=="swap":
        result["pairs"] = verify_swap(root,plan,key)
    if plan.get("domain") in ("grove","parcel","rotation","stock"):
        result["pairs"] = verify_grove(root,plan,key)
    if plan.get("domain")=="gate":
        result["pairs"] = verify_gate(root,plan,key)
    if plan.get("domain")=="flip":
        result["pairs"] = verify_flip(root,plan,key)
    if plan.get("domain") in ("orchard","seasons"):
        result["pairs"] = verify_orchard(root,plan,key,WORLDS[plan["domain"]])
        result["visits"] = {t:tally({**plan,"tasks":[t]},rows) for t in plan["tasks"]}
    payload = canonical(result)
    if mode == "make":
        install(root/"summary.json",payload)
    elif (root/"summary.json").read_bytes() != payload:
        raise ValueError("Summary drift")
    costs = {}
    for method in plan["methods"]:
        spent = [b for c,b in zip(cases,bills,strict=True) if c[-1] == method and (b["made"] or b["repeated"])]
        if spent:
            costs[method] = 1000*sum(b["cpu"]-b["probe_cpu"] for b in spent)/sum(b["steps"] for b in spent)
    receipt = dict(study=study, mode=mode, start=start, end=datetime.now(UTC).isoformat(),
                   revision=os.environ.get("GA_COMMIT","unregistered"), elapsed_s=monotonic()-zero,
                   made=sum(x["made"] for x in bills), repeated=sum(x["repeated"] for x in bills),
                   generated_steps=sum(x["steps"] for x in bills if x["made"] or x["repeated"]),
                   repriced_steps=result["steps"], probe_cpu_s=sum(x["probe_cpu"] for x in bills),
                   approx_ms_per_step=costs, summary_sha256=sha256(payload).hexdigest())
    print(json.dumps(receipt,sort_keys=True), flush=True)
    return receipt


def checked(study, jobs, destination):
    """The selected sample is mandatory; neither phase can select the next plan."""
    first = run(study, "make", jobs, destination)
    second = run(study, "sample", jobs, destination)
    for k in ("study","revision","summary_sha256","repriced_steps"):
        if first[k] != second[k]:
            raise ValueError(f"Different phase receipts on {k}")
    if not second["repeated"] or first["repeated"] or second["made"]:
        raise ValueError("Invalid phase accounting")
    both = {**first, "mode":"checked", "phases":[first,second], "end":second["end"],
            "repeated":second["repeated"], "repricing_passes":2}
    for k in ("elapsed_s","generated_steps","probe_cpu_s"):
        both[k] += second[k]
    # Per-tick comparison always uses the make phase. The outer clock
    # charges startup, both phases and the gap in one foreground job.
    print(json.dumps(both,sort_keys=True), flush=True)
    return both


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("study",choices=PLANS)
    cli.add_argument("mode",choices=("checked","make","verify","sample","repeat"))
    cli.add_argument("--jobs",type=int,choices=range(1,7),default=6)
    cli.add_argument("--destination",type=Path,default=Path(os.environ.get("GA_OUTPUT",".run/offline")))
    args = vars(cli.parse_args())
    if args["mode"] == "checked":
        del args["mode"]
        checked(**args)
    else:
        run(**args)
