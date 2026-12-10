"""Run the real workbench with an isolated, deterministic demonstration model."""
from pathlib import Path
import sys, json, sqlite3, threading, time, http.client, argparse
from datetime import date

PROJECT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'tests')]
from zhiqiu.agent import ChatAgent
from zhiqiu.runtime import LearningRuntime
from zhiqiu.clock import FixedClock
from zhiqiu.dashboard import DashboardServer,TOKEN_HEADER
from zhiqiu.webio import Workbench
from test_agent import ChatModel

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=None)
parser.add_argument('--port',type=int,default=8877)
parser.add_argument('--self-check',action='store_true')
args=parser.parse_args()
DEMO=(args.output or PROJECT/'.cache'/f'dase7506-demo-{time.time_ns()}').resolve();DEMO.mkdir(parents=True,exist_ok=True)
db=DEMO/'state.sqlite'
if db.exists():raise SystemExit('Use a fresh --output directory; the existing database is not overwritten.')
from test_bench import BenchModel,load_bench
from test_agent import tool,say
seed_model=BenchModel([tool('zhiqiu_status'),say('No reviews are due today.'),
                       say('Fresh cache entries need no request; validation contacts the server.'),
                       say('No search tool is configured.')])
def seed_runtime(store):
    seed_model.store=store
    return LearningRuntime(store,seed_model)
load_bench().run(DEMO,{'learn','review','chat'},2,False,seed_runtime)
notes=DEMO/'notes';notes.mkdir(exist_ok=True)
note=notes/'binary-search.txt'
note.write_text('二分查找要求区间有序。闭区间 [lo, hi] 的循环条件是 lo <= hi。'
                '每轮比较中点，更新为 lo = mid + 1 或 hi = mid - 1，使区间严格缩小。'
                '找到目标返回下标，否则返回 -1。时间复杂度为 O(log n)。',encoding='utf-8')

QUESTIONS=[
 ('concept','二分查找为什么要求数组有序？'),
 ('mechanism','闭区间写法中，为什么循环条件是 lo <= hi？'),
 ('application','目标不存在时，如何保证二分查找不会死循环？')]
ANSWERS=[
 '因为需要用中间值排除一半区间，有序性保证被排除的一半不可能包含目标。',
 'lo 等于 hi 时还剩一个候选元素，所以要继续比较。',
 '每次比较后都排除中点，使用 lo = mid + 1 或 hi = mid - 1，使区间严格缩小；结束后返回 -1。']
class DemoModel(ChatModel):
    model='scripted-demonstration'
    def __init__(self):super().__init__([])
    def teach(self,point,sources):
        return {'lesson':'一、为什么可以排除一半\n有序性保证：目标若小于中点，就不可能位于中点右侧。\n'
                         '二、闭区间的边界\n[lo, hi] 包含两端，lo == hi 时仍有一个候选元素，因此循环条件为 lo <= hi。\n'
                         '三、更新必须严格缩小区间\n比较后排除中点，用 mid + 1 或 mid - 1 更新；区间为空时返回 -1。',
                'suggestions':['用三个元素手推一次边界变化']}
    def next_question(self,point,context,sources,focus):
        if len(context)>=3:return {'done':True}
        dimension,question=QUESTIONS[len(context)]
        return {'done':False,'dimension':dimension,'question':question,
                'difficulty':'basic','difficulty_basis':'用短答检查一个核心条件'}
    def grade(self,point,context,sources):
        feedback=['说明了有序性如何支持排除区间。','解释了单元素区间，还可补充中点排除规则。','边界更新保证区间严格缩小。']
        return {'grades':[{'dimension':row['dimension'],'score':[4,3,4][i],
                          'question_id':row['question_id'],'answer_id':row['answer_id'],
                          'evidence':row['answer'],'rationale':feedback[i],
                          'feedback':feedback[i],
                          'supplement':'闭区间更新应排除已经比较的中点，避免区间不变。' if i==1 else ''}
                         for i,row in enumerate(context) if row['answer_id']]}
model=DemoModel()
def make_agent(store,io):
    return ChatAgent(store,LearningRuntime(store,model),io,read_roots=[notes],offline=True)

bench=Workbench(db,make_agent,clock=FixedClock(date(2026,12,8)),background_after=None,
                price_updater=lambda:{'models':0})
bench.start()
server=DashboardServer(db,port=args.port,workbench=bench)
thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.05},daemon=True);thread.start()
def api(path,body=None):
    headers={TOKEN_HEADER:server.token,'Origin':f'http://127.0.0.1:{server.port}'}
    payload=None
    if body is not None:headers['Content-Type']='application/json';payload=json.dumps(body,ensure_ascii=False).encode()
    conn=http.client.HTTPConnection('127.0.0.1',server.port,timeout=10)
    conn.request('POST' if body is not None else 'GET',path,body=payload,headers=headers)
    response=conn.getresponse();raw=response.read();conn.close()
    if response.status>=400:raise RuntimeError((response.status,raw.decode()))
    return json.loads(raw)

data=api('/api/chat/input',{'text':f'/learn 二分查找 --from {note}'})
cursor=data['next'];answers=iter(['/done']+ANSWERS);deadline=time.monotonic()+40
seen=[]
while time.monotonic()<deadline:
    data=api(f'/api/chat/events?after={cursor}')
    events=[e for e in data['events'] if e['seq']>cursor]
    for event in events:
        cursor=max(cursor,event['seq']);seen.append({'kind':event['kind'],'text':event.get('text',event.get('prompt',''))})
        if event['kind'] in ['ask','confirm']:
            value=next(answers) if event['kind']=='ask' else True
            api('/api/chat/respond',{'request_id':event['request_id'],'value':value})
    if any(e['kind']=='idle' for e in events):break
    time.sleep(.03)
else:raise RuntimeError('Demonstration did not finish')
conn=sqlite3.connect(db)
try:
    attempt=conn.execute('SELECT id FROM attempts ORDER BY rowid DESC LIMIT 1').fetchone()[0]
    totals=conn.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
finally:conn.close()
metadata={'port':server.port,'conversation_id':bench.conversation_id,'attempt_id':attempt,
          'attempts_in_fixture':totals,'content_source':'scripted demonstration using actual application runtime and UI; no live LLM inference',
          'events':seen}
(DEMO/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in metadata.items() if k!='events'},ensure_ascii=True),flush=True)
try:
    data=api('/api/attempt/'+attempt)
    assert data['review'][0]['total']==93,data['review']
    assert data['tasks'][0]['due_date']=='2026-12-16',data['tasks']
    print('Verified score=93, next_review=2026-12-16. Workbench: http://127.0.0.1:'+str(server.port),flush=True)
    if not args.self_check:threading.Event().wait()
except KeyboardInterrupt:pass
finally:
    server.shutdown();server.server_close();bench.close()
