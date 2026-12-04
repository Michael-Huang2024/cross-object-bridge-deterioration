"""Local progress snapshots every900s and task events; no network/chat promises."""
from common_run import *
import threading,subprocess,copy
LOCK=threading.RLock()
def render(state,event):
 t=time.time();tasks=state['tasks'];done=[x for x in tasks if x['status']=='completed'];current=next((x for x in tasks if x['status']=='running'),None)
 def speed(task):
  own=task.get('recent_epoch_seconds',[])
  if own:return float(np.mean(own[-5:]))
  candidates=[np.mean(x['recent_epoch_seconds'][-5:])/x['train_windows'] for x in done if x['method']==task['method']]
  return float(np.mean(candidates)*task['train_windows']) if candidates else 22.4*task['train_windows']/13348
 conservative=sum(max(0,100-x.get('last_completed_epoch',0))*speed(x) for x in tasks if x['status']!='completed')
 stopped=[x for x in done if x.get('stop_reason')=='patience10']
 ref=None
 if len(done)>=3 and len(stopped)>=2:
  mean_epochs=float(np.mean([x['last_completed_epoch'] for x in done]));ref=sum(max(0,mean_epochs-x.get('last_completed_epoch',0))*speed(x) for x in tasks if x['status']!='completed')
 def finish(sec):return datetime.datetime.fromtimestamp(t+sec).astimezone().isoformat() if sec is not None else None
 gpu={}
 try:gpu['nvidia_smi']=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10).stdout.strip()
 except Exception as e:gpu['error']=str(e)
 p=dict(timestamp=now(),timezone='America/New_York',event=event,queue_status=state['status'],completed=len(done),total=15,current=current,elapsed_seconds=t-state['started_unix'],conservative_remaining_seconds=conservative,conservative_finish=finish(conservative),reference_remaining_seconds=ref,reference_finish=finish(ref),reference_basis='actual completed epochs/throughput; not convergence guarantee' if ref is not None else '收敛时间尚不确定：需至少3项完成且至少2项实际早停',test_evaluation_included=False,gpu=gpu,last_exception=state.get('last_exception'))
 write(OUT/'progress.json',p)
 lines=['# D00正式训练进度',f"时间：{p['timestamp']} (America/New_York)",f"事件：{event}；状态：{state['status']}；完成：{len(done)}/15",f"已用：{p['elapsed_seconds']/3600:.3f}小时"]
 if current:
  lines.append(f"运行：seed {current['seed']} / {current['method']}；当前epoch {current.get('epoch',0)}/100；最后完成epoch {current.get('last_completed_epoch',0)}；best epoch {current.get('best_epoch',0)}；早停 {current.get('bad_epochs',0)}/10；最新完整验证 {current.get('validation_metric')}；best {current.get('best_metric')}；最近完整epoch均时 {speed(current):.2f}秒（含验证及checkpoint）")
 lines.extend([f"A：剩余全部跑满预算 {conservative/3600:.3f}小时；预计 {finish(conservative)}。",f"B：{p['reference_basis']}；参考剩余小时 {ref/3600 if ref is not None else 'NOT AVAILABLE'}；预计 {finish(ref)}。",'ETA未包含最终测试评价；早停未知，负载变化可上调。',f'GPU：{gpu}',f"异常：{state.get('last_exception','无新增异常；已知CUDA确定性警告见运行日志。')}"])
 md='\n\n'.join(lines)+'\n';(OUT/'progress.md').write_text(md,encoding='utf-8')
 history=OUT/'progress_history';history.mkdir(exist_ok=True);key=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
 write(history/(key+'.json'),p);(history/(key+'.md')).write_text(md,encoding='utf-8')
 with (OUT/'progress_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(p,ensure_ascii=False)+'\n')
 return p
class Monitor:
 def __init__(self,state):
  self.state=state;self.stop_event=threading.Event();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
 def save(self):
  with LOCK:write(OUT/'queue_state.json',self.state)
 def event(self,name):
  with LOCK:self.save();render(copy.deepcopy(self.state),name)
 def loop(self):
  next_tick=self.state['started_unix']+(int((time.time()-self.state['started_unix'])//900)+1)*900
  while not self.stop_event.wait(min(5,max(.1,next_tick-time.time()))):
   if time.time()>=next_tick:
    try:self.event('scheduled_15_minutes')
    except Exception as e:
     with (OUT/'monitor_errors.log').open('a') as f:f.write(now()+' '+repr(e)+'\n')
    next_tick+=900
