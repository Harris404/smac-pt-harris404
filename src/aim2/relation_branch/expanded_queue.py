"""Run the frozen nine-model study after the already-running replay completes.

This local workflow writes durable logs and stops on the first failure. It does
not select dates, alter budgets, auto-retry partial fits, calibrate, or test.
User notifications, when requested, belong to the app's heartbeat mechanism.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from aim2 import artifacts as A
from aim2.relation_branch import event_data as D, expanded_study as S


def run(root,replay_pid=None):
    root=Path(root).resolve();lock=(root/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=S.initialise(root);started=time.time();child=None
    state=dict(pid=os.getpid(),replay_pid=replay_pid,started_at=started,stage='waiting_for_replay',
               study_protocol_sha256=A.file_digest(root/'study_protocol.json'),cqr=False,calibration_used=False,test_used=False)
    def record(**fields):
        state.update(fields,updated_at=time.time());D.write(root/'queue.json',state)
    def stop(signum,frame):
        if child is not None and child.poll() is None:child.terminate()
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    record()
    try:
        while not (root/'manifest.json').exists():
            if replay_pid is None:raise ValueError('Replay not complete; supply the known running replay PID')
            try:os.kill(replay_pid,0)
            except ProcessLookupError:raise RuntimeError('Replay ended without a completed manifest')
            except PermissionError:pass # OS says an existing process is not signalable.
            if time.time()-started>4*3600:raise TimeoutError('Replay deadline reached; requires review')
            time.sleep(10)
        plan=[(a,'lgbm') for a in protocol['arms']]+[(a,m) for m in ('flat','event') for a in protocol['arms']]
        logs=root/'logs';logs.mkdir(exist_ok=True);completed=[]
        for arm,model in plan:
            tag=f'{arm}_{model}';result=root/'models'/tag/'result.json'
            if result.exists():
                r=D.read(result)
                if r['study_protocol_sha256']!=state['study_protocol_sha256'] or not r['native_reload_exact']:
                    raise ValueError('Existing model is not a completed bound fit')
                if A.file_digest(result.with_name('val_raw.npy'))!=r['val_raw_sha256']:
                    raise ValueError('Completed forecasts changed')
                completed.append(tag);continue
            record(stage='training',model=tag,completed=completed,log=str(logs/(tag+'.log')))
            command=[sys.executable,'-m','aim2.relation_branch.expanded_study','--run',str(root),'--arm',arm,'--model',model]
            with (logs/(tag+'.log')).open('a') as stream:
                child=subprocess.Popen(command,cwd=Path(__file__).parent.parent,stdout=stream,stderr=subprocess.STDOUT,
                                       env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
                record(child_pid=child.pid);returncode=child.wait();child=None
            if returncode:raise RuntimeError(f'{tag} failed ({returncode}); see durable log. No automatic refit.')
            completed.append(tag);print(f'Completed {tag}',flush=True)
        record(stage='reporting',completed=completed)
        S.report(root)
        record(stage='complete',completed=completed,completed_at=time.time())
    except KeyboardInterrupt:
        record(stage='paused',error='Interrupted; complete artifacts retained, partial fits require review.')
        raise
    except Exception as exc:
        record(stage='failed',error=str(exc));raise
    finally:
        if child is not None and child.poll() is None:child.terminate()
        lock.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--replay-pid',type=int);a=ap.parse_args()
    if a.replay_pid is not None and a.replay_pid<=1:ap.error('Expected a concrete replay PID')
    run(a.run,a.replay_pid)
